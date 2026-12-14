"""Single-example frozen forward path. One prefill hook, removed before decoding."""

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import platform

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from .field import BudgetExceeded, Observation
from .files import CONTRACT

SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _tiny():
    """Locally initialized architectures and a character tokenizer for wiring tests."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen3Config,
        Qwen3ForCausalLM,
        BertConfig,
        BertModel,
    )

    vocab = ["<s>", "<pad>", "</s>", "<unk>"]
    vocab += [
        chr(i)
        for a, b in ((9, 127), (0x3000, 0x3100), (0x4E00, 0xA000), (0xFF01, 0xFF60))
        for i in range(a, b)
    ]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    tok.chat_template = (
        "{% for m in messages %}{{m.role + ': ' + m.content + '\\n'}}{% endfor %}"
        "{% if add_generation_prompt and not enable_thinking %}" + SUFFIX + "{% endif %}"
    )
    common = dict(
        vocab_size=len(tok),
        hidden_size=96,
        intermediate_size=144,
        num_attention_heads=4,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        attn_implementation="eager",
    )
    enc = BertModel(BertConfig(num_hidden_layers=2, **common))
    gen = Qwen3ForCausalLM(
        Qwen3Config(num_hidden_layers=19, head_dim=24, num_key_value_heads=2, **common)
    )
    return enc, tok, gen, tok


def _pretrained():
    config = CONTRACT["models"]
    parts = []
    for key, cls in (("encoder", AutoModel), ("generator", AutoModelForCausalLM)):
        args = dict(
            revision=config[key + "_revision"],
            local_files_only=True,
            token=False,
            trust_remote_code=False,
        )
        tok = AutoTokenizer.from_pretrained(config[key], **args)
        model, info = cls.from_pretrained(
            config[key],
            dtype=torch.float32,
            use_safetensors=True,
            attn_implementation="eager",
            output_loading_info=True,
            **args,
        )
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete weights for {key}: {info}")
        if (
            model.config.hidden_size != config[key + "_dim"]
            or model.config.num_hidden_layers != config[key + "_layers"]
        ):
            raise RuntimeError(f"unexpected_{key}_shape")
        parts.extend((model, tok))
    return parts


def last_position(mask):
    if mask.ndim != 2 or mask.shape[0] != 1 or not mask.any():
        raise ValueError("expected one nonempty sequence")
    return int(mask[0].nonzero()[-1, 0])


def masked_mean(hidden, mask):
    values = hidden.masked_fill(~mask[..., None].bool(), 0.0)
    return torch.nn.functional.normalize(values.sum(dim=1) / mask.sum(dim=1, keepdim=True), dim=1)


@dataclass(frozen=True)
class Snapshot:
    prefix_id: str
    state_rev: str
    h: np.ndarray
    logits: np.ndarray
    position: int
    token_id: int
    output: str | None
    generated_ids: list[int]
    finish_reason: str
    entropy: float


class FrozenModels:
    def __init__(self, backend: str, device: str, seed: int):
        if backend not in {"tiny", "hf"} or device not in {"cpu", "cuda"}:
            raise ValueError("unknown backend/device")
        if torch.get_default_dtype() != torch.float32 or torch.get_default_device().type != "cpu":
            raise RuntimeError("Use a clean Python environment with default CPU and float32.")
        torch.manual_seed(seed)
        torch.set_float32_matmul_precision("highest")
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA unavailable. Explicitly select --device cpu for a CPU run."
                )
            torch.backends.cudnn.allow_tf32 = False
            if torch.backends.cuda.matmul.allow_tf32:
                raise RuntimeError("TF32 is enabled")
        self.device, self.backend = device, backend
        self.encoder, self.etok, self.generator, self.gtok = (
            _tiny() if backend == "tiny" else _pretrained()
        )
        for model in (self.encoder, self.generator):
            model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
            if model.config._attn_implementation != "eager":
                raise RuntimeError("unexpected_attention_backend")
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise RuntimeError("unexpected_dtype")
        self.layer = CONTRACT["layer"]
        self.block = self.generator.model.layers[self.layer]
        eos = self.generator.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        if self.gtok.eos_token_id is not None:
            self.stop_ids.add(self.gtok.eos_token_id)

    def prompt(self, messages):
        prompt = self.gtok.apply_chat_template(messages, tokenize=False, **CONTRACT["chat_args"])
        if not prompt.endswith(SUFFIX):
            raise ValueError("unexpected_non_thinking_suffix")
        batch = self.gtok(prompt, add_special_tokens=False, return_tensors="pt", truncation=False)
        if batch.input_ids.shape[1] > CONTRACT["generator_limit"]:
            raise BudgetExceeded("input_budget_exceeded:generator")
        return prompt, batch

    def manifest(self):
        cfg = CONTRACT["models"]
        samples = {}
        for key, texts in (
            ("single", ["今日の空を見てください。"]),
            ("multi", ["空を見て。", "晴れています。", "風は？"]),
        ):
            turns = [
                {"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(texts)
            ]
            prompt, batch = self.prompt(turns)
            pos = last_position(batch.attention_mask)
            ids = batch.input_ids[0, -16:].tolist()
            samples[key] = dict(
                suffix=prompt[-80:],
                tail_ids=ids,
                tokens=self.gtok.convert_ids_to_tokens(ids),
                token_position=pos,
                token_id=int(batch.input_ids[0, pos]),
            )
        revisions = {
            k: (cfg[k + "_revision"] if self.backend == "hf" else "tiny-random")
            for k in ("encoder", "generator")
        }
        choice_ids = {s: self.gtok.encode(s, add_special_tokens=False) for s in ("A", "B")}
        return dict(
            backend=self.backend,
            pretrained=self.backend == "hf",
            device=self.device,
            gpu=torch.cuda.get_device_name() if self.device == "cuda" else None,
            python=platform.python_version(),
            cuda=torch.version.cuda,
            packages={
                k: version(k)
                for k in (
                    "torch",
                    "transformers",
                    "tokenizers",
                    "numpy",
                    "scipy",
                    "huggingface-hub",
                    "safetensors",
                )
            },
            matmul_precision=torch.get_float32_matmul_precision(),
            tf32=torch.backends.cuda.matmul.allow_tf32 if self.device == "cuda" else None,
            model_revisions=revisions,
            tokenizer_revisions=revisions,
            encoder_dim=self.encoder.config.hidden_size,
            generator_dim=self.generator.config.hidden_size,
            generator_vocab=self.generator.config.vocab_size,
            template_sha256=hashlib.sha256(self.gtok.get_chat_template().encode()).hexdigest(),
            chat_args=CONTRACT["chat_args"],
            samples=samples,
            choice_ids=choice_ids,
            eos_token_ids=sorted(self.stop_ids),
            attention=self.generator.config._attn_implementation,
            dtype="float32",
            autocast=False,
            layer_index=self.layer,
        )

    @torch.inference_mode()
    def encode(self, text: str):
        batch = self.etok(CONTRACT["encoder_prefix"] + text, return_tensors="pt", truncation=False)
        if batch.input_ids.shape[1] > CONTRACT["encoder_limit"]:
            raise BudgetExceeded("input_budget_exceeded:encoder")
        batch = batch.to(self.device)
        with torch.autocast(self.device, enabled=False):
            hidden = self.encoder(
                input_ids=batch.input_ids, attention_mask=batch.attention_mask
            ).last_hidden_state
            value = masked_mean(hidden, batch.attention_mask)[0]
        if value.dtype != torch.float32 or not torch.isfinite(value).all() or value.norm() == 0:
            raise FloatingPointError("invalid_embedding")
        return value.cpu().numpy()

    @torch.inference_mode()
    def snapshot(self, view: Observation, decode: bool = True):
        _, batch = self.prompt(view.messages)
        position = last_position(batch.attention_mask)
        batch = batch.to(self.device)
        captured = []

        def read_block(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden[0, position].detach().clone())

        with torch.autocast(self.device, enabled=False):
            handle = self.block.register_forward_hook(read_block)
            try:
                result = self.generator(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    use_cache=decode,
                    logits_to_keep=1,
                )
            finally:
                handle.remove()
            if len(captured) != 1 or captured[0].dtype != torch.float32:
                raise RuntimeError("invalid_prefill_hook")
            first = result.logits[0, -1].float().clone()
            if not torch.isfinite(first).all() or not torch.isfinite(captured[0]).all():
                raise FloatingPointError("invalid_snapshot")
            ids = []
            reason = "prefix_only"
            if decode:
                reason = "length"
                for step in range(CONTRACT["closed_max_new_tokens"]):
                    logits = result.logits[0, -1]
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError("invalid_decode")
                    token = int(logits.argmax())
                    if token in self.stop_ids:
                        reason = "eos"
                        break
                    ids.append(token)
                    if step + 1 < CONTRACT["closed_max_new_tokens"]:
                        result = self.generator(
                            input_ids=batch.input_ids.new_tensor([[token]]),
                            use_cache=True,
                            past_key_values=result.past_key_values,
                            logits_to_keep=1,
                        )
        log_p = torch.log_softmax(first.cpu().double(), dim=-1)
        return Snapshot(
            view.prefix_id,
            view.state_rev,
            captured[0].cpu().numpy(),
            first.cpu().numpy(),
            position,
            int(batch.input_ids[0, position]),
            self.gtok.decode(ids, skip_special_tokens=False) if decode else None,
            ids,
            reason,
            float(-(log_p.exp() * log_p).sum()),
        )
