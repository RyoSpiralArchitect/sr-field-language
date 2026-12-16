"""Replay an unlabelled prefix in fresh caches, once per imposed first letter."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..field import Field, digest
from ..files import CONTRACT, check, dumps, load_rows, read, sha, sources, write
from ..models import FrozenModels

ARMS = ("A", "B")
LIMIT = CONTRACT["closed_max_new_tokens"]


def parent(base):
    rt = base / "runtime"
    plan = read(base / "plan.json")
    done = read(rt / "complete.json")
    if plan["contract"] != CONTRACT or plan["sources"] != sources():
        raise ValueError("parent contract or sources changed")
    check(base / "inputs", plan["inputs"])
    check(rt, done["files"])
    info = read(rt / "manifest.json")
    details = {
        k: v for k, v in info.items() if k not in {"plan_sha256", "run_id", "execution_ready"}
    }
    if (
        not info["execution_ready"]
        or info["plan_sha256"] != sha(base / "plan.json")
        or info["run_id"] != done["run_id"]
        or digest([plan, details]) != info["run_id"]
        or done["calibration_id"] != digest([info["run_id"], sha(rt / "bridge.npz")])
    ):
        raise ValueError("parent identity mismatch")
    if plan["profile"] == "pilot" and not info["pretrained"]:
        raise ValueError("pretrained pilot required")
    ids = info["choice_ids"]
    if (
        any(len(ids[k]) != 1 for k in ARMS)
        or ids["A"] == ids["B"]
        or set(ids["A"] + ids["B"]) & set(info["eos_token_ids"])
    ):
        raise ValueError("expected two distinct single-token options")
    tasks = load_rows(base / "inputs/tasks.jsonl")
    traces = load_rows(rt / "tasks.jsonl")
    first = np.load(rt / "logits.npy", mmap_mode="r", allow_pickle=False)
    profile = CONTRACT["profiles"][plan["profile"]]
    if (
        len(tasks) != profile["eval"] + profile["probe"]
        or len(tasks) != len(traces)
        or len({c["case_id"] for c in tasks}) != len(tasks)
        or first.shape != (len(tasks), info["generator_vocab"])
        or first.dtype != np.float32
    ):
        raise ValueError("incomplete parent")
    for i, (task, t) in enumerate(zip(tasks, traces, strict=True)):
        v = Field.from_case(task).observe()
        if (
            task["case_id"] != t["case_id"]
            or v.prefix_id != t["prefix_id"]
            or v.state_rev != t["state_rev"]
            or t["status"] != "ok"
            or t["action_taken"] != "none"
            or t["run_id"] != done["run_id"]
            or t["calibration_id"] != done["calibration_id"]
            or t["logits_base_ref"] != f"logits.npy[{i}]"
            or t["h_pre_ref"] != f"h[{i}]"
        ):
            raise ValueError(f"misaligned case {i}")
    return plan, info, details, tasks, traces, first


@torch.inference_mode()
def branch(model, view, token, baseline):
    _, batch = model.prompt(view.messages)
    batch = batch.to(model.device)
    ids = [token]
    reason = "length"
    with torch.autocast(model.device, enabled=False):
        result = model.generator(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            use_cache=True,
            logits_to_keep=1,
        )
        first = result.logits[0, -1].float().cpu().numpy()
        if not np.isfinite(first).all() or not np.array_equal(first, baseline):
            raise ValueError("first logits mismatch")
        for step in range(1, LIMIT):
            result = model.generator(
                input_ids=batch.input_ids.new_tensor([[ids[-1]]]),
                use_cache=True,
                past_key_values=result.past_key_values,
                logits_to_keep=1,
            )
            logits = result.logits[0, -1]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite continuation")
            if step == 1:
                second = logits.float().cpu().numpy()
            next_id = int(logits.argmax())
            if next_id in model.stop_ids:
                reason = "eos"
                break
            ids.append(next_id)
    return dict(
        generated_ids=ids,
        finish_reason=reason,
        output_text=model.gtok.decode(ids, skip_special_tokens=False),
    ), second


def observe(base, out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    try:
        plan, info, details, cases, traces, first = parent(base)
        model = FrozenModels(info["backend"], info["device"], plan["seed"])
        if model.manifest() != details:
            raise ValueError("changed model or environment")
        manifest = dict(
            stage="v0.1a.1",
            parent_run_id=info["run_id"],
            parent_complete_sha256=sha(base / "runtime/complete.json"),
            arms=list(ARMS),
            token_budget=LIMIT,
            n=len(cases),
            choice_ids=info["choice_ids"],
            eos_token_ids=info["eos_token_ids"],
            observer_sha256=sha(Path(__file__)),
            prefill="fresh_per_arm",
            hidden_edits=False,
            continuation="greedy",
        )
        write(out / "manifest.json", manifest)
        store = np.lib.format.open_memmap(
            out / "second.npy", mode="w+", dtype=np.float32, shape=(len(cases), 2, first.shape[1])
        )
        matched = 0
        with (out / "observations.jsonl").open("x", buffering=1) as f:
            for i, (case, trace) in enumerate(zip(cases, traces, strict=True)):
                view = Field.from_case(case).observe()
                record = dict(case_id=case["case_id"], prefix_id=view.prefix_id, index=i)
                best = int(first[i].argmax())
                for j, key in enumerate(ARMS):
                    token = info["choice_ids"][key][0]
                    arm, store[i, j] = branch(model, view, token, first[i])
                    if best == token:
                        if any(trace[k] != v for k, v in arm.items()):
                            raise ValueError(f"natural continuation mismatch {i}")
                        matched += 1
                    record[key] = arm
                f.write(dumps(record) + "\n")
                if (i + 1) % 128 == 0 or i == len(cases) - 1:
                    print(f"{i + 1}/{len(cases)} {perf_counter() - start:.1f}s", flush=True)
        store.flush()
        hashes = {p.name: sha(p) for p in sorted(out.iterdir())}
        write(
            out / "complete.json",
            dict(
                files=hashes,
                matched_natural=matched,
                exact_prefills=2 * len(cases),
                elapsed_s=perf_counter() - start,
            ),
        )
    except Exception as exc:
        write(out / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    observe(args.base, args.out)
