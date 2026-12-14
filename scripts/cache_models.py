"""Explicit, one-time provisioning. The experiment itself uses local files only."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download


MODELS = json.loads(
    (Path(__file__).resolve().parents[1] / "field_language/contract.json").read_text()
)["models"]
FILES = {
    "encoder": {
        "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
        "sentencepiece.bpe.model": None,
        "special_tokens_map.json": None,
    },
    "generator": {
        "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
        "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
        "model.safetensors.index.json": None,
        "generation_config.json": None,
        "merges.txt": None,
        "vocab.json": None,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Allow network access for these two snapshots."
    )
    args = parser.parse_args()
    for role, files in FILES.items():
        revision = MODELS[role + "_revision"]
        names = ["config.json", "tokenizer.json", "tokenizer_config.json", *files]
        root = Path(
            snapshot_download(
                MODELS[role],
                revision=revision,
                token=False,
                allow_patterns=names,
                local_files_only=not args.download,
            )
        )
        for name in names:
            with (root / name).open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            if files.get(name) and files[name] != checksum:
                raise ValueError(f"weight checksum mismatch: {name}")
        print(MODELS[role], revision, "verified")


if __name__ == "__main__":
    main()
