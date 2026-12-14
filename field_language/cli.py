"""Explicit, independently replayable experiment stages."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "observe", "analyze", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True, help="Run directory")
        if name in ("prepare", "run"):
            cmd.add_argument("--profile", choices=["smoke", "pilot"], default="smoke")
            cmd.add_argument("--seed", type=int, default=20261215)
        if name in ("observe", "run"):
            cmd.add_argument("--backend", choices=["tiny", "hf"], default="tiny")
            cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.stage in ("prepare", "run"):
        from .files import prepare

        prepare(args.out, args.profile, args.seed)
        print(args.out / "plan.json", flush=True)
    if args.stage in ("observe", "run"):
        from .runtime import observe

        observe(args.out, args.backend, args.device)
        print(args.out / "runtime/complete.json", flush=True)
    if args.stage in ("analyze", "run"):
        from .analysis import analyze

        analyze(args.out)
        print(args.out / "analysis/report.md")
