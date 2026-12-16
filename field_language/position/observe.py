"""Natural greedy answers and two fresh-cache forced continuations per visible prompt."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ..axes.observe import branch
from ..bridge import Bridge
from ..field import Field, digest
from ..files import check, read, sha, write, load_rows, dumps
from ..models import FrozenModels
from .design import design, ALPHABETS, PARENT, SEED


def visible_letters(case):
    if set(case) != {"case_id", "messages"} or len(case["messages"]) != 1:
        raise ValueError("invalid unlabelled case")
    msg = case["messages"][0]
    if set(msg) != {"role", "content"} or msg["role"] != "user":
        raise ValueError("unexpected prompt metadata")
    lines = msg["content"].splitlines()
    if len(lines) != 5 or any(line[1:3] != ". " for line in lines[2:4]):
        raise ValueError("invalid choice layout")
    letters = "".join(sorted(line[0] for line in lines[2:4]))
    if letters not in ALPHABETS or case["case_id"] != digest(["v0.1b", msg["content"]])[:24]:
        raise ValueError("invalid tokens or prompt ID")
    return letters


def measured_case(model, case, tokens):
    letters = visible_letters(case)
    view = Field.from_case(case).observe()
    e = model.encode(view.field_text)
    snap = model.snapshot(view)
    natural = dict(
        generated_ids=snap.generated_ids, output_text=snap.output, finish_reason=snap.finish_reason
    )
    forced = {}
    vectors = []
    for c in letters:
        arm, logits = branch(model, view, tokens[c], snap.logits)
        if int(snap.logits.argmax()) == tokens[c] and arm != natural:
            raise ValueError("natural continuation mismatch")
        forced[c] = arm
        vectors.append(logits)
    record = dict(
        case_id=case["case_id"],
        prefix_id=view.prefix_id,
        state_rev=view.state_rev,
        token_position=snap.position,
        token_id=snap.token_id,
        natural=natural,
        arms=forced,
    )
    return record, e, snap.h, snap.logits, np.stack(vectors)


def observe(root, parent, *, protocol=design):
    """Use a version-specific frozen plan with the shared inference path."""
    expected = protocol()
    count = expected["n"]
    start = perf_counter()
    out = root / "runtime"
    out.mkdir(exist_ok=False)
    try:
        plan = read(root / "plan.json")
        if plan["design"] != expected or sha(parent / "complete.json") != PARENT:
            raise ValueError("design or parent drift")
        done = read(parent / "complete.json")
        check(parent, {k: done["files"][k] for k in ("bridge.npz", "manifest.json")})
        bridge = Bridge.load(parent / "bridge.npz")
        check(root / "inputs", plan["inputs"])
        cases = load_rows(root / "inputs/tasks.jsonl")
        if len(cases) != count or len({c["case_id"] for c in cases}) != count:
            raise ValueError("case count mismatch")
        model = FrozenModels("hf", "cuda", SEED)
        info = model.manifest()
        prior = read(parent / "manifest.json")
        if any(prior[k] != v for k, v in info.items()):
            raise ValueError("parent environment changed")
        tokens = {}
        for c in "".join(ALPHABETS):
            ids = model.gtok.encode(c, add_special_tokens=False)
            if (
                len(ids) != 1
                or ids[0] in model.stop_ids
                or ids[0] in tokens.values()
                or model.gtok.decode(ids) != c
            ):
                raise ValueError("require four distinct single tokens")
            tokens[c] = ids[0]
        run_id = digest([plan, info, tokens])
        write(
            out / "manifest.json",
            dict(
                run_id=run_id,
                plan_sha256=sha(root / "plan.json"),
                calibration_id=done["calibration_id"],
                parent_id=done["run_id"],
                tokens=tokens,
                model=info,
                hidden_edits=False,
                arm_order="alphabetical",
                array_index="records.jsonl line, zero based",
            ),
        )
        shape = (count, info["generator_vocab"])
        first = np.lib.format.open_memmap(
            out / "first.npy", mode="w+", shape=shape, dtype=np.float32
        )
        second = np.lib.format.open_memmap(
            out / "second.npy", mode="w+", shape=(count, 2, shape[1]), dtype=np.float32
        )
        es, hs = [], []
        matched = 0
        with (out / "records.jsonl").open("x", buffering=1) as f:
            for i, case in enumerate(cases):
                row, e, h, first[i], second[i] = measured_case(model, case, tokens)
                row["index"] = i
                matched += int(int(first[i].argmax()) in {tokens[k] for k in row["arms"]})
                f.write(dumps(row) + "\n")
                es.append(e)
                hs.append(h)
                if (i + 1) % 128 == 0 or i == 0:
                    print(f"{i + 1}/{count} {perf_counter() - start:.1f}s", flush=True)
        first.flush()
        second.flush()
        np.savez(out / "features.npz", **bridge.transform(np.stack(es), np.stack(hs)))
        check(root / "inputs", plan["inputs"])
        write(
            out / "complete.json",
            dict(
                run_id=run_id,
                matched_natural=matched,
                exact_prefills=count * 2,
                files={p.name: sha(p) for p in sorted(out.iterdir())},
                elapsed_s=perf_counter() - start,
            ),
        )
    except Exception as exc:
        write(out / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    observe(args.root, args.parent)
