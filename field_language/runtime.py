"""Observe only. This module needs plan.json and inputs/, never the offline directory."""

from dataclasses import asdict
from time import perf_counter

import numpy as np

from .bridge import fit
from .field import BudgetExceeded, Field, digest
from .files import CONTRACT, NORMAL, check, dumps, load_rows, read, sha, sources, write


def measure(model, case, run_id, logit_store, index, bridge, calibration_id):
    start = perf_counter()
    state = Field.from_case(case)
    view = state.observe()
    e = model.encode(view.field_text)
    slots = (
        [e]
        if len(view.turns) == 1
        else [model.encode(f"{role}: {text}") for role, text in view.turns]
    )
    snap = model.snapshot(view, decode=bridge is not None)
    if (snap.state_rev, snap.prefix_id) != (view.state_rev, view.prefix_id):
        raise ValueError("prefix_mismatch")
    meta = dict(
        run_id=run_id,
        episode_id=state.episode_id,
        case_id=case["case_id"],
        prefix_id=view.prefix_id,
        state_rev=view.state_rev,
        visible_event_ids=view.visible_event_ids,
        layer_index=model.layer,
        token_position=snap.position,
        token_id=snap.token_id,
        condition="observe_only",
        action_taken="none",
        edit_norm=0.0,
        calibration_id=calibration_id,
        status="ok",
        entropy=snap.entropy,
        output_text=snap.output,
        generated_ids=snap.generated_ids,
        finish_reason=snap.finish_reason,
        h_pre_ref=f"h[{index}]",
        e_ref=f"e[{index}]",
    )
    if bridge is not None:
        values = bridge.transform(e[None], snap.h[None])
        score = float(values["score"][0])
        logit_store[index] = snap.logits
        meta.update(
            score_pre=score,
            above_threshold=score > bridge.threshold,
            r_pre_ref=f"r[{index}]",
            logits_base_ref=f"logits.npy[{index}]",
        )
        state = state.commit(view, snap.output, f"{run_id}/{case['case_id']}")
        slots.append(model.encode(f"assistant: {snap.output}"))
    meta.update(
        final_rev=state.state_rev,
        slot_count=len(slots),
        state=asdict(state),
        latency_ms=(perf_counter() - start) * 1000,
    )
    return meta, e, snap.h, slots


def _collect(inputs, runtime, group, model, info, run_id, bridge=None, calibration_id=None):
    cases = load_rows(inputs / f"{group}.jsonl")
    logits = None
    if bridge is not None:
        logits = np.lib.format.open_memmap(
            runtime / "logits.npy",
            mode="w+",
            shape=(len(cases), info["generator_vocab"]),
            dtype="float32",
        )
    es, hs, slots = [], [], []
    rejected = 0
    with (runtime / f"{group}.jsonl").open("x", buffering=1) as out:
        for i, case in enumerate(cases):
            try:
                meta, e, h, vectors = measure(
                    model, case, run_id, logits, i, bridge, calibration_id
                )
            except (BudgetExceeded, FloatingPointError) as exc:
                rejected += 1
                out.write(
                    dumps(dict(case_id=case["case_id"], status=str(exc), action_taken="none"))
                    + "\n"
                )
                continue
            meta.update(
                slot_start=len(slots),
                field_revision=info["model_revisions"]["encoder"],
                generator_revision=info["model_revisions"]["generator"],
                tokenizer_revision=info["tokenizer_revisions"],
            )
            slots.extend(vectors)
            es.append(e)
            hs.append(h)
            out.write(dumps(meta) + "\n")
            if (i + 1) % 64 == 0 or i + 1 == len(cases):
                print(f"{group} {i + 1}/{len(cases)}", flush=True)
    if logits is not None:
        logits.flush()
    if rejected:
        raise ValueError(f"{group}: {rejected} rejected prefixes. Cohort incomplete, no estimates.")
    e, h = np.stack(es), np.stack(hs)
    arrays = {"e": e, "h": h} if bridge is None else bridge.transform(e, h)
    np.savez(runtime / f"{group}.npz", **arrays, slots=np.stack(slots))
    return e, h


def observe(root, backend, device):
    from .models import FrozenModels

    start = perf_counter()
    plan = read(root / "plan.json")
    if plan["contract"] != CONTRACT or plan["sources"] != sources():
        raise ValueError("source or contract drift after preparation")
    if plan["profile"] == "pilot" and backend != "hf":
        raise ValueError("Tiny random models are for smoke checks only.")
    inputs, runtime = root / "inputs", root / "runtime"
    check(inputs, plan["inputs"])
    runtime.mkdir()
    try:
        model = FrozenModels(backend, device, plan["seed"])
        info = model.manifest()
        run_id = digest([plan, info])
        write(
            runtime / "manifest.json",
            dict(run_id=run_id, plan_sha256=sha(root / "plan.json"), execution_ready=True, **info),
        )
        common = dict(inputs=inputs, runtime=runtime, model=model, info=info, run_id=run_id)
        normal = [_collect(group=g, **common) for g in NORMAL]
        bridge = fit(*normal, rank=CONTRACT["rank"])
        bridge.save(runtime / "bridge.npz")
        calibration_id = digest([run_id, sha(runtime / "bridge.npz")])
        _collect(group="tasks", bridge=bridge, calibration_id=calibration_id, **common)
        check(inputs, plan["inputs"])
        write(
            runtime / "complete.json",
            dict(
                run_id=run_id,
                calibration_id=calibration_id,
                files={p.name: sha(p) for p in sorted(runtime.iterdir())},
                elapsed_s=perf_counter() - start,
            ),
        )
    except Exception as error:
        write(runtime / "failure.json", dict(error=type(error).__name__, message=str(error)))
        raise
