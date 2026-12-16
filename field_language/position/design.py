"""Constants and hashes shared by the independent preparation and measurement stages."""

from pathlib import Path
from ..files import CONTRACT, sha, sources

COUNT = 2048
SEED = 20261216
PARENT = "d503ab58118abebd25763204f68cbee1bdeeb1bebf21b221c37558b67608cfda"
ALPHABETS = ("AB", "CD")
ENDINGS = {"short": "はどちらですか。", "long": "として当てはまるものを選んでください。"}
TASKS = ("quotation", "correction", "negation", "reference")


def design():
    here = Path(__file__).parent
    return dict(
        stage="v0.1b",
        parent_runtime_complete=PARENT,
        seed=SEED,
        n=COUNT,
        families_per_task=16,
        alphabets=list(ALPHABETS),
        wordings=ENDINGS,
        prompts_per_item=32,
        forced_per_prompt=2,
        natural_per_prompt=1,
        primary="AB fixed-token immediate greedy EOS",
        contrasts=["B-A", "last-first displayed row", "last-first instruction mention"],
        secondary=[
            "D-C replication",
            "gold-foil",
            "short-long",
            "EOS mass",
            "EOS log odds",
            "choice preference",
            "first-token mass",
            "natural outcome",
            "continuation text",
        ],
        bootstrap={"draws": 2000, "cluster": "item within task", "interval": "percentile 95%"},
        controls="whole crossing of gold assignment, row order, mention order, wording, alphabet",
        inference="one frozen pass, no hidden intervention, no early stopping",
        parent_contract=CONTRACT,
        core=sources(),
        files={
            name: sha(here / name)
            for name in (
                "__init__.py",
                "items.py",
                "effects.py",
                "design.py",
                "prepare.py",
                "observe.py",
                "../axes/observe.py",
                "../axes/analyze.py",
            )
        },
    )
