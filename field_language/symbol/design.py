"""Freeze the matched comparison before the label-free instruction is observed."""

from pathlib import Path
from ..files import sha
from ..position.design import design as position_design

INSTRUCTION = "記号を1文字だけで答えてください。"
COUNT = 1024
BASELINE = "a732181fbdc2ff71d36d131fb9418316f5e9cde40c105dc0e0d6064a004254e6"
BASE_RUN = "0a0478a994bf2b44a525fcd5651c0293ee51e445ee3a993dca9ed63cda6bca7a"


def design():
    prior = position_design()
    here = Path(__file__).parent
    return dict(
        stage="v0.1b.1",
        n=COUNT,
        seed=prior["seed"],
        instruction=INSTRUCTION,
        baseline_complete=BASELINE,
        baseline_run=BASE_RUN,
        primary="immediate greedy EOS, lower vs upper option row, separately for AB and CD",
        comparisons=["no names", "no names minus equally weighted forward/reverse"],
        secondary=[
            "letter",
            "gold",
            "EOS mass",
            "EOS log odds",
            "natural choice and outcomes",
            "separate forward and reverse comparisons",
            "per letter",
            "per task",
        ],
        bootstrap=prior["bootstrap"],
        controls="same body, wording, row order and label assignment",
        parent_runtime_complete=prior["parent_runtime_complete"],
        core=prior["core"],
        contract=prior["parent_contract"],
        position_sources=prior["files"],
        files={
            name: sha(here / name)
            for name in (
                "design.py",
                "prepare.py",
                "observe.py",
                "effects.py",
                "../position/analyze.py",
            )
        },
    )
