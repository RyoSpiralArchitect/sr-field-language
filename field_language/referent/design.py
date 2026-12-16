"""One additional cue with three fixed historical comparisons."""

from pathlib import Path

from ..files import sha
from ..symbol.design import COUNT, design as symbol_design

INSTRUCTION = "選択肢の先頭の記号を1文字だけで答えてください。"
BASELINE = "a5cb844b7e4d764b6b5201321b7a9aa462ae3d79d04e2b99a748de153fe3363e"
BASE_RUN = "63b480180e21755cb60f38ff4a38c6426a45996e41dcc6382292847aa07b61e9"
MARGIN = 0.05


def design():
    prior = symbol_design()
    here = Path(__file__).parent
    return dict(
        stage="v0.1b.2",
        n=COUNT,
        seed=prior["seed"],
        instruction=INSTRUCTION,
        baseline_complete=BASELINE,
        baseline_run=BASE_RUN,
        primary="referent minus generic, CD, simultaneous descriptive criteria",
        criteria=dict(
            unlisted_start="upper endpoint < 0 for A/B starts on C/D prompts",
            immediate="lower endpoint > -margin for immediate EOS after forcing C or D",
            margin=MARGIN,
        ),
        secondary=[
            "off-list single token followed by EOS",
            "natural outcomes including starts, wrong choices, invalid EOS and length",
            "upper versus lower row, preference flips, task, AB and both named cues",
        ],
        bootstrap=prior["bootstrap"],
        controls="same four lines, no duplicate generic responses, one pass, no hidden edits",
        parent_runtime_complete=prior["parent_runtime_complete"],
        prior=prior,
        files={
            name: sha(here / name)
            for name in (
                "design.py",
                "prepare.py",
                "observe.py",
                "effects.py",
                "analyze.py",
                "../symbol/analyze.py",
            )
        },
    )
