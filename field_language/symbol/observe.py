"""Same v0.1b model, decoding and calibration. No option labels in the last line."""

import argparse
from pathlib import Path

from ..position.observe import observe as measure
from .design import design


def observe(root, parent):
    measure(root, parent, protocol=design)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    observe(args.root, args.parent)
