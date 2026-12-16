"""Apply the shared frozen measurement protocol to the new instruction."""

import argparse
from pathlib import Path

from ..position.observe import observe
from .design import design

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    observe(args.root, args.parent, protocol=design)
