"""Exploratory paired natural outcomes when only the instruction order changes."""

import argparse
from collections import Counter
import json
from pathlib import Path


def flows(records):
    answer = {}
    for letters in ("AB", "CD"):
        group = [r for r in records if r["alphabet"] == letters]
        cells = {
            (r["item_id"], r["target"], r["display"], r["wording"], r["mention_order"]): r
            for r in group
        }
        if len(cells) != len(group) or len(cells) != 1024:
            raise ValueError("unbalanced comparison")
        moves = Counter()
        sides = {}
        changed_start = changed_preference = 0
        for direction in (letters, letters[::-1]):
            side = [r for r in group if r["mention_order"] == direction]
            counts = Counter(r["outcome"] for r in side)
            sides[direction] = dict(
                n=len(side),
                preferred_correct=sum(r["d_gold"] > 0 for r in side),
                valid=counts["correct"] + counts["wrong_choice"],
                natural_start=sum(r["first_token"] != "other" for r in side),
                starts=dict(Counter(r["first_token"] for r in side)),
                outcomes=dict(counts),
            )
        for key, x in cells.items():
            if key[-1] != letters:
                continue
            y = cells[(*key[:-1], letters[::-1])]
            if x["prompt"].splitlines()[:-1] != y["prompt"].splitlines()[:-1]:
                raise ValueError("changed question or options")
            moves[x["outcome"] + " -> " + y["outcome"]] += 1
            changed_start += (x["first_token"] == "other") != (y["first_token"] == "other")
            changed_preference += x["d"] * y["d"] < 0
        answer[letters] = dict(
            **sides,
            transitions=dict(moves),
            changed_start=changed_start,
            changed_preference=changed_preference,
        )
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        json.dump(
            flows(list(map(json.loads, args.cases.read_text().splitlines()))),
            f,
            indent=2,
            sort_keys=True,
        )
