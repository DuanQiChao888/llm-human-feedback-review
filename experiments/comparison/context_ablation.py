"""Paired contrast of two real forward passes of the same frozen GPT-2 checkpoint."""

import argparse
from pathlib import Path
import numpy as np
from common import OUTPUT, PROTO, TASKS, csv_file
from summarize import read, means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    full = read(out / "gpt2_scores.csv")
    answer = read(out / "gpt2_answer_only_scores.csv")
    assert full.keys() == answer.keys()
    summary = []
    for i, task in enumerate(TASKS):
        keys = sorted(k for k in full if k[0] == task)
        assert len(keys) == 256 and all(
            full[k]["prompt_hash"] == answer[k]["prompt_hash"] for k in keys
        )
        bootstrap = np.random.default_rng(PROTO["seed"] + i).integers(
            len(keys), size=(5000, len(keys))
        )
        flags = []
        cells = {}
        for name, results in [("full", full), ("answer_only", answer)]:
            marks = np.array(
                [0.5 + 0.5 * np.sign(float(results[k]["margin"])) for k in keys]
            )
            cells[name] = marks
            clipped = np.array(
                [
                    max(
                        int(results[k]["chosen_tokens"]),
                        int(results[k]["rejected_tokens"]),
                    )
                    > 512
                    for k in keys
                ]
            )
            identical = np.array([bool(int(results[k]["encoded_tie"])) for k in keys])
            assert np.all(marks[identical] == 0.5)
            flags.append((int(clipped.sum()), int(identical.sum())))
        diff = cells["full"] - cells["answer_only"]
        point, lo, hi = means(diff, bootstrap)
        summary.append(
            dict(
                task=task,
                pairs=len(keys),
                full_agreement=cells["full"].mean(),
                answer_only_agreement=cells["answer_only"].mean(),
                full_minus_answer=point,
                lo95=lo,
                hi95=hi,
                full_better=int((diff > 0).sum()),
                answer_better=int((diff < 0).sum()),
                unchanged=int((diff == 0).sum()),
                full_clipped_pairs=flags[0][0],
                full_identical_pairs=flags[0][1],
                answer_clipped_pairs=flags[1][0],
                answer_identical_pairs=flags[1][1],
            )
        )
    csv_file(out / "context_ablation.csv", summary)


if __name__ == "__main__":
    main()
