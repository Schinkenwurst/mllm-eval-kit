from __future__ import annotations

import argparse
import json
from statistics import mean

from .bootstrap import bootstrap_ci
from .metrics import exact_match, rouge_l, token_f1


def _as_list(reference: str | list[str]) -> list[str]:
    if isinstance(reference, list):
        return reference
    return [reference]


def _best_score(pred: str, refs: list[str], metric_fn) -> float:
    return max(metric_fn(pred, r) for r in refs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multimodal model outputs.")
    parser.add_argument("--predictions", required=True, help="Path to JSONL with prediction/reference")
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    em_scores: list[float] = []
    f1_scores: list[float] = []
    rl_scores: list[float] = []

    with open(args.predictions, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pred = row["prediction"]
            refs = _as_list(row["reference"])

            em_scores.append(_best_score(pred, refs, exact_match))
            f1_scores.append(_best_score(pred, refs, token_f1))
            rl_scores.append(_best_score(pred, refs, rouge_l))

    result = {
        "num_samples": len(em_scores),
        "exact_match": round(mean(em_scores), 4) if em_scores else 0.0,
        "token_f1": round(mean(f1_scores), 4) if f1_scores else 0.0,
        "rouge_l": round(mean(rl_scores), 4) if rl_scores else 0.0,
        "bootstrap_ci": {
            "token_f1": bootstrap_ci(f1_scores, rounds=args.bootstrap),
            "rouge_l": bootstrap_ci(rl_scores, rounds=args.bootstrap),
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
