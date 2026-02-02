# MLLM Eval Kit

A focused evaluation toolkit for multimodal LLM experiments.

`mllm-eval-kit` standardizes quick offline checks for captioning and visual QA tasks with confidence intervals.

## Why this project

Multimodal experiments often report only one aggregate score, which is fragile and hard to compare. This toolkit adds:
- normalized exact match
- token-level F1
- ROUGE-L
- bootstrap confidence intervals

## Input format

JSONL file where each row contains:

```json
{"id":"sample-1","prediction":"two dogs on a beach","reference":"two dogs running on the beach"}
```

`reference` can be a string or a list of acceptable answers.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .

mllm-eval --predictions examples/predictions.jsonl --bootstrap 300
```

## Example output

```json
{
  "num_samples": 5,
  "exact_match": 0.4,
  "token_f1": 0.7833,
  "rouge_l": 0.7421,
  "bootstrap_ci": {
    "token_f1": [0.68, 0.86],
    "rouge_l": [0.63, 0.82]
  }
}
```

## Research extensions

- Plug in model-graded factuality checks.
- Add grounding-aware metrics for region-level references.
- Add per-category dashboards (OCR, chart QA, reasoning).

## License

MIT

## Notes

- Designed for fast iteration in research loops.
- Can be embedded in CI for model checkpoint comparisons.
