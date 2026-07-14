<p align="right"><img src="assets/wi-studio-logo-black.svg" alt="Wi Studio" width="88"></p>

# On-device Recognition Benchmark — Wi Studio Open Lab

A small, offline-first harness for evaluating image/OCR/vision field extraction before a user trusts the result. It measures usable output, field acceptance, unsupported-value hallucinations and latency for single-photo versus multi-photo runs.

## Quickstart

```bash
python3 score/score.py \
  score/sample_predictions.json \
  score/sample_ground_truth.csv \
  --gates gates/acceptance_gates.json
```

The fixture is intentionally synthetic. A `GATE FAIL` in the sample is useful: it proves the harness can surface an unsafe hallucination instead of hiding it.

## Public contract

- `schema/recognition_output.schema.json` defines the prediction record.
- `dataset/ground_truth_template.csv` defines the human-reviewed truth table.
- `gates/acceptance_gates.json` is a starter threshold set, not a universal benchmark claim.
- `score/score.py` is dependency-free Python and never calls a network.

The harness accepts a prediction array and a ground-truth CSV. A field that is not visibly supported by the input should be `null`; returning a confident guess is counted as a hallucination for the relevant visibility field.

## What this is not

This is a scoring harness, not a published model leaderboard or a production accuracy claim. Add your own openly licensed or synthetic dataset, device run evidence and domain-specific thresholds before comparing systems.

## Privacy boundary

Do not commit real product photos, EXIF metadata, personal data, credentials or private model outputs. Keep raw images outside Git history and commit only a reviewed manifest or synthetic fixture.

## License and brand

Code is Apache-2.0. Documentation is CC BY 4.0. The Wi Studio artwork in `assets/` is a brand asset and is not covered by either license.

**Wi Studio Open Lab · by Wi**
