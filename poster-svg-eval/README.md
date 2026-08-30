# Poster SVG Evaluation

This repository contains the evaluation code for poster vectorization. The main table reports:

| Metric | Direction | Meaning |
| --- | --- | --- |
| Valid Rate | ↑ | Fraction of predicted SVG files that can be parsed and rendered. |
| LPIPS | ↓ | Perceptual distance between the ground-truth image and rendered prediction. |
| SSIM | ↑ | Structural similarity between the ground-truth image and rendered prediction. |
| DINO Sim. | ↑ | Cosine similarity between DINOv2 image features. |
| Vis. Score | ↑ | Mean of `clamp(1 - LPIPS)`, `clamp(SSIM)`, and `clamp(DINO Sim.)`. |
| Text Occ-F1 | ↑ | Character-bag F1 over editable SVG `<text>` nodes only. |
| CP Ratio | ≈1 | Diagnostic complexity ratio: predicted control points / ground-truth control points. |
| Overall | ↑ | `0.6 * Vis. Score + 0.4 * Text Occ-F1`. |
| Eff. Overall | ↑ | `Valid Rate * Overall`. |

## Input Format

Batch evaluation uses a CSV manifest with one row per sample:

```csv
sample_id,gt_svg,pred_svg,gt_image,pred_image
example_001,examples/gt/example_001.svg,examples/pred/example_001.svg,examples/gt/example_001.png,examples/pred/example_001.png
```

Required fields:

- `gt_svg`: ground-truth SVG.
- `pred_svg`: predicted SVG.
- `gt_image`: ground-truth PNG/raster image.
- `pred_image`: rendered PNG/raster image of `pred_svg`.

For fair visual metrics, `pred_image` must be rendered from `pred_svg`; do not copy the ground-truth image into this field.

## Usage

Requires Python >= 3.10.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run batch evaluation:

```bash
python -m eval.cli.eval_batch \
  --manifest examples/manifest.csv \
  --out-dir outputs/example
```

Main outputs:

- `main_summary.json`: compact summary for the main table.
- `main_results.csv`: per-sample compact metrics.
- `results.json` and `results.csv`: full per-sample records.
- `per_sample/*.json`: one JSON file per evaluated sample.

## Notes

- Text Occ-F1 only reads editable `<text>` elements. It intentionally does not score font, color, size, or rasterized text.
- CP Ratio is a diagnostic metric and is not included in Overall. It can be unstable when the ground-truth SVG is mostly `<image>` or `<foreignObject>` rather than editable vector primitives.
- DINOv2 features are loaded through `transformers`. If you use an offline environment, prepare the DINOv2 checkpoint locally or update the model path inside `eval/metrics/visual.py`.
