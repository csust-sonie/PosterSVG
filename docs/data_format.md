# Data Format

PosterSVG training data follows the LLaMA-Factory ShareGPT-style JSON format. This document summarizes the fields used by the released code.

## Common Fields

- `id`: unique sample id.
- `images`: image paths consumed by the multimodal processor.
- `conversations`: ShareGPT-style message list with `from` and `value` fields.
- `case_id`: source poster/case id.
- `canvas_size`: `[width, height]` of the original poster canvas.

## Stage-1 Skeleton Records

Stage-1 records map the full poster image to a global semantic SVG skeleton.

Common fields:

- `id`
- `images`
- `conversations`
- `case_id`
- `canvas_size`
- `node_count`
- `roles`

The assistant response is a full SVG skeleton. Top-level nodes use global `bbox="[xmin, ymin, xmax, ymax]"` attributes and semantic `data-role` labels such as `text`, `simple_decor`, and `complex_decor`.

## Stage-2 Node-Level Records

Stage-2 records map a boxed full-image cue to one target SVG/XML node fragment.

Common fields:

- `id`
- `images`
- `conversations`
- `case_id`
- `token_id`
- `canvas_size`
- `bbox`
- `type`
- `tag`
- `model`
- `order`
- `prompt_role`
- `seg_target`
- `seg_target_reason`
- `step_index`
- `stage2_input_mode`

The released main method uses `stage2_input_mode = "boxed_full"`. The assistant response should contain only the target SVG/XML node fragment, without a surrounding `<svg>` wrapper.

## SEG_MASK-Enriched Records

SEG_MASK-enriched records are Stage-2 records for complex foreground image assets. They add segmentation supervision fields:

- `seg_mask_path`: path to the crop-level binary mask PNG.
- `sam_feat_path`: path to the cached SAM2 feature tensor.
- `seg_valid`: whether mask supervision is valid for this sample.
- `seg_source`: how the mask was matched, for example `token_id+step_crop`.
- `seg_members`: image token ids covered by this supervision target.
- `seg_invalid_reason`: empty for valid records; otherwise documents why supervision is unavailable.

For valid foreground image targets, the assistant response uses `href="__SEG_MASK__"`. During training, the patched LLaMA-Factory pipeline uses the enriched mask and SAM2 feature fields for segmentation supervision.

## Mixed Training File

The final training file referenced by `configs/dataset_info_postersvg.json` is produced by combining Stage-1, Stage-2 node-level, and optional SEG_MASK-enriched records with `postersvg/build_mixed_sft.py`.
