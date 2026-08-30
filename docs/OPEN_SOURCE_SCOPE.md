# Open-source scope

Included for the main method:

- skeleton planning data script: `build_sft1.py`
- node-level SVG/SEG_MASK data script: `build_sft2.py`
- mixed multi-task SFT script: `build_mixed_sft.py`
- segmentation supervision scripts: `build_mask.py`, `enrich_sft2_with_seg_fields.py`
- step decomposition: `step.py`
- inference pipeline: `inferDOM.py`, `inpaint.py`
- shared utilities required by the above scripts
- LLaMA-Factory files modified for QwenVLWithSAM and segmentation loss
- main training config
- evaluation code in `poster-svg-eval/`
- one complete inference example in `examples/case_001/`
- installation, dataset registration, and release validation scripts
- runtime dependency and license files

Excluded:

- raw datasets and generated SFT JSON files
- Qwen/SAM model weights and tokenizer assets
- LLaMA-Factory checkpoints and LoRA outputs
- VFig/OmniSVG/LayerD/other baseline repositories
- GPT comparison scripts and outputs
- M0-M3 ablation data-generation scripts
