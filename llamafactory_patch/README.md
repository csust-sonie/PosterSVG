# LLaMA-Factory Patch

These files are the PosterSVG modifications used with the original
LLaMA-Factory `0.9.5.dev0` source snapshot. The snapshot did not retain Git
metadata, so an exact upstream commit is unavailable.

The patch adds Qwen3-VL/SAM2 integration, `SEG_MASK` supervision, segmentation
losses, and the related training arguments. Apply it from the PosterSVG root:

```bash
bash scripts/apply_llamafactory_patch.sh /path/to/LLaMA-Factory
```

The installer verifies the target layout and backs up every replaced file
inside the LLaMA-Factory directory before copying the PosterSVG versions.
