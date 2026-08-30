#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

test -f LICENSE
test -f postersvg/font_match.py
python3 -m py_compile postersvg/*.py poster-svg-eval/eval/**/*.py scripts/register_dataset.py
python3 -c 'import json; json.load(open("configs/dataset_info_postersvg.json", encoding="utf-8"))'
python3 -c 'import yaml; yaml.safe_load(open("configs/environment_liuzq.yml", encoding="utf-8"))'

echo "PosterSVG release checks passed."
