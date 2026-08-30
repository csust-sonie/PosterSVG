#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/LLaMA-Factory" >&2
  exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target_root="$(cd "$1" && pwd)"
patch_root="$repo_root/llamafactory_patch"

if [[ ! -f "$target_root/pyproject.toml" || ! -d "$target_root/src/llamafactory" ]]; then
  echo "Not a LLaMA-Factory source tree: $target_root" >&2
  exit 1
fi

backup_root="$target_root/.postersvg_patch_backup_$(date +%Y%m%d_%H%M%S)"
while IFS= read -r -d '' source_file; do
  relative_path="${source_file#"$patch_root/"}"
  target_file="$target_root/$relative_path"
  backup_file="$backup_root/$relative_path"
  mkdir -p "$(dirname "$target_file")" "$(dirname "$backup_file")"
  if [[ -f "$target_file" ]]; then
    cp -a "$target_file" "$backup_file"
  fi
  cp -a "$source_file" "$target_file"
  echo "Applied $relative_path"
done < <(find "$patch_root" -type f -print0 | sort -z)

echo "PosterSVG patch applied. Backup: $backup_root"
