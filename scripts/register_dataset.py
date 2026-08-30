#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Register PosterSVG data in LLaMA-Factory.")
    parser.add_argument("llamafactory_root", type=Path)
    parser.add_argument("--data-file", required=True, help="Path to the released mixed SFT JSON file.")
    parser.add_argument("--force", action="store_true", help="Replace a conflicting existing entry.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    snippet_path = repo_root / "configs" / "dataset_info_postersvg.json"
    registry_path = args.llamafactory_root.resolve() / "data" / "dataset_info.json"
    if not registry_path.is_file():
        raise SystemExit(f"LLaMA-Factory dataset registry not found: {registry_path}")

    snippet = json.loads(snippet_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    data_file = str(Path(args.data_file).expanduser().resolve())
    for name, entry in snippet.items():
        entry["file_name"] = data_file
        if name in registry and registry[name] != entry and not args.force:
            raise SystemExit(f"Dataset {name!r} already exists with different settings; use --force to replace it.")
        registry[name] = entry

    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Registered {', '.join(snippet)} in {registry_path}")


if __name__ == "__main__":
    main()
