from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_nav_agent.mapping.map_associator import build_candidate_semantic_graph
from semantic_nav_agent.mapping.observation_normalizer import normalize_photo_observations
from semantic_nav_agent.vision.photo_parser import PROJECT_ROOT, resolve_path


def output_path_for(description_path: Path, output_dir: Path) -> Path:
    name = description_path.name.replace(".description.json", ".candidate_map.json")
    if name == description_path.name:
        name = f"{description_path.stem}.candidate_map.json"
    return output_dir / name


def iter_description_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.glob("*.description.json"))


def build_observation_maps(
    input_path: str | Path = PROJECT_ROOT / "data" / "photo_descriptions",
    output_dir: str | Path = PROJECT_ROOT / "data" / "observation_maps",
    viewpoint_id: str | None = None,
) -> list[Path]:
    source = resolve_path(input_path)
    output = resolve_path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    files = iter_description_files(source)
    if not files:
        raise FileNotFoundError(f"No *.description.json files found in {source}")

    written: list[Path] = []
    for description_path in files:
        normalized = normalize_photo_observations(description_path, viewpoint_id=viewpoint_id)
        graph = build_candidate_semantic_graph(normalized)
        target = output_path_for(description_path, output)
        with target.open("w", encoding="utf-8") as f:
            json.dump(graph, f, ensure_ascii=False, indent=2)
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build no-geometry candidate semantic maps from photo description JSON files."
    )
    parser.add_argument("--input", default="data/photo_descriptions", help="Description JSON file or directory.")
    parser.add_argument("--output-dir", default="data/observation_maps", help="Output directory for candidate maps.")
    parser.add_argument("--viewpoint-id", default=None, help="Optional fixed viewpoint id.")
    args = parser.parse_args()

    written = build_observation_maps(
        input_path=args.input,
        output_dir=args.output_dir,
        viewpoint_id=args.viewpoint_id,
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
