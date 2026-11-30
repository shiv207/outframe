"""Freeze a mixed occupancy corpus and separate new test scenes from replay scenes."""

import argparse
import json
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path

from outframe.scene import write_json
from outframe.training import load_manifest


def scene(row: dict) -> tuple[str, str]:
    return row["source"], row["scene_id"]


def load_document(path: Path) -> dict:
    document = json.loads(path.read_text())
    if document.get("source") != "mixed" or document.get("schema_version") != 2:
        raise ValueError(f"Expected a mixed v2 completion manifest in {path}")
    return document


def combine(output: Path, previous: Path, components: list[Path]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    earlier_rows = [row for row in load_document(previous)["samples"] if row["split"] != "probe"]
    earlier_roles = {scene(row): row["split"] for row in earlier_rows}
    rows, pins = [], []
    documents = [load_document(component) for component in components]
    for component, document in zip(components, documents, strict=True):
        load_manifest(component, 16)
        pins.append({"path": str(component), "sha256": sha256(component.read_bytes()).hexdigest()})
        for row in document["samples"]:
            if row["split"] == "probe":
                continue
            if scene(row) in earlier_roles and earlier_roles[scene(row)] != row["split"]:
                raise ValueError(f"Scene changed splits relative to earlier training: {scene(row)}")
            destination = output / row["path"]
            if destination.exists() and sha256(destination.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Sample paths collide at {destination}")
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".tmp")
                shutil.copyfile(component.parent / row["path"], temporary)
                temporary.replace(destination)
            rows.append(row)

    by_path = {row["path"]: row for row in rows}
    if len(by_path) != len(rows) or any(by_path.get(row["path"]) != row for row in earlier_rows):
        raise ValueError("Merged corpus must retain the earlier samples and have unique paths")
    tests = [row for row in rows if row["split"] == "test"]
    fresh = [row for row in tests if scene(row) not in earlier_roles]
    replay = [row for row in tests if scene(row) in earlier_roles]
    if not fresh or not replay:
        raise ValueError("A new experiment needs fresh test scenes and the prior test controls")

    for label, subset in (("fresh", fresh), ("replay", replay)):
        path = output / f"holdout-{label}.json"
        write_json(path, {"source": "mixed", "schema_version": 2, "samples": subset})
        load_manifest(path, 16)
    staged = output / "manifest.staged.json"
    write_json(staged, {**documents[0], "samples": rows, "component_manifests": pins})
    load_manifest(staged, 16)
    staged.replace(output / "manifest.json")

    counts = Counter((row["split"], row["source"]) for row in rows)
    print("Training corpus:", sorted(counts.items()))
    print("Fresh test scenes:", sorted({scene(row) for row in fresh}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("components", type=Path, nargs="+")
    args = parser.parse_args()
    combine(args.output, args.previous, args.components)
