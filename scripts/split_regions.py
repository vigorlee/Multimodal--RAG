"""Split the region map into one JSON document per region."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "config.json",
        help="region map JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "storage" / "regions_output",
        help="directory for individual region documents",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.input.open(encoding="utf-8") as stream:
        data = json.load(stream)

    args.output.mkdir(parents=True, exist_ok=True)
    for region in data["regions"]:
        destination = args.output / f"{region['name']}.json"
        with destination.open("w", encoding="utf-8") as stream:
            json.dump(region, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        print(f"Wrote {destination}")


if __name__ == "__main__":
    main()

