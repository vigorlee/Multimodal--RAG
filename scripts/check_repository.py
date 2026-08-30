"""Dependency-free repository checks used by CI."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JSON_FILES = (
    ROOT / "config.json",
    ROOT / "config" / "config.json",
    ROOT / "json_schema.json",
)
REQUIRED_ASSETS = (
    ROOT / "docs" / "assets" / "emkg-system-overview.png",
    ROOT / "docs" / "assets" / "habitat-objectnav-comparison.png",
    ROOT / "docs" / "assets" / "sim-to-real-tasks.png",
)
FORBIDDEN_TRACKED_SUFFIXES = (".zip", ".ckpt", ".pth", ".safetensors")
SECRET_PATTERNS = (
    re.compile(r"WANDB_API_KEY[^\n=]{0,20}=\s*['\"][0-9a-f]{40}['\"]"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
)


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [ROOT / item.decode() for item in result.stdout.split(b"\0") if item]


def main() -> int:
    failures: list[str] = []

    for path in JSON_FILES:
        try:
            with path.open(encoding="utf-8") as stream:
                json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"invalid JSON: {path.relative_to(ROOT)} ({exc})")

    for path in REQUIRED_ASSETS:
        if not path.is_file() or path.stat().st_size == 0:
            failures.append(f"missing README asset: {path.relative_to(ROOT)}")

    for path in tracked_files():
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith("qdrant_mm_db/"):
            failures.append(f"runtime database is tracked: {relative}")
        if path.suffix.lower() in FORBIDDEN_TRACKED_SUFFIXES:
            failures.append(f"generated/model artifact is tracked: {relative}")
        if not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if any(pattern.search(line) for pattern in SECRET_PATTERNS):
                failures.append(f"possible embedded credential: {relative}:{line_number}")

    if failures:
        print("Repository checks failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1

    print("Repository checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
