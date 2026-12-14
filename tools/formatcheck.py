#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Check repository files for UTF-8 encoding, trailing newlines, and trailing whitespace."""

from pathlib import Path
import sys

TEXT_EXTS = {".py", ".json", ".ftl", ".md", ".sh", ".txt", ".pub", ".keyid", ".in", "Makefile", "LICENSE"}
CANONICAL_JSON_FILES = {Path("examples/platform.json")}
BINARY_FILES = {
    Path("pins/update-pq-root.pub"),
    Path("src/solstone_platform/pin_resources/update-pq-root.pub"),
}


def check_file(path: Path, *, require_trailing_newline: bool = True) -> list[str]:
    errors = []
    try:
        raw = path.read_bytes()
    except Exception as err:
        return [f"could not read: {err}"]

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as err:
        return [f"not valid UTF-8: {err}"]

    if require_trailing_newline and raw and not raw.endswith(b"\n"):
        errors.append("missing trailing newline")

    lines = text.splitlines()
    for idx, line in enumerate(lines, 1):
        if line.endswith(" ") or line.endswith("\t"):
            errors.append(f"line {idx} has trailing whitespace")

    return errors


def main() -> int:
    repo_root = Path(__file__).parent.parent
    has_errors = False

    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        # dist/ is build output. A packed sentence may end with a space.
        if any(part in (".git", "__pycache__", "testdata", "dist") for part in path.parts):
            continue

        if path.suffix in TEXT_EXTS or path.name in TEXT_EXTS:
            relative_path = path.relative_to(repo_root)
            if relative_path in BINARY_FILES:
                continue
            errs = check_file(
                path,
                require_trailing_newline=relative_path not in CANONICAL_JSON_FILES,
            )
            if errs:
                has_errors = True
                for e in errs:
                    print(f"{relative_path}: {e}")

    return 1 if has_errors else 0


if __name__ == "__main__":
    sys.exit(main())
