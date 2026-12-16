# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Check the working template against the last installer revision on this branch."""

from pathlib import Path
import subprocess


REVISION = "compat/installer_revision"
TEMPLATE = "install.sh.in"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def check_revision(previous: int, baseline: int, current: int, changed: bool) -> None:
    if current <= 0 or current < baseline or current <= previous:
        raise ValueError(f"{REVISION} must increase on each revision change")
    if changed and current == baseline:
        raise ValueError(f"{TEMPLATE} changed since revision {baseline}, increase {REVISION}")


def main() -> None:
    history = git("log", "--first-parent", "-2", "--format=%H", "--", REVISION).decode().splitlines()
    if len(history) != 2:
        raise SystemExit(f"need the last two changes to {REVISION}, fetch full history")
    latest, prior = history
    try:
        check_revision(
            int(git("show", f"{prior}:{REVISION}")),
            int(git("show", f"{latest}:{REVISION}")),
            int(Path(REVISION).read_text()),
            Path(TEMPLATE).read_bytes() != git("show", f"{latest}:{TEMPLATE}"),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
