#!/usr/bin/env python3
"""Compare startup and resume-related records from two FTP1 training logs.

This script only uses the Python standard library. It is intended as a
portable replacement for the corresponding ``rg`` command when ripgrep is not
installed on the training machine.
"""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import re
import shlex
import sys


PATTERNS = (
    "Command:",
    "Running on:",
    "Using batch size per GPU",
    "Training config:",
    "Memory optimizations:",
    "Frozen FTP1 VLM",
    "Enabled torch.compile",
    "Enabled torch.profiler",
    "Resumed training",
    "Resume epoch alignment",
    "Validation step",
    "Config consistency check failed",
)

ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _clean_line(line: str) -> str:
    return ANSI_ESCAPE_RE.sub("", line).strip()


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _matching_lines(lines: list[str]) -> list[tuple[int, str]]:
    return [
        (line_number, cleaned)
        for line_number, line in enumerate(lines, start=1)
        if (cleaned := _clean_line(line)) and any(pattern in cleaned for pattern in PATTERNS)
    ]


def _extract_command(lines: list[str]) -> str | None:
    for line in lines:
        cleaned = _clean_line(line)
        marker_index = cleaned.find("Command:")
        if marker_index >= 0:
            return cleaned[marker_index + len("Command:") :].strip()
    return None


def _command_tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        # A partially written log can contain an unmatched quote. Falling back
        # to whitespace splitting still gives a useful best-effort comparison.
        return command.split()


def _print_matches(label: str, path: Path, matches: list[tuple[int, str]]) -> None:
    print(f"\n=== {label}: {path} ===")
    if not matches:
        print("No matching records found.")
        return
    for line_number, line in matches:
        print(f"{line_number}: {line}")


def _print_command_diff(old_command: str | None, new_command: str | None) -> None:
    print("\n=== Command argument diff (OLD -> NEW) ===")
    if old_command is None or new_command is None:
        missing = []
        if old_command is None:
            missing.append("OLD")
        if new_command is None:
            missing.append("NEW")
        print(f"Cannot compare commands: {' and '.join(missing)} log has no 'Command:' record.")
        return

    old_tokens = _command_tokens(old_command)
    new_tokens = _command_tokens(new_command)
    diff = list(
        difflib.unified_diff(
            old_tokens,
            new_tokens,
            fromfile="OLD command",
            tofile="NEW command",
            lineterm="",
        )
    )
    if not diff:
        print("Commands are identical.")
        return
    print("\n".join(diff))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and compare key records from pre-resume and post-resume FTP1 training logs."
    )
    parser.add_argument("old_log", type=Path, help="Training log before stopping")
    parser.add_argument("new_log", type=Path, help="Training log created by the resume run")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        old_lines = _read_lines(args.old_log)
        new_lines = _read_lines(args.new_log)
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    old_matches = _matching_lines(old_lines)
    new_matches = _matching_lines(new_lines)
    _print_matches("OLD", args.old_log, old_matches)
    _print_matches("NEW", args.new_log, new_matches)
    _print_command_diff(_extract_command(old_lines), _extract_command(new_lines))

    if not old_matches and not new_matches:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
