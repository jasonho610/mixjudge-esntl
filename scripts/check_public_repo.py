#!/usr/bin/env python3
"""Compliance scan: refuse to ship anything that should not leave the lab.

Seven checks, each one a thing the rebuild plan says must not reach a public
repository:

  1. no private filesystem paths (`/Users/...`, `/home/...`);
  2. no GPU-server paths (`/workspace/...`);
  3. no credentials, tokens, or keys;
  4. no model weights, corpus audio, or rendered audio;
  5. no file above the size limit;
  6. every file is text this repository is meant to carry; and
  7. the licence and attribution files are present and non-empty.

Run it from the repository root. Exits non-zero on the first category with a
finding, after reporting every finding in every category.

    python scripts/check_public_repo.py
    python scripts/check_public_repo.py --max-bytes 2000000
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent.parent

DEFAULT_MAX_BYTES = 1_000_000

# Binary payloads this repository must never contain. Audio and weights are
# the two that would actually breach a licence.
FORBIDDEN_SUFFIXES = {
    ".wav": "rendered or corpus audio",
    ".flac": "rendered or corpus audio",
    ".mp3": "rendered or corpus audio",
    ".m4a": "rendered or corpus audio",
    ".ogg": "rendered or corpus audio",
    ".aif": "rendered or corpus audio",
    ".aiff": "rendered or corpus audio",
    ".pt": "model weights",
    ".pth": "model weights",
    ".ckpt": "model weights",
    ".safetensors": "model weights",
    ".bin": "model weights",
    ".npy": "serialized array",
    ".npz": "serialized array",
    ".h5": "serialized array",
    ".zip": "opaque archive",
    ".tar": "opaque archive",
    ".gz": "opaque archive",
}

# Text file types this repository is meant to carry. Anything else is reported
# so a new binary cannot arrive unnoticed under an extension nobody listed.
ALLOWED_SUFFIXES = {
    ".py", ".md", ".toml", ".yaml", ".yml", ".json", ".cff", ".txt", ".cfg",
    ".ini", ".svg", ".pdf", ".gitignore", ".typed", ".sh", "",
}

PRIVATE_PATH = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
WORKSPACE_PATH = re.compile(r"/workspace/[A-Za-z0-9._/-]*")

SECRET_PATTERNS = [
    (re.compile(r"hf_[A-Za-z0-9]{34,}"), "Hugging Face token"),
    (re.compile(r"ghp_[A-Za-z0-9]{36,}"), "GitHub personal access token"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{50,}"), "GitHub fine-grained token"),
    (re.compile(r"sk-[A-Za-z0-9]{32,}"), "OpenAI-style API key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key id"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
    (re.compile(r"(?i)\b(?:api[_-]?key|secret|passwd|password|access[_-]?token)"
                r"\s*[=:]\s*['\"][^'\"]{8,}['\"]"), "inline credential"),
]

# This file necessarily contains the patterns it searches for.
SELF = Path(__file__).name


def tracked_files() -> list[Path]:
    """Every file git would ship, so ignored build output is never scanned."""
    out = subprocess.run(["git", "-C", str(PUBLIC), "ls-files"],
                         capture_output=True, text=True, check=False)
    if out.returncode == 0 and out.stdout.strip():
        return [PUBLIC / line for line in out.stdout.splitlines()
                if (PUBLIC / line).is_file()]
    # Not a git repository yet: fall back to walking, minus the usual noise.
    skip = {".git", "__pycache__", ".venv", "venv", "build", "dist",
            ".pytest_cache", ".ruff_cache"}
    return [p for p in PUBLIC.rglob("*")
            if p.is_file() and not (set(p.relative_to(PUBLIC).parts) & skip)]


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
                    help=f"per-file size limit (default {DEFAULT_MAX_BYTES})")
    args = ap.parse_args()

    files = tracked_files()
    findings: dict[str, list[str]] = {
        "private paths": [],
        "workspace paths": [],
        "credentials": [],
        "forbidden payloads": [],
        "oversized files": [],
        "unexpected file types": [],
        "missing legal files": [],
    }

    for path in sorted(files):
        rel = path.relative_to(PUBLIC)
        suffix = path.suffix.lower()

        if suffix in FORBIDDEN_SUFFIXES:
            findings["forbidden payloads"].append(
                f"{rel}: {FORBIDDEN_SUFFIXES[suffix]}")
            continue

        size = path.stat().st_size
        if size > args.max_bytes:
            findings["oversized files"].append(
                f"{rel}: {size:,} bytes > {args.max_bytes:,}")

        if suffix not in ALLOWED_SUFFIXES and rel.name not in {
                "LICENSE", "NOTICE", "CITATION.cff", ".gitignore"}:
            findings["unexpected file types"].append(f"{rel}: suffix {suffix!r}")

        text = read_text(path)
        if text is None:
            findings["unexpected file types"].append(f"{rel}: not UTF-8 text")
            continue

        if rel.name == SELF:
            continue

        for n, line in enumerate(text.splitlines(), start=1):
            if PRIVATE_PATH.search(line):
                findings["private paths"].append(
                    f"{rel}:{n}: {line.strip()[:90]}")
            if WORKSPACE_PATH.search(line):
                findings["workspace paths"].append(
                    f"{rel}:{n}: {line.strip()[:90]}")
            for pattern, label in SECRET_PATTERNS:
                if pattern.search(line):
                    findings["credentials"].append(f"{rel}:{n}: {label}")

    for name in ("LICENSE", "NOTICE", "CITATION.cff", "README.md"):
        path = PUBLIC / name
        if not path.is_file() or path.stat().st_size == 0:
            findings["missing legal files"].append(f"{name}: missing or empty")

    print(f"scanned {len(files)} tracked files under {PUBLIC.name}/\n")
    failed = False
    for category, items in findings.items():
        if items:
            failed = True
            print(f"FAIL {category} ({len(items)})")
            for item in items[:20]:
                print(f"       {item}")
            if len(items) > 20:
                print(f"       ... and {len(items) - 20} more")
        else:
            print(f"PASS {category}")

    if failed:
        print("\ncompliance scan FAILED")
        return 1
    print("\ncompliance scan passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
