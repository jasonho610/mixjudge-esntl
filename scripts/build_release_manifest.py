#!/usr/bin/env python3
"""Generate `RELEASE_MANIFEST.json` — what this release consists of.

One file recording a hash for everything a reader depends on: the released
checkpoints, the configs, the golden fixtures, the split manifests, and the
sources the headline results came from. If any of them changes without the
manifest changing, `--check` says so.

The checkpoint hashes are **recorded, not computed** — the weights are not in
this repository and a 2.5 GB download is not a precondition for building a
manifest. They come from the research repository's own archive-verification
record, and `mixjudge.model.checkpoint.verify_file` is what checks a local copy
against them.

    python scripts/build_release_manifest.py
    python scripts/build_release_manifest.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent.parent
MANIFEST = PUBLIC / "RELEASE_MANIFEST.json"

VERSION = "0.1.0"

#: Files whose content a reader depends on, by category. Globs are expanded and
#: sorted, so a new golden cannot be added without the manifest noticing.
TRACKED = {
    "configs": ["configs/curriculum.yaml",
                "mixjudge/curriculum/curriculum.yaml"],
    "golden_fixtures": ["tests/fixtures/golden/*.json"],
    "contract": ["tests/fixtures/contract_manifest.json"],
    "fixture_generator": ["tests/fixtures/signals.py"],
    "split_manifests": ["data_manifests/*.json"],
    "legal": ["LICENSE", "NOTICE", "CITATION.cff"],
    "figures": ["assets/*.svg"],
}

#: Where the paper's headline numbers come from. These files live in the
#: private research repository, not here: the README's results table is copied
#: from them, and this records which files to go back to.
HEADLINE_RESULT_SOURCES = {
    "table_1_main_systems":
        "artifacts/core_eval/aggregates.json",
    "table_2_objective_rows":
        "artifacts/core_eval_extensions/final_b2_language_v1/"
        "core_eval_output/aggregates.json",
    "table_2_infonce_row":
        "artifacts/core_eval_extensions/b2_infonce_objective_control_v1/"
        "core_eval_output/aggregates.json",
    "note":
        "Keys are not the paper's symbols. Mean evidence is `mean_margin` and "
        "maximum evidence is `margin`; the `mean` and `maxfault` keys are "
        "different policies the paper does not report.",
}

#: No audio ships with this release, and that is a licensing constraint rather
#: than an oversight.
DEMO_AUDIO = {
    "files": [],
    "why_none":
        "The research repository's demo audio is derived from MedleyDB, which "
        "is CC BY-NC-SA; ShareAlike constrains redistributing derived audio. "
        "Every fixture here is synthesized from seeded NumPy instead, so the "
        "suite needs no corpus and this release redistributes nothing "
        "licensed. Listening demos are at https://mixjudge.netlify.app/demo .",
}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(PUBLIC), *args],
                          capture_output=True, text=True).stdout.strip()


def collect(patterns: list[str]) -> dict:
    out = {}
    for pattern in patterns:
        matches = (sorted(PUBLIC.glob(pattern)) if "*" in pattern
                   else [PUBLIC / pattern])
        for path in matches:
            if not path.is_file():
                raise SystemExit(f"missing tracked file: {pattern}")
            out[str(path.relative_to(PUBLIC))] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    return out


def build() -> dict:
    from mixjudge.model.checkpoint import HF_REPO, RELEASED_CHECKPOINTS

    tracked = {name: collect(patterns) for name, patterns in TRACKED.items()}
    n_files = sum(len(group) for group in tracked.values())

    golden = json.loads(
        (PUBLIC / "tests" / "fixtures" / "golden" / "recipes.json").read_text())

    return {
        "schema": "mixjudge/release_manifest/1",
        "version": VERSION,
        "repository": "https://github.com/jasonho610/mixjudge-esntl",
        "paper": "https://arxiv.org/abs/2610.30783",
        "presentation": "https://mixjudge.netlify.app/",
        "demo": "https://mixjudge.netlify.app/demo",
        "git": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_paths": git("status", "--porcelain").splitlines(),
            "n_tracked_files": len(git("ls-files").splitlines()),
        },
        "checkpoints": {
            "hosted_at": f"https://huggingface.co/{HF_REPO}",
            "verify_with": "python -m mixjudge.model.checkpoint --verify PATH",
            "hashes_are": "recorded from the research repository's archive "
                          "verification record, not computed here — the "
                          "weights are not in this repository",
            "files": RELEASED_CHECKPOINTS,
            "licence": "published under 'other' terms; the weights derive "
                       "from MoisesDB, MUSDB18-HQ and MedleyDB, which are "
                       "non-commercial with ShareAlike. See NOTICE.",
        },
        "demo_audio": DEMO_AUDIO,
        "headline_result_sources": HEADLINE_RESULT_SOURCES,
        "tracked_files": tracked,
        "n_tracked_files_hashed": n_files,
        "golden_provenance": golden["provenance"],
        "equivalence": {
            "recipes": "bit-exact (SHA-256) under numpy 2.4.6 / scipy 1.17.1 "
                       "/ pedalboard 0.9.23; accept/reject decisions, reason "
                       "strings and acoustic measurements under any versions",
            "captions": "exact",
            "grouping_and_targets": "exact",
            "losses": "within 1e-6",
            "fusion": "within 1e-6",
            "trained_model_similarities": "within 4.5e-07 against the "
                                          "released adapted checkpoint",
            "menu_selection": "same candidate chosen under both policies",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    built = build()
    text = json.dumps(built, indent=1, sort_keys=True) + "\n"

    if args.check:
        if not MANIFEST.is_file():
            print(f"FAIL: {MANIFEST.name} missing", file=sys.stderr)
            return 1
        current = json.loads(MANIFEST.read_text())
        # The git block moves with every commit, so compare the content that
        # describes the release rather than the commit that produced it.
        volatile = ("git",)
        drift = [key for key in built
                 if key not in volatile and built[key] != current.get(key)]
        if drift:
            print(f"FAIL: RELEASE_MANIFEST.json is stale in {drift}; run "
                  f"scripts/build_release_manifest.py", file=sys.stderr)
            return 1
        print(f"OK: RELEASE_MANIFEST.json matches "
              f"{built['n_tracked_files_hashed']} tracked files")
        return 0

    MANIFEST.write_text(text)
    print(f"wrote {MANIFEST.name} ({MANIFEST.stat().st_size / 1024:.1f} KiB)")
    print(f"  version {built['version']} at {built['git']['commit'][:12]}")
    for name, group in built["tracked_files"].items():
        print(f"  {name:<18} {len(group):>3} file(s)")
    print(f"  checkpoints        {len(built['checkpoints']['files'])} recorded "
          f"(hashes only)")
    if built["git"]["dirty_paths"]:
        print(f"  NOTE: {len(built['git']['dirty_paths'])} uncommitted path(s) "
              f"at build time")
    return 0


if __name__ == "__main__":
    sys.exit(main())
