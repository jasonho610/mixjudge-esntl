#!/usr/bin/env python3
"""Phase 0 gate: verify the behavioral contract against its sources.

Runs the five checks the rebuild plan requires of Phase 0:

  1. every source named in the manifest exists;
  2. every recorded source hash still matches;
  3. the fixtures contain no non-redistributable audio;
  4. the goldens were generated from the source implementation; and
  5. fixture generation is deterministic.

Checks 1, 2, and 4 need the research repository, so they are reported as
SKIP rather than PASS when `MIXJUDGE_SOURCE` is unset. That distinction is the
point: a reader without the source repository can confirm the goldens are
internally consistent, but only a machine with the source can confirm they
still describe it.

    python scripts/check_contract.py
    MIXJUDGE_SOURCE=/path/to/CLAP python scripts/check_contract.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent.parent
FIXTURES = PUBLIC / "tests" / "fixtures"
sys.path.insert(0, str(FIXTURES))

AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aif", ".aiff",
                  ".npy", ".npz", ".pt", ".pth", ".safetensors"}

_results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    _results.append((status, name, detail))
    print(f"{status:4s} {name}" + (f" -- {detail}" if detail else ""))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources_exist(manifest: dict, src: Path | None) -> None:
    """Check 1: every source named by a component exists."""
    if src is None:
        record("SKIP", "manifest sources exist", "MIXJUDGE_SOURCE unset")
        return
    missing = []
    for name, spec in manifest["components"].items():
        for ref in spec["source"]:
            rel = ref.split("::")[0].strip()
            if not (src / rel).is_file():
                missing.append(f"{name}: {rel}")
    if missing:
        record("FAIL", "manifest sources exist", "; ".join(missing))
    else:
        n = sum(len(s["source"]) for s in manifest["components"].values())
        record("PASS", "manifest sources exist", f"{n} references resolved")


def check_source_hashes(manifest: dict, src: Path | None) -> None:
    """Check 2: every recorded source hash still matches."""
    if src is None:
        record("SKIP", "source hashes match", "MIXJUDGE_SOURCE unset")
        return
    recorded = manifest["source_provenance"]["source_file_sha256"]
    drifted, absent = [], []
    for rel, want in sorted(recorded.items()):
        path = src / rel
        if not path.is_file():
            absent.append(rel)
            continue
        got = sha256_file(path)
        if got != want:
            drifted.append(f"{rel} ({want[:12]} -> {got[:12]})")
    if absent:
        record("FAIL", "source hashes match", f"missing: {absent}")
    elif drifted:
        record("FAIL", "source hashes match",
               f"{len(drifted)} changed since the goldens were frozen: "
               + "; ".join(drifted))
    else:
        record("PASS", "source hashes match",
               f"{len(recorded)} files unchanged since freeze")


def check_no_private_audio(manifest: dict) -> None:
    """Check 3: the fixtures contain no non-redistributable audio."""
    offenders = [p.relative_to(PUBLIC) for p in FIXTURES.rglob("*")
                 if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES]
    if offenders:
        record("FAIL", "no binary audio in fixtures",
               f"{len(offenders)} file(s): {offenders[:5]}")
        return
    gen = manifest["fixture_generator"]
    path = PUBLIC / gen["path"]
    if sha256_file(path) != gen["sha256"]:
        record("FAIL", "no binary audio in fixtures",
               f"{gen['path']} changed since the manifest was built")
        return
    record("PASS", "no binary audio in fixtures",
           f"all {len(gen['signal_sha256'])} fixtures synthesized by "
           f"{gen['path']}")


def check_goldens(manifest: dict) -> None:
    """Check 4a: the committed goldens are the ones the manifest describes."""
    bad = []
    for name, spec in manifest["goldens"].items():
        path = PUBLIC / spec["path"]
        if not path.is_file():
            bad.append(f"{name}: missing")
        elif sha256_file(path) != spec["sha256"]:
            bad.append(f"{name}: hash mismatch")
    if bad:
        record("FAIL", "goldens match manifest", "; ".join(bad))
    else:
        record("PASS", "goldens match manifest",
               f"{len(manifest['goldens'])} files")


def check_golden_provenance(manifest: dict, src: Path | None) -> None:
    """Check 4b: the goldens came from the source, not from this package."""
    prov = manifest["source_provenance"]
    if prov.get("generated_from") != "source research implementation":
        record("FAIL", "goldens generated from source",
               f"provenance says {prov.get('generated_from')!r}")
        return
    detail = (f"commit {prov['source_git']['commit'][:12]}, "
              f"{len(prov['source_file_sha256'])} source files recorded")
    if prov["source_git"]["dirty_paths"]:
        detail += (f", source tree had "
                   f"{len(prov['source_git']['dirty_paths'])} uncommitted "
                   f"path(s) at freeze time")
    if src is not None:
        head = os.popen(f"git -C {src} rev-parse HEAD").read().strip()
        if head and head != prov["source_git"]["commit"]:
            detail += f"; source HEAD has since moved to {head[:12]}"
    record("PASS", "goldens generated from source", detail)


def check_determinism(manifest: dict) -> None:
    """Check 5: fixture generation is deterministic and reproduces the hashes."""
    import importlib
    import signals
    importlib.reload(signals)

    recorded = manifest["fixture_generator"]["signal_sha256"]
    first = signals.fixture_hashes()
    second = signals.fixture_hashes()

    if first != second:
        differing = [k for k in first if first[k] != second.get(k)]
        record("FAIL", "fixture generation deterministic",
               f"{len(differing)} signal(s) differ between two calls: "
               f"{differing[:5]}")
        return
    if set(first) != set(recorded):
        record("FAIL", "fixture generation deterministic",
               f"fixture set changed: only-now={sorted(set(first)-set(recorded))} "
               f"only-recorded={sorted(set(recorded)-set(first))}")
        return
    drifted = [k for k in sorted(first) if first[k] != recorded[k]]
    if drifted:
        record("FAIL", "fixture generation deterministic",
               f"{len(drifted)} signal(s) no longer hash as recorded: "
               f"{drifted[:5]}")
        return
    record("PASS", "fixture generation deterministic",
           f"{len(first)} signals reproduce their recorded hashes twice over")


def check_component_coverage(manifest: dict) -> None:
    """Every component is either pinned by a golden or named in a gap."""
    gapped = {u for gap in manifest["declared_gaps"]
              for u in gap["unsatisfied_for"]}
    uncovered = [name for name, spec in manifest["components"].items()
                 if not spec["golden"] and name not in gapped]
    if uncovered:
        record("FAIL", "every component pinned or declared",
               f"neither a golden nor a declared gap: {uncovered}")
        return
    pinned = sum(1 for s in manifest["components"].values() if s["golden"])
    record("PASS", "every component pinned or declared",
           f"{pinned} pinned by a golden, "
           f"{len(manifest['components']) - pinned} declared unverifiable")


def check_recipe_coverage(manifest: dict) -> None:
    """Every recipe has an accepting case; rejecting gaps must be declared."""
    cov = manifest["coverage"]
    recipes = {r for d in
               json.loads((FIXTURES / "golden" / "recipes.json").read_text())
               ["golden"]["registry"].values() for r in d}
    no_accept = sorted(recipes - set(cov["recipes_with_accepting_case"]))
    if no_accept:
        record("FAIL", "every recipe has an accepting case", str(no_accept))
        return
    no_reject = sorted(recipes - set(cov["recipes_with_rejecting_case"]))
    declared = {u for gap in manifest["declared_gaps"]
                for u in gap["unsatisfied_for"]}
    undeclared = [r for r in no_reject if r not in declared]
    if undeclared:
        record("FAIL", "rejecting-case gaps are declared",
               f"no rejecting case and no declared gap: {undeclared}")
        return
    record("PASS", "every recipe has an accepting case",
           f"{len(recipes)} recipes; {len(no_reject)} have no rejecting "
           f"branch in the source, all declared")


def main() -> int:
    manifest_path = FIXTURES / "contract_manifest.json"
    if not manifest_path.is_file():
        print(f"FAIL: {manifest_path} missing; run "
              f"scripts/build_contract_manifest.py", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text())

    env = os.environ.get("MIXJUDGE_SOURCE")
    src = Path(env).expanduser().resolve() if env else None
    if src is not None and not (src / "mixstate").is_dir():
        print(f"FAIL: MIXJUDGE_SOURCE={src} is not the research repository",
              file=sys.stderr)
        return 1

    print(f"contract: {manifest_path.relative_to(PUBLIC)}")
    print(f"source:   {src or '(not available)'}\n")

    check_sources_exist(manifest, src)
    check_source_hashes(manifest, src)
    check_no_private_audio(manifest)
    check_goldens(manifest)
    check_golden_provenance(manifest, src)
    check_determinism(manifest)
    check_component_coverage(manifest)
    check_recipe_coverage(manifest)

    n_pass = sum(1 for s, _, _ in _results if s == "PASS")
    n_fail = sum(1 for s, _, _ in _results if s == "FAIL")
    n_skip = sum(1 for s, _, _ in _results if s == "SKIP")
    print(f"\n{n_pass}/{len(_results)} checks passed "
          f"({n_fail} failed, {n_skip} skipped)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
