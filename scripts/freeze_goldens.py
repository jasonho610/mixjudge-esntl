#!/usr/bin/env python3
"""Freeze golden outputs from the SOURCE research implementation.

This is the Phase 0 tool. It imports the private research repository
(`mixstate/`, `scripts/`) and records what that code actually produces on the
synthetic fixtures in `tests/fixtures/signals.py`. The public package is then
tested against these recordings, so an equivalence failure means the public
code diverged from the submitted implementation rather than from itself.

Run it from the public repository with the source repository on hand:

    MIXJUDGE_SOURCE=/path/to/CLAP conda run -n clap \
        python scripts/freeze_goldens.py

It must not be needed to run the public test suite: the goldens it writes are
committed, and readers without the source repository verify against those.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PUBLIC = Path(__file__).resolve().parent.parent
FIXTURES = PUBLIC / "tests" / "fixtures"
sys.path.insert(0, str(FIXTURES))

import signals  # noqa: E402  (fixture generators, resolved via sys.path above)


def source_root() -> Path:
    env = os.environ.get("MIXJUDGE_SOURCE")
    if not env:
        raise SystemExit(
            "set MIXJUDGE_SOURCE to the research repository root; goldens must "
            "be generated from the source implementation, never from the "
            "public package itself")
    root = Path(env).expanduser().resolve()
    if not (root / "mixstate" / "dsp" / "__init__.py").is_file():
        raise SystemExit(f"{root} does not look like the research repository")
    return root


def git_describe(root: Path) -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(root), *args],
                              capture_output=True, text=True).stdout.strip()
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty_paths": run("status", "--porcelain").splitlines(),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded(x, nd: int = 10):
    """Round floats for JSON so a golden is readable and diffable.

    Ten decimal places is far below every tolerance the contract declares and
    well above float32 precision, so rounding here never masks a real change.
    """
    if isinstance(x, dict):
        return {k: rounded(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return x


# ── group 1: curriculum vocabulary and captions ─────────────────────────────

def freeze_curriculum(src: Path) -> dict:
    from mixstate.data.frames import (
        CLEAN_CAPTIONS, COP, DEGREE, DIRECTION_PAIR, LABELS, LEXICON, SCOPE,
        make_captions, slot_swap_negatives,
    )
    from mixstate.data.captions import caption_for
    from mixstate.data.eval_templates import TEMPLATES, DIMS, SEVS
    sys.path.insert(0, str(src / "scripts"))
    from build_frame_captions import ANCHORS, AXIS

    issues = list(LEXICON)
    severities = list(DEGREE)

    # make_captions over a grid of (issue, severity, seed): the exact variant
    # text, in order, including the `qualified` flag that marks whether a
    # degree word was used.
    variants = {}
    for issue in issues:
        for sev in [None, *severities]:
            for seed in (0, 1, 7):
                key = f"{issue}|{sev}|{seed}"
                variants[key] = make_captions(issue, "figure", None, sev,
                                              n=4, seed=seed)

    # caption_for over synthetic records: the record-level entry point that
    # generation itself calls, hashed deterministically off record identity.
    records = []
    for issue in issues:
        for sev in severities:
            records.append({"song_id": "fixture_song_a", "recipe": f"{issue}_r1",
                            "dimension": issue, "severity": sev,
                            "segment_start": 0})
    records.append({"song_id": "fixture_song_a", "recipe": "clean",
                    "dimension": "clean", "severity": "clean",
                    "segment_start": 0})
    records.append({"song_id": "fixture_song_b", "recipe": "muddy_tone",
                    "dimension": "muddy", "severity": "severe",
                    "segment_start": 441000})
    record_captions = [{"record": r, "caption": caption_for(r)} for r in records]

    negatives = {f"{issue}|figure": slot_swap_negatives(issue, "figure", seed=0)
                 for issue in issues}

    return {
        "issues": issues,
        "severities": severities,
        "direction_pair": dict(DIRECTION_PAIR),
        "lexicon": {k: list(v) for k, v in LEXICON.items()},
        "scope": {k: list(v) for k, v in SCOPE.items()},
        "labels": {k: [list(p) for p in v] for k, v in LABELS.items()},
        "copulas": [list(c) for c in COP],
        "degree": {k: list(v) for k, v in DEGREE.items()},
        "clean_captions": list(CLEAN_CAPTIONS),
        "anchors": dict(ANCHORS),
        "axis": dict(AXIS),
        "eval_templates": dict(TEMPLATES),
        "eval_template_dims": list(DIMS),
        "eval_template_severities": list(SEVS),
        "make_captions": variants,
        "caption_for": record_captions,
        "slot_swap_negatives": negatives,
    }


# ── group 2: DSP recipes ────────────────────────────────────────────────────

RECIPE_CASES = [
    # (case name, recipe, vocal fixture, backing fixture, extra kwargs)
    ("eligible",   "too_loud_level",           "vocal_full", "backing_full", {}),
    ("eligible",   "too_loud_level_clipped",   "vocal_full", "backing_full", {}),
    ("eligible",   "too_quiet_level",          "vocal_full", "backing_full", {}),
    ("ineligible", "too_quiet_level",          "vocal_full", "backing_near_silent", {}),
    ("eligible",   "muddy_tone",               "vocal_full", "backing_full", {}),
    ("ineligible", "muddy_tone",               "vocal_bright_thin", "backing_full", {}),
    ("eligible",   "muddy_clash",              "vocal_full", "backing_lowmid", {}),
    ("weak_clash", "muddy_clash",              "vocal_full", "backing_full", {}),
    ("ineligible", "muddy_clash",              "vocal_full", "backing_sparse", {}),
    ("incoherent", "muddy_clash",              "vocal_full", "backing_incoherent", {}),
    ("eligible",   "thin_presence_tilt",       "vocal_full", "backing_full", {}),
    ("ineligible", "thin_presence_tilt",       "vocal_peaky_3k", "backing_full", {}),
    ("no_body",    "thin_presence_tilt",       "vocal_bright_thin", "backing_full", {}),
    ("eligible",   "thin_body_deficit",        "vocal_mid_body", "backing_full", {}),
    ("ineligible", "thin_body_deficit",        "vocal_boxy", "backing_full", {}),
    ("no_body",    "thin_body_deficit",        "vocal_bright_thin", "backing_full", {}),
    ("eligible",   "harsh_presence",           "vocal_full", "backing_full", {}),
    ("ineligible", "harsh_presence",           "vocal_dark", "backing_full", {}),
    ("eligible",   "harsh_sibilance",          "vocal_full", "backing_full", {}),
    ("ineligible", "harsh_sibilance",          "vocal_dark", "backing_full", {}),
    ("eligible",   "dull_air",                 "vocal_full", "backing_full", {}),
    ("ineligible", "dull_air",                 "vocal_dark", "backing_full", {}),
    ("eligible",   "too_wet_quantity",         "vocal_full", "backing_full", {}),
    ("eligible",   "too_wet_timing",           "vocal_full", "backing_full", {}),
    ("eligible",   "too_dry_band_contrast",    "vocal_full", "backing_full", {}),
    ("eligible",   "over_compressed",          "vocal_dynamic", "backing_full", {}),
    ("low_crest",  "over_compressed",          "vocal_full", "backing_full", {}),
    ("ineligible", "over_compressed",          "vocal_flat", "backing_full", {}),
    ("eligible",   "over_compressed_parallel", "vocal_dynamic", "backing_full", {}),
    ("low_crest",  "over_compressed_parallel", "vocal_full", "backing_full", {}),
    ("ineligible", "over_compressed_parallel", "vocal_flat", "backing_full", {}),
    ("eligible",   "under_compressed_fader",   "vocal_full", "backing_full", {}),
    ("ineligible", "under_compressed_fader",   "vocal_full", "backing_quiet", {}),
]

# `too_dry_dereverb` takes the dereverbed signal as an argument, so its ML
# dependency is never exercised here. Eligible: a reverberant source with its
# own dry version. Ineligible: a source already identical to its dry version.
DEREVERB_CASES = [
    ("eligible",   "vocal_reverberant", "vocal_full"),
    ("ineligible", "vocal_full",        "vocal_full"),
]

# `masking_static` needs per-stem backing audio rather than a summed backing,
# and a denser backing than the other recipes tolerate (see
# `signals.masking_stems`). Each case exercises a different gate: the mute
# test, the temporal-coincidence pre-gate, and the per-stem selection gate.
MASKING_CASES = [
    ("eligible",          "vocal_full", "masking_stems"),
    ("quiet_competitor",  "vocal_full", "masking_stems_quiet_competitor"),
    ("no_stems",          "vocal_full", "none"),
    ("incoherent",        "vocal_full", "incoherent_single"),
]

SEVERITIES = ("mild", "medium", "severe")


def _recipe_dimension(recipe: str) -> str:
    from mixstate.dsp import REGISTRY
    for dim, recipes in REGISTRY.items():
        if recipe in recipes:
            return dim
    raise KeyError(recipe)


def _measure(fig, bed, sr) -> dict:
    """Acoustic measurements recorded alongside each recipe output.

    Hashes alone would say a recipe changed without saying how, and they are
    the part most likely to shift across a SciPy or pedalboard version. These
    measurements are what the contract's loose tolerance is checked against
    when a hash misses.
    """
    from mixstate.dsp.utils import (
        band_energy_db, clip_fraction, crest_factor_db, lufs_loudness, rms_db,
        reverb_tail_ratio_db, vocal_band_contribution_db,
    )
    return {
        "fig_rms_db": rms_db(fig),
        "fig_lufs": lufs_loudness(fig, sr),
        "fig_crest_db": crest_factor_db(fig),
        "fig_clip_fraction": clip_fraction(fig),
        "fig_peak": float(np.max(np.abs(fig))),
        "fig_low_mid_db": band_energy_db(fig, sr, 150, 600),
        "fig_body_db": band_energy_db(fig, sr, 100, 300),
        "fig_presence_db": band_energy_db(fig, sr, 2000, 5000),
        "fig_air_db": band_energy_db(fig, sr, 10000, 16000),
        "fig_tail_db": reverb_tail_ratio_db(fig, sr),
        "bed_rms_db": rms_db(bed),
        "bed_lufs": lufs_loudness(bed, sr),
        "contribution_db": vocal_band_contribution_db(fig, bed),
    }


def freeze_recipes(src: Path) -> dict:
    from mixstate.dsp import REGISTRY, DIMENSIONS, apply_recipe
    from mixstate.dsp.too_dry import too_dry_dereverb
    from mixstate.dsp.masking import masking_static

    out = {
        "dimensions": list(DIMENSIONS),
        "registry": {d: sorted(r) for d, r in REGISTRY.items()},
        "n_recipes": sum(len(r) for r in REGISTRY.values()),
        "sample_rate": signals.SR,
        "fixture_sha256": signals.fixture_hashes(),
        "cases": [],
    }
    sr = signals.SR

    for case, recipe, vname, bname, kwargs in RECIPE_CASES:
        dim = _recipe_dimension(recipe)
        for sev in SEVERITIES:
            fig = signals.signal(vname)
            bed = signals.signal(bname)
            fo, bo, ok, reason = apply_recipe(dim, recipe, fig, bed, sr, sev,
                                              seed=0, **kwargs)
            out["cases"].append({
                "case": case, "dimension": dim, "recipe": recipe,
                "severity": sev, "vocal": vname, "backing": bname,
                "kwargs": {"seed": 0, **kwargs},
                "ok": bool(ok), "reason": reason,
                "fig_sha256": signals.sha256(fo),
                "bed_sha256": signals.sha256(bo),
                "n_samples_fig": int(len(fo)), "n_samples_bed": int(len(bo)),
                "measurements": _measure(np.asarray(fo), np.asarray(bo), sr),
            })

    for case, vname, dry_name in DEREVERB_CASES:
        for sev in SEVERITIES:
            fig = signals.signal(vname)
            bed = signals.signal("backing_full")
            dry = signals.signal(dry_name)
            fo, bo, ok, reason = too_dry_dereverb(fig, bed, sr, sev, dry_ish=dry)
            out["cases"].append({
                "case": case, "dimension": "too_dry",
                "recipe": "too_dry_dereverb", "severity": sev,
                "vocal": vname, "backing": "backing_full",
                "kwargs": {"dry_signal": dry_name},
                "ok": bool(ok), "reason": reason,
                "fig_sha256": signals.sha256(fo),
                "bed_sha256": signals.sha256(bo),
                "n_samples_fig": int(len(fo)), "n_samples_bed": int(len(bo)),
                "measurements": _measure(np.asarray(fo), np.asarray(bo), sr),
            })

    for case, vname, sname in MASKING_CASES:
        if sname == "incoherent_single":
            stems = {"wide": signals.signal("backing_incoherent")}
        else:
            stems = signals.stem_set(sname)
        bed = (signals.sum_stems(stems) if stems
               else signals.signal("backing_full"))
        for sev in SEVERITIES:
            fig = signals.signal(vname)
            fo, bo, ok, reason = masking_static(fig, bed, sr, sev, stems=stems)
            out["cases"].append({
                "case": case, "dimension": "masking", "recipe": "masking_static",
                "severity": sev, "vocal": vname, "backing": f"sum({sname})",
                "kwargs": {"stems": sname},
                "ok": bool(ok), "reason": reason,
                "fig_sha256": signals.sha256(fo),
                "bed_sha256": signals.sha256(bo),
                "n_samples_fig": int(len(fo)), "n_samples_bed": int(len(bo)),
                "measurements": _measure(np.asarray(fo), np.asarray(bo), sr),
            })

    out["stem_sets"] = {
        name: {stem: signals.sha256(audio)
               for stem, audio in sorted(signals.stem_set(name).items())}
        for name in sorted(signals.STEM_SETS)
    }
    return out


# ── group 3: batch construction and targets ─────────────────────────────────

def _synthetic_corpus() -> list:
    """A small record list shaped like a generated corpus.

    Two clips per song, three songs, every issue's first recipe at all three
    severities plus a clean state, so `build_groups` has both severity ladders
    and comparison sets available on the same clip.
    """
    from mixstate.dsp import REGISTRY
    recs = []
    for song in ("song_a", "song_b", "song_c"):
        for seg in (0, 441000):
            recs.append({"song_id": song, "segment_start": seg,
                         "recipe": "clean", "severity": "clean",
                         "dimension": "clean", "stem": "vocals"})
            for dim, recipes in REGISTRY.items():
                recipe = sorted(recipes)[0]
                for sev in SEVERITIES:
                    recs.append({"song_id": song, "segment_start": seg,
                                 "recipe": recipe, "severity": sev,
                                 "dimension": dim, "stem": "vocals"})
    return recs


def freeze_grouping(src: Path) -> dict:
    sys.path.insert(0, str(src / "scripts"))
    import random
    from train_structured import (
        SEV_RANK, build_groups, rediscover_relations_mod,
        state_key_recipe_severity, state_key_issue, state_key_issue_severity,
    )

    recs = _synthetic_corpus()
    out = {"sev_rank": dict(SEV_RANK), "n_records": len(recs),
           "records": recs, "build_groups": {}, "state_keys": {},
           "siglip_targets": {}, "ranking_pairs": {}, "rediscovered": {}}

    for seed in (0, 42):
        for dim_balance in (False, True):
            groups = build_groups(recs, random.Random(seed),
                                  dim_balance=dim_balance)
            key = f"seed{seed}|dim_balance={dim_balance}"
            out["build_groups"][key] = [
                {"type": gtype,
                 "members": [{"i": i, "recipe": recs[i]["recipe"],
                              "severity": recs[i]["severity"],
                              "song_id": recs[i]["song_id"],
                              "segment_start": recs[i]["segment_start"]}
                             for i in idxs]}
                for gtype, idxs in groups]

    # State identity under all three SigLIP keying rules.
    sample = [recs[i] for i in (0, 1, 2, 3, 4, 34, 35, 36)]
    out["state_keys"] = {
        "recipe_severity": [list(state_key_recipe_severity(r)) for r in sample],
        "issue": [state_key_issue(r) for r in sample],
        "issue_severity": [list(state_key_issue_severity(r)) for r in sample],
        "sample_records": sample,
    }

    # The SigLIP target matrix: +1 where two states share an identity, -1
    # otherwise, exactly as the trainer builds it.
    for name, keyfn in (("recipe_severity", state_key_recipe_severity),
                        ("issue", state_key_issue),
                        ("issue_severity", state_key_issue_severity)):
        ks = [keyfn(r) for r in sample]
        out["siglip_targets"][name] = [
            [1.0 if ks[i] == ks[j] else -1.0 for j in range(len(ks))]
            for i in range(len(ks))]

    # Ranking pairs within one severity group: every ordered pair whose
    # severity rank is strictly greater, including clean-to-degraded.
    ladder = [r for r in recs
              if r["song_id"] == "song_a" and r["segment_start"] == 0
              and r["recipe"] in ("clean", "muddy_tone")]
    ladder.sort(key=lambda r: SEV_RANK[r["severity"]])
    ranks = [SEV_RANK[r["severity"]] for r in ladder]
    out["ranking_pairs"]["muddy_tone_song_a"] = {
        "members": ladder, "ranks": ranks,
        "pairs": [[i, j] for i in range(len(ranks)) for j in range(len(ranks))
                  if ranks[i] > ranks[j]]}

    # Relation rediscovery over an unstructured batch.
    for seed in (0, 42):
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(len(recs)), 24))
        spans = rediscover_relations_mod(idxs, recs)
        out["rediscovered"][f"seed{seed}"] = {
            "idxs": idxs,
            "spans": [{"type": t, "members": list(m)} for t, m in spans]}
    return out


# ── group 4: losses ─────────────────────────────────────────────────────────

def _loss_inputs(n_anchors: int, batch: int, dim: int = 512):
    """Fixed pseudo-random embeddings for the loss goldens.

    L2-normalised, as both towers' outputs are, and generated from a seeded
    NumPy stream rather than torch so the values do not depend on a torch RNG
    version.
    """
    rng = np.random.default_rng(1234)

    def unit(shape):
        a = rng.standard_normal(shape)
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    return {"z_a": unit((batch, dim)), "z_t": unit((batch, dim)),
            "anchors": unit((n_anchors, dim))}


def freeze_losses(src: Path) -> dict:
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(src / "scripts"))
    from build_frame_captions import ANCHORS
    from mixstate.data.frames import DIRECTION_PAIR
    from train_structured import SEV_RANK

    anames = list(ANCHORS)
    a_idx = {n: i for i, n in enumerate(anames)}

    # One severity group (clean + 3 rungs of `muddy_tone`) followed by one
    # comparison group (clean + 4 issues at `medium`), which is the structure
    # `build_groups` emits and the structure the auxiliary terms fire on.
    ladder_recs = [{"recipe": "clean", "severity": "clean", "dimension": "clean"},
                   {"recipe": "muddy_tone", "severity": "mild", "dimension": "muddy"},
                   {"recipe": "muddy_tone", "severity": "medium", "dimension": "muddy"},
                   {"recipe": "muddy_tone", "severity": "severe", "dimension": "muddy"}]
    comp_recs = [{"recipe": "clean", "severity": "clean", "dimension": "clean"},
                 {"recipe": "muddy_tone", "severity": "medium", "dimension": "muddy"},
                 {"recipe": "thin_body_deficit", "severity": "medium", "dimension": "thin"},
                 {"recipe": "harsh_presence", "severity": "medium", "dimension": "harsh"},
                 {"recipe": "masking_static", "severity": "medium", "dimension": "masking"}]
    recs = ladder_recs + comp_recs
    gspans = [("ladder", list(range(0, 4))), ("comp", list(range(4, 9)))]

    inp = _loss_inputs(len(anames), len(recs))
    z_a = torch.tensor(inp["z_a"], dtype=torch.float32)
    z_t = torch.tensor(inp["z_t"], dtype=torch.float32)
    panel = torch.tensor(inp["anchors"], dtype=torch.float32)

    t_prime = torch.tensor(float(np.log(10.0)))
    bias = torch.tensor(-10.0)
    lam_ord, lam_sel, lam_comp = 0.3, 0.1, 0.1

    logits_raw = z_a @ z_t.T
    keys = [(r["recipe"], r["severity"]) for r in recs]
    P = torch.tensor([[1.0 if keys[i] == keys[j] else -1.0
                       for j in range(len(recs))] for i in range(len(recs))])
    L_sig = -F.logsigmoid(P * (logits_raw * t_prime.exp() + bias)).mean()

    temp = torch.tensor(0.07).clamp(min=1e-4, max=1.0)
    lab = torch.arange(len(recs))
    L_infonce = (F.cross_entropy(logits_raw / temp, lab)
                 + F.cross_entropy((logits_raw / temp).T, lab)) / 2

    s_anchor = z_a @ panel.T

    # The source accumulates the auxiliary terms group by group, each divided
    # by its own group size, so these goldens record the per-group sums rather
    # than an unnormalised mean over constraints.
    L_rank = torch.zeros(())
    gi = gspans[0][1]
    s = s_anchor[gi, a_idx["muddy"]]
    ranks = [SEV_RANK[ladder_recs[k]["severity"]] for k in range(len(gi))]
    rank_pairs = []
    for i2 in range(len(gi)):
        for j2 in range(len(gi)):
            if ranks[i2] > ranks[j2]:
                term = F.softplus(-(s[i2] - s[j2])) / len(gi) ** 2
                L_rank = L_rank + term
                rank_pairs.append([i2, j2, float(term)])

    L_sel = torch.zeros(())
    L_opp = torch.zeros(())
    gi = gspans[1][1]
    cl = gi[0]
    sel_terms, opp_terms = [], []
    for k2, r2 in zip(gi[1:], comp_recs[1:]):
        dim = r2["dimension"]
        d_t = s_anchor[k2, a_idx[dim]] - s_anchor[cl, a_idx[dim]]
        others = [a_idx[n] for n in anames if n != dim]
        d_o = (s_anchor[k2, others] - s_anchor[cl, others]).max()
        term = F.relu(0.05 - d_t + d_o) / len(gi)
        L_sel = L_sel + term
        sel_terms.append({"index": k2, "issue": dim, "delta_target": float(d_t),
                          "delta_other_max": float(d_o), "term": float(term)})
        if dim in DIRECTION_PAIR:
            rival = DIRECTION_PAIR[dim]
            term = F.relu(0.1 - s_anchor[k2, a_idx[dim]]
                          + s_anchor[k2, a_idx[rival]]) / len(gi)
            L_opp = L_opp + term
            opp_terms.append({"index": k2, "issue": dim, "opposite": rival,
                              "term": float(term)})
        else:
            opp_terms.append({"index": k2, "issue": dim, "opposite": None,
                              "term": 0.0, "skipped": True})

    total = L_sig + lam_ord * L_rank + lam_sel * L_sel + lam_comp * L_opp

    return {
        "inputs": {
            "z_a": rounded(inp["z_a"].tolist()),
            "z_t": rounded(inp["z_t"].tolist()),
            "anchors": rounded(inp["anchors"].tolist()),
            "anchor_names": anames,
            "records": recs,
            "group_spans": [[t, list(m)] for t, m in gspans],
            "t_prime": float(t_prime), "bias": float(bias),
            "weights": {"state_matching": 1.0, "ranking": lam_ord,
                        "selectivity": lam_sel, "opposite_issue": lam_comp},
            "margins": {"selectivity": 0.05, "opposite_issue": 0.10},
            "infonce_temperature": 0.07,
        },
        "siglip_target_matrix": P.tolist(),
        "terms": {
            "state_matching": float(L_sig),
            "infonce": float(L_infonce),
            "ranking": float(L_rank),
            "selectivity": float(L_sel),
            "opposite_issue": float(L_opp),
            "total": float(total),
        },
        "detail": {
            "ranking_pairs": rank_pairs,
            "selectivity": sel_terms,
            "opposite_issue": opp_terms,
            "n_ranking_pairs": len(rank_pairs),
            "n_selectivity_comparisons": len(sel_terms),
            "n_opposite_constraints": sum(
                1 for t in opp_terms if not t.get("skipped")),
        },
    }


# ── group 5: fusion forward ─────────────────────────────────────────────────

def freeze_fusion(src: Path) -> dict:
    """Fusion forward on fixed weights, with no CLAP checkpoint involved.

    `fuse_embeddings` consumes the three slot embeddings directly, so the
    novel part of the architecture can be compared against the source exactly
    without the backbone, which is what makes this gate runnable on a machine
    that has no checkpoint.
    """
    import torch
    sys.path.insert(0, str(src))
    from mixstate.models.fusion import FusionMLP

    embed_dim, hidden = 512, 2048
    rng = np.random.default_rng(99)

    torch.manual_seed(0)
    fusion = FusionMLP(in_dim=5 * embed_dim, hidden_dim=hidden,
                       out_dim=embed_dim, dropout=0.1)
    fusion.eval()

    # Deterministic weights from the NumPy stream, so the golden does not
    # depend on torch's initialiser staying byte-stable across versions.
    state = {}
    for name, p in fusion.named_parameters():
        a = rng.standard_normal(tuple(p.shape)) * 0.02
        state[name] = torch.tensor(a, dtype=torch.float32)
    fusion.load_state_dict(state)

    roles = {r: torch.tensor(rng.standard_normal(embed_dim) * 0.05,
                             dtype=torch.float32)
             for r in ("backing", "vocal", "blend")}

    batch = 3
    slots = {}
    for r in ("backing", "vocal", "blend"):
        a = rng.standard_normal((batch, embed_dim))
        slots[r] = torch.tensor(a / np.linalg.norm(a, axis=-1, keepdims=True),
                                dtype=torch.float32)

    h_b = slots["backing"] + roles["backing"]
    h_v = slots["vocal"] + roles["vocal"]
    h_m = slots["blend"] + roles["blend"]
    cat = torch.cat([h_b, h_v, h_m, h_v - h_b, h_m - h_b], dim=-1)
    with torch.no_grad():
        z = torch.nn.functional.normalize(fusion(cat), dim=-1)

    return {
        "embed_dim": embed_dim, "fusion_hidden": hidden, "dropout": 0.1,
        "slot_order": ["backing", "vocal", "blend"],
        "concat_order": ["backing", "vocal", "blend",
                         "vocal - backing", "blend - backing"],
        "weight_sha256": {
            k: hashlib.sha256(
                np.ascontiguousarray(v.numpy(), dtype=np.float32).tobytes()
            ).hexdigest() for k, v in sorted(state.items())},
        "weight_shapes": {k: list(v.shape) for k, v in sorted(state.items())},
        "role_sha256": {k: hashlib.sha256(
            np.ascontiguousarray(v.numpy(), dtype=np.float32).tobytes()
        ).hexdigest() for k, v in sorted(roles.items())},
        "slot_sha256": {k: hashlib.sha256(
            np.ascontiguousarray(v.numpy(), dtype=np.float32).tobytes()
        ).hexdigest() for k, v in sorted(slots.items())},
        "z_state": rounded(z.numpy().tolist()),
        "z_state_norms": rounded(
            np.linalg.norm(z.numpy(), axis=-1).tolist()),
        "n_fusion_parameters": int(sum(p.numel() for p in fusion.parameters())),
    }


# ── group 6: issue evidence and menu selection ──────────────────────────────

def freeze_inference(src: Path) -> dict:
    sys.path.insert(0, str(src / "scripts"))
    from build_frame_captions import ANCHORS
    import eval4_common as e4
    from eval_dry2wet import CHAIN, apply_chain, mel_dist
    from eval4d_selection import COMBOS, CRITERIA, RECOVERY_CLIP, build_grid

    anames = list(ANCHORS)
    rng = np.random.default_rng(2024)

    # Four candidates' worth of per-issue anchor similarities plus a clean
    # similarity, standing in for what the model would produce.
    candidates = {}
    for i, name in enumerate(["no_edit", "gain_db=3.0", "lowshelf=-6.0",
                              "comp=4.0,reverb=0.15"]):
        per_dim = {d: float(v) for d, v in
                   zip(anames, 0.2 + 0.08 * rng.standard_normal(len(anames)))}
        clean = float(0.25 + 0.05 * rng.standard_normal())
        candidates[name] = {
            "per_issue_similarity": rounded(per_dim),
            "clean_similarity": round(clean, 10),
            "all_criteria": rounded(e4.all_criteria(per_dim, clean)),
            "all_criteria_no_clean": rounded(e4.all_criteria(per_dim, None)),
            "restricted_maxfault": round(
                float(e4.restricted_maxfault(per_dim)), 10),
        }

    # The fixed menu, rendered from a fixture vocal. 31 candidates: no edit,
    # 18 single-control settings, 12 two-control combinations.
    dry = signals.signal("vocal_full")
    bell_hz = e4.bell_hz_for(dry)
    grid = build_grid(dry, bell_hz)
    professional = signals.signal("vocal_reverberant")
    distances = {k: float(mel_dist(v, professional)) for k, v in grid.items()}

    return {
        "anchor_names": anames,
        "selection_exclude_dims": sorted(e4.SELECTION_EXCLUDE_DIMS),
        "criteria": list(CRITERIA),
        "recovery_clip": list(RECOVERY_CLIP),
        "evidence_candidates": candidates,
        "menu": {
            "chain": [[k, list(v)] for k, v in CHAIN],
            "combos": [list(c) for c in COMBOS],
            "n_candidates": len(grid),
            "candidate_names": sorted(grid),
            "bell_hz": round(float(bell_hz), 10),
            "vocal": "vocal_full",
            "professional": "vocal_reverberant",
            "candidate_sha256": {k: signals.sha256(v)
                                 for k, v in sorted(grid.items())},
            "distances": rounded(distances),
        },
        "distance": {
            "bands": [[62, 125], [125, 250], [250, 500], [500, 1000],
                      [1000, 2000], [2000, 4000], [4000, 8000], [8000, 16000]],
            "self_distance": round(float(mel_dist(dry, dry)), 10),
            "pairs": {
                "vocal_full__vocal_reverberant": round(
                    float(mel_dist(dry, professional)), 10),
                "vocal_full__vocal_dark": round(
                    float(mel_dist(dry, signals.signal("vocal_dark"))), 10),
                "vocal_full__backing_full": round(
                    float(mel_dist(dry, signals.signal("backing_full"))), 10),
            },
        },
    }


# ── group 7: trained-model scores (needs the released checkpoints) ──────────

#: The fixture states the model golden scores: the clean pair, plus one
#: accepted degraded state per recipe family that the synthetic fixtures reach.
MODEL_STATES = [
    ("clean", None, None, None),
    ("muddy", "muddy_tone", "severe", None),
    ("thin", "thin_presence_tilt", "severe", None),
    ("harsh", "harsh_sibilance", "severe", None),
    ("dull", "dull_air", "severe", None),
    ("too_wet", "too_wet_quantity", "severe", None),
    ("too_loud", "too_loud_level", "medium", None),
    ("too_quiet", "too_quiet_level", "severe", None),
    ("over_compressed", "over_compressed", "severe", "vocal_dynamic"),
    ("under_compressed", "under_compressed_fader", "severe", None),
]


def _tidy_arg(value):
    """Strip an absolute path down to its last two components."""
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str) and value.startswith("/"):
        parts = [p for p in value.split("/") if p]
        return ".../" + "/".join(parts[-2:]) if parts else value
    return value


def freeze_model(src: Path) -> dict:
    """Score fixture states with the released checkpoint, through the source.

    Needs MIXJUDGE_CLAP_CKPT and MIXJUDGE_MODEL_CKPT. Unlike every other
    group, this one cannot be regenerated without the weights — which is why
    the other groups were deliberately built to avoid needing them.
    """
    import torch
    clap_ckpt = os.environ.get("MIXJUDGE_CLAP_CKPT")
    model_ckpt = os.environ.get("MIXJUDGE_MODEL_CKPT")
    if not clap_ckpt or not model_ckpt:
        raise SystemExit(
            "the model group needs MIXJUDGE_CLAP_CKPT (the CLAP backbone) and "
            "MIXJUDGE_MODEL_CKPT (a MixJudge checkpoint)")

    sys.path.insert(0, str(src / "scripts"))
    import eval4_common as e4
    from eval_mixjudge import load_fusion_ckpt
    from mixstate.dsp import apply_recipe

    arm = load_fusion_ckpt(clap_ckpt, model_ckpt, "cpu")
    backbone = e4.panel_backbone(arm)
    panel, clean_anchor = e4.embed_panel(backbone)

    checkpoint = torch.load(model_ckpt, map_location="cpu", weights_only=False)
    cargs = checkpoint.get("args") or {}
    sr = signals.SR

    def _hash(t):
        return hashlib.sha256(np.ascontiguousarray(
            t.detach().cpu().numpy(), dtype=np.float32).tobytes()).hexdigest()

    states = []
    for issue, recipe, severity, vocal_name in MODEL_STATES:
        vocal = signals.signal(vocal_name or "vocal_full")
        backing = signals.signal("backing_full")
        if recipe is not None:
            vocal, backing, ok, reason = apply_recipe(
                issue, recipe, vocal, backing, sr, severity, seed=0)
            if not ok:
                raise SystemExit(
                    f"{recipe}/{severity} was rejected on the fixture "
                    f"({reason}); the model golden needs accepted states")
        z = e4.judge_embed(arm, np.asarray(vocal), np.asarray(backing))
        per_issue = e4.per_anchor_scores(z, panel)
        clean_similarity = float(clean_anchor @ z)
        states.append({
            "issue": issue, "recipe": recipe, "severity": severity,
            "vocal": vocal_name or "vocal_full", "backing": "backing_full",
            "state_embedding_sha256": _hash(z),
            "state_embedding_head": rounded(z[:8].tolist()),
            "state_embedding_norm": round(float(z.norm()), 10),
            "per_issue_similarity": rounded(per_issue),
            "clean_similarity": round(clean_similarity, 10),
            "all_criteria": rounded(e4.all_criteria(per_issue,
                                                    clean_similarity)),
        })

    return {
        "checkpoint_sha256": file_sha256(Path(model_ckpt)),
        "clap_backbone_sha256": file_sha256(Path(clap_ckpt)),
        # The checkpoint records the GPU server's own absolute paths. The
        # identifying part is the tail — which corpus, which run directory —
        # and the filesystem root is both private and useless to a reader, so
        # only the tail is kept.
        "checkpoint_args": {k: _tidy_arg(v) for k, v in sorted(cargs.items())},
        "checkpoint_extra_params": checkpoint.get("extra_params"),
        "state_dict_keys": sorted(checkpoint["model_state"]),
        "n_state_dict_tensors": len(checkpoint["model_state"]),
        "state_dict_shapes": {k: list(v.shape) for k, v in
                              sorted(checkpoint["model_state"].items())},
        "anchor_names": list(e4.ANCHOR_NAMES),
        "anchor_panel_sha256": _hash(panel),
        "clean_anchor_sha256": _hash(clean_anchor),
        "clean_sentence": e4.CLEAN_SENTENCE,
        "embed_dim": int(panel.shape[1]),
        "states": states,
    }


# ── group 8: end-to-end menu selection (needs the released checkpoints) ─────

def freeze_selection(src: Path) -> dict:
    """Score the full 31-candidate menu with the released checkpoint.

    The strongest available check on Phase 7: it records which candidate the
    research implementation picks under each policy, the whole menu's
    aggregates, and the grading against a stand-in professional version.
    """
    clap_ckpt = os.environ.get("MIXJUDGE_CLAP_CKPT")
    model_ckpt = os.environ.get("MIXJUDGE_MODEL_CKPT")
    if not clap_ckpt or not model_ckpt:
        raise SystemExit(
            "the selection group needs MIXJUDGE_CLAP_CKPT and "
            "MIXJUDGE_MODEL_CKPT")

    sys.path.insert(0, str(src / "scripts"))
    import eval4_common as e4
    from eval_mixjudge import load_fusion_ckpt
    from eval4d_selection import CRITERIA, build_grid

    arm = load_fusion_ckpt(clap_ckpt, model_ckpt, "cpu")
    scorer = e4.make_scorer("clap", arm=arm)

    vocal = signals.signal("vocal_full")
    backing = signals.signal("backing_full")
    professional = signals.signal("vocal_reverberant")
    sr = signals.SR

    bell_hz = e4.bell_hz_for(vocal)
    candidates = build_grid(vocal, bell_hz)
    names = sorted(candidates)

    per_issue, clean_similarity, criteria = {}, {}, {}
    for name in names:
        issue_scores, clean = scorer.score(candidates[name], backing)
        per_issue[name] = issue_scores
        clean_similarity[name] = float(clean)
        criteria[name] = e4.all_criteria(issue_scores, float(clean))

    distances = {n: float(e4.D_wet(candidates[n], professional))
                 for n in names}
    oracle = min(distances, key=lambda n: (distances[n], n))
    d_no_edit = distances["no_edit"]
    denominator = d_no_edit - distances[oracle]

    picks = {}
    for criterion in CRITERIA:
        pick = min(names, key=lambda n: (criteria[n][criterion], n))
        d_pick = distances[pick]
        picks[criterion] = {
            "pick": pick,
            "distance_of_pick": round(d_pick, 10),
            "closer": bool(d_pick < d_no_edit - 1e-9),
            "recovery": (round((d_no_edit - d_pick) / denominator, 10)
                         if abs(denominator) > 1e-9 else None),
            "oracle_rank": sorted(
                names, key=lambda n: (criteria[n][criterion], n)
            ).index(oracle) + 1,
        }

    return {
        "vocal": "vocal_full", "backing": "backing_full",
        "professional": "vocal_reverberant",
        "note": "the professional version is a synthetic stand-in; this pins "
                "the selection PATH, not any quality claim",
        "checkpoint_sha256": file_sha256(Path(model_ckpt)),
        "clap_backbone_sha256": file_sha256(Path(clap_ckpt)),
        "bell_hz": round(float(bell_hz), 10),
        "n_candidates": len(names),
        "candidate_names": names,
        "per_issue_similarity": rounded(per_issue),
        "clean_similarity": rounded(clean_similarity),
        "aggregates": rounded(criteria),
        "distances": rounded(distances),
        "oracle": oracle,
        "distance_of_no_edit": round(d_no_edit, 10),
        "recovery_denominator": round(denominator, 10),
        "picks": picks,
    }


# ── driver ──────────────────────────────────────────────────────────────────

GROUPS = {
    "curriculum": freeze_curriculum,
    "recipes": freeze_recipes,
    "grouping": freeze_grouping,
    "losses": freeze_losses,
    "fusion": freeze_fusion,
    "inference": freeze_inference,
    "model": freeze_model,
    "selection": freeze_selection,
}

# Source files the goldens are read out of, hashed into the manifest so a
# later source change that invalidates a golden is detectable.
SOURCE_FILES = [
    "mixstate/data/frames.py",
    "mixstate/data/captions.py",
    "mixstate/data/eval_templates.py",
    "mixstate/dsp/__init__.py",
    "mixstate/dsp/utils.py",
    "mixstate/dsp/eq.py",
    "mixstate/dsp/too_loud.py",
    "mixstate/dsp/too_quiet.py",
    "mixstate/dsp/muddy.py",
    "mixstate/dsp/thin.py",
    "mixstate/dsp/harsh.py",
    "mixstate/dsp/dull.py",
    "mixstate/dsp/too_wet.py",
    "mixstate/dsp/too_dry.py",
    "mixstate/dsp/over_compressed.py",
    "mixstate/dsp/under_compressed.py",
    "mixstate/dsp/masking.py",
    "mixstate/models/fusion.py",
    "mixstate/models/backbone.py",
    "scripts/build_frame_captions.py",
    "scripts/train_structured.py",
    "scripts/eval4_common.py",
    "scripts/eval4d_selection.py",
    "scripts/eval_dry2wet.py",
    "scripts/eval_mixjudge.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", default="all",
                    help=f"comma-separated subset of {sorted(GROUPS)}")
    ap.add_argument("--out", type=Path, default=FIXTURES / "golden")
    args = ap.parse_args()

    src = source_root()
    sys.path.insert(0, str(src))

    # "all" excludes the model group, which needs the released weights; ask
    # for it by name once MIXJUDGE_CLAP_CKPT and MIXJUDGE_MODEL_CKPT are set.
    wanted = ([g for g in sorted(GROUPS) if g not in ("model", "selection")]
              if args.groups == "all" else args.groups.split(","))
    for name in wanted:
        if name not in GROUPS:
            raise SystemExit(f"unknown group {name!r}; known: {sorted(GROUPS)}")

    args.out.mkdir(parents=True, exist_ok=True)
    import platform
    import scipy
    provenance = {
        "generated_from": "source research implementation",
        # Deliberately not the absolute path: the public repository must carry
        # no private filesystem location. The commit and the per-file hashes
        # below are what actually identify what was read.
        "source_repository": "private MixJudge research repository",
        "source_git": git_describe(src),
        "source_file_sha256": {
            p: file_sha256(src / p) for p in SOURCE_FILES
            if (src / p).is_file()},
        "source_files_missing": [p for p in SOURCE_FILES
                                 if not (src / p).is_file()],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
    }
    try:
        import torch
        provenance["environment"]["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import pedalboard
        provenance["environment"]["pedalboard"] = pedalboard.__version__
    except ImportError:
        pass

    written = {}
    for name in wanted:
        print(f"freezing {name} ...", flush=True)
        payload = {"provenance": provenance, "golden": GROUPS[name](src)}
        path = args.out / f"{name}.json"
        path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        written[name] = {"path": str(path.relative_to(PUBLIC)),
                         "sha256": file_sha256(path),
                         "bytes": path.stat().st_size}
        print(f"  -> {path.relative_to(PUBLIC)} "
              f"({path.stat().st_size/1024:.1f} KiB)")

    print(json.dumps(written, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
