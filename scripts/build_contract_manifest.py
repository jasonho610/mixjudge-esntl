#!/usr/bin/env python3
"""Build `tests/fixtures/contract_manifest.json` — the Phase 0 behavioral contract.

The manifest is the single place that records, for every component this
repository extracts from the research implementation:

  - which source file and function is authoritative for it;
  - which paper claim it carries;
  - which golden file records its frozen behavior;
  - what numeric tolerance a comparison is allowed; and
  - why each fixture is in the suite at all.

It is generated rather than hand-written so the recorded hashes cannot drift
away from the files they describe. The prose — the claim mapping, the
tolerances, and the fixture rationales — is authored here and reviewed here.

    python scripts/build_contract_manifest.py            # write
    python scripts/build_contract_manifest.py --check     # verify, exit 1 on drift
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent.parent
FIXTURES = PUBLIC / "tests" / "fixtures"
GOLDEN = FIXTURES / "golden"
MANIFEST = FIXTURES / "contract_manifest.json"

PAPER = {
    "arxiv": "2610.30783",
    "version": "v1",
    "title": "MixJudge: Learning a Language-Queryable Critic for Vocal Mixing",
    "authors": ["Kuan-Hsun Ho", "Yuan-Chiao Cheng", "Yen-Tung Yeh",
                "Yi-Hsuan Yang"],
    "venue_note": "Submitted to ICASSP 2027",
    "dated": "2026-10-22",
}

# The canonical adapted arm's training configuration, recovered from the
# research repository rather than from memory. See `provenance` below.
SUBMITTED_CONFIG = {
    "arm": "b2_joint_stage3_text2",
    "role": "the paper's adapted MixJudge",
    "checkpoint": {
        "repo_id": "Jasonho610/mixjudge-checkpoints",
        "remote_path":
            "checkpoints/e644dd4d6ce71d56__b2_joint_stage3_text2_best.pt",
        "sha256":
            "e644dd4d6ce71d56e0dcf4649de14991a5567d0603c4777fe47b6f66af20f68f",
        "bytes": 194834225,
    },
    "fusion_only_checkpoint": {
        "repo_id": "Jasonho610/mixjudge-checkpoints",
        "remote_path": "checkpoints/d53f2f4d916c0d87__sweep_c4_a6_full_best.pt",
        "sha256":
            "d53f2f4d916c0d87fc863d2953c5690e75efaec00c15a16354eeb2e6c75e873a",
        "bytes": 31481493,
    },
    "clap_backbone": {
        "name": "music_audioset_epoch_15_esc_90.14.pt",
        "repo_id": "Jasonho610/mixjudge-checkpoints",
        "remote_path":
            "checkpoints/fae3e9c087f2909c__music_audioset_epoch_15_esc_90.14.pt",
        "bytes": 2352471003,
        "license": "not stated by its publisher",
    },
    "hyperparameters": {
        "seed": 42,
        "epochs": 60,
        "lr_fusion": 3e-4,
        "lr_text": 3e-5,
        "lr_audio": 3e-5,
        "weight_decay": 1e-2,
        "optimizer": "AdamW",
        "unfreeze_text_layers": 2,
        "unfreeze_audio_layers": 1,
        "fusion_hidden": 2048,
        "fusion_variant": "full",
        "lora_r": 0,
        "loss": "siglip",
        "siglip_target": "recipe_severity",
        "siglip_text_source": "paired",
        "lam_ord": 0.3,
        "lam_sel": 0.1,
        "lam_comp": 0.1,
        "dim_balance": True,
        "groups_per_batch": 12,
        "t_prime_init": "log(10)",
        "bias_init": -10.0,
    },
    "fusion_shape": "2560 -> 2048 -> 1024 -> 512",
    "fusion_only_arm": "siglip_rank_full",
    "provenance": {
        "hyperparameters":
            "artifacts/core_eval_extensions/issue_level_siglip_v1/audits/"
            "config_delta_vs_b2.json :: planned_cli, which records the full "
            "B2 command line alongside the two intentional differences of the "
            "ablation it documents",
        "loss_weights":
            "artifacts/core_eval_extensions/structured_batch_control_v1/"
            "provenance/loss_weight_provenance.json",
        "loss_weight_caveat":
            "that provenance file classifies 0.3/0.1/0.1 as NOT "
            "test-independent: the values were grid-selected on a since-"
            "retired corpus, and every later decision to retain them was made "
            "while viewing frozen test-corpus results. The paper reports them "
            "as set heuristically.",
    },
}

# Paper claim -> the source that implements it and the golden that pins it.
COMPONENTS = {
    "curriculum_vocabulary": {
        "paper_claim":
            "11 issue labels plus clean, forming 5 opposite pairs, with "
            "masking having no named opposite (Section 2)",
        "paper_terms": {
            "issue": "an audible problem",
            "clip": "a 10-second vocal-and-backing excerpt",
            "recipe": "signal processing that instantiates an issue",
            "state": "one processed version of a clip",
        },
        "source": [
            "mixstate/dsp/__init__.py::REGISTRY",
            "mixstate/dsp/__init__.py::DIMENSIONS",
            "mixstate/data/frames.py::DIRECTION_PAIR",
            "mixstate/data/frames.py::LEXICON",
        ],
        "public": ["mixjudge/curriculum/issues.py", "configs/curriculum.yaml"],
        "golden": "curriculum.json",
        "tolerance": "exact",
        "tolerance_reason":
            "vocabulary is discrete; any difference is a different curriculum",
    },
    "caption_generation": {
        "paper_claim":
            "template-generated captions following 'The [subject] [is/sounds] "
            "[optional degree] [quality] [optional scope]', sampled from a "
            "fixed lexicon after issue and severity are chosen (Section 2)",
        "source": [
            "mixstate/data/frames.py::make_captions",
            "mixstate/data/frames.py::slot_swap_negatives",
            "mixstate/data/captions.py::caption_for",
            "mixstate/data/captions.py::_pick_idx",
        ],
        "public": ["mixjudge/curriculum/captions.py"],
        "golden": "curriculum.json",
        "tolerance": "exact",
        "tolerance_reason":
            "caption text is a string; `caption_for` is an md5 over record "
            "identity, so it is reproducible without an RNG and has no "
            "floating-point surface at all",
    },
    "issue_anchors": {
        "paper_claim":
            "one fixed, degree-neutral issue anchor per issue, used as the "
            "stable comparison axis for the selectivity and opposite-issue "
            "losses and as the query panel for issue evidence (Sections 3.1, "
            "4.3)",
        "source": [
            "scripts/build_frame_captions.py::ANCHORS",
            "scripts/build_frame_captions.py::AXIS",
            "mixstate/data/frames.py::CLEAN_CAPTIONS",
            "scripts/eval4_common.py::ANCHOR_NAMES",
            "scripts/eval4_common.py::CLEAN_SENTENCE",
        ],
        "public": ["mixjudge/curriculum/issues.py"],
        "golden": "curriculum.json",
        "tolerance": "exact",
        "tolerance_reason":
            "the anchor panel's text and its order both change every "
            "downstream score; `ANCHOR_NAMES` order is load-bearing",
    },
    "evaluation_templates": {
        "paper_claim":
            "issue retrieval and severity ordering query the model with "
            "sentences that are not the training captions (Section 4.2)",
        "source": ["mixstate/data/eval_templates.py::TEMPLATES"],
        "public": ["mixjudge/curriculum/issues.py"],
        "golden": "curriculum.json",
        "tolerance": "exact",
        "tolerance_reason":
            "the research repository records an incident in which evaluation "
            "query text copied from the training captions turned a metric "
            "artifact into an apparent capability collapse "
            "(mixstate/data/frames.py). Keeping the two pools separate and "
            "byte-pinned is the mitigation.",
    },
    "dsp_recipes": {
        "paper_claim":
            "18 heuristic recipes realizing the 11 issues at mild, medium, "
            "and severe, each with an eligibility check, a severity-scaled "
            "degradation, loudness normalization for most non-level recipes, "
            "and recipe-specific acceptance rules (Section 2)",
        "source": [
            "mixstate/dsp/__init__.py::apply_recipe",
            "mixstate/dsp/utils.py",
            "mixstate/dsp/eq.py",
            "mixstate/dsp/too_loud.py", "mixstate/dsp/too_quiet.py",
            "mixstate/dsp/muddy.py", "mixstate/dsp/thin.py",
            "mixstate/dsp/harsh.py", "mixstate/dsp/dull.py",
            "mixstate/dsp/too_wet.py", "mixstate/dsp/too_dry.py",
            "mixstate/dsp/over_compressed.py",
            "mixstate/dsp/under_compressed.py",
            "mixstate/dsp/masking.py",
        ],
        "public": [
            "mixjudge/curriculum/recipes.py",
            "mixjudge/curriculum/dsp.py",
            "mixjudge/curriculum/measurements.py",
        ],
        "golden": "recipes.json",
        "tolerance": "exact_on_decision, 1e-6_on_measurement",
        "tolerance_reason":
            "the accept/reject decision and its reason string are discrete "
            "and must match exactly: they decide whether a state enters the "
            "corpus. Sample-level output is compared by SHA-256 when the DSP "
            "dependency versions match, and by acoustic measurement within "
            "1e-6 otherwise, because pedalboard and SciPy filter "
            "implementations are not guaranteed bit-stable across versions.",
    },
    "batch_construction": {
        "paper_claim":
            "every training group contains different states of the same clip; "
            "a severity group holds clean plus every available severity of one "
            "recipe, a comparison group holds clean plus up to seven recipes "
            "at one nominal severity (Section 3.1, Figure 1)",
        "source": [
            "scripts/train_structured.py::build_groups",
            "scripts/train_structured.py::rediscover_relations_mod",
            "scripts/train_structured.py::SEV_RANK",
        ],
        "public": ["mixjudge/curriculum/grouping.py"],
        "golden": "grouping.json",
        "tolerance": "exact",
        "tolerance_reason":
            "group membership and ordering are integer index sequences drawn "
            "from `random.Random`, whose Mersenne Twister stream is stable "
            "across Python versions",
    },
    "state_identity": {
        "paper_claim":
            "audio state and caption pairs sharing the same recipe and nominal "
            "severity are positive, including pairs from different clips; all "
            "other pairs are negative (Section 3.1)",
        "source": [
            "scripts/train_structured.py::state_key_recipe_severity",
            "scripts/train_structured.py::state_key_issue",
            "scripts/train_structured.py::state_key_issue_severity",
        ],
        "public": ["mixjudge/curriculum/targets.py"],
        "golden": "grouping.json",
        "tolerance": "exact",
        "tolerance_reason":
            "the target matrix is +1/-1 valued. Note that `recipe_severity` is "
            "the submitted key; `issue` and `issue_severity` are post-paper "
            "ablations and are recorded here only so the public "
            "implementation cannot silently adopt one of them.",
    },
    "objective": {
        "paper_claim":
            "L = L_sig + .3 L_rank + .1 L_sel + .1 L_opp, with a 0.05 "
            "selectivity margin, a 0.10 opposite-issue margin, and masking "
            "omitted from the opposite-issue loss (Section 3.1, Equations 2-5)",
        "source": [
            "scripts/train_structured.py::main.batch_loss",
            "scripts/train_structured.py::main.siglip_term",
            "scripts/train_structured.py::main.infonce_term",
        ],
        "public": [
            "mixjudge/losses/state_matching.py",
            "mixjudge/losses/ranking.py",
            "mixjudge/losses/selectivity.py",
            "mixjudge/losses/opposite_issue.py",
            "mixjudge/losses/objective.py",
        ],
        "golden": "losses.json",
        "tolerance": 1e-6,
        "tolerance_reason":
            "float32 accumulation over a batch; 1e-6 is the plan's declared "
            "bound and is comfortably above the observed spread",
        "known_deviation_from_paper_notation":
            "the source divides the ranking term by the squared group size and "
            "the selectivity and opposite-issue terms by the group size, then "
            "sums across the batch's groups. Equations 2-4 as printed carry no "
            "such normalization. The public implementation reproduces the "
            "source arithmetic, because the source is what the released "
            "checkpoint was trained with, and exposes the unnormalized "
            "per-constraint form separately for readers checking the "
            "equations.",
    },
    "relational_fusion": {
        "paper_claim":
            "z_A = norm F([h~_b, h~_v, h~_m, h~_v - h~_b, h~_m - h~_b]) with "
            "h~_r = h_r + e_r for a learnable role embedding e_r, and a fusion "
            "network mapping 2560 through 2048 and 1024 GELU layers with 0.1 "
            "dropout to 512 (Section 3, Equation 1)",
        "source": [
            "mixstate/models/fusion.py::FusionMLP",
            "mixstate/models/fusion.py::MixJudgeCLAP.fuse_embeddings",
        ],
        "public": [
            "mixjudge/model/relational_fusion.py",
            "mixjudge/model/mixjudge.py",
        ],
        "golden": "fusion.json",
        "tolerance": 1e-6,
        "tolerance_reason":
            "three float32 matrix multiplies; comparison is against the source "
            "module loaded with identical weights, so only accumulation order "
            "can differ",
        "note":
            "the source names the slots submix/stem/blend. They are the "
            "paper's backing/vocal/blend respectively: `role_sub` marks the "
            "backing and `role_stem` marks the vocal. The public API uses the "
            "paper's names.",
    },
    "checkpoint_loading": {
        "paper_claim":
            "fusion-only updates the fusion network, role embeddings, and "
            "SigLIP scale and bias; adapted additionally updates the final "
            "HTSAT stage, the final two RoBERTa layers, and their projections "
            "(Section 3.1)",
        "source": [
            "mixstate/models/backbone.py::CLAPBackbone",
            "scripts/eval_mixjudge.py::load_fusion_ckpt",
            "scripts/train_structured.py :: checkpoint save block",
        ],
        "public": ["mixjudge/model/checkpoint.py"],
        "golden": "model.json",
        "tolerance": 5e-06,
        "tolerance_reason":
            "RESOLVED in Phase 6: the checkpoint archive became public during "
            "the rebuild, so the loader is verified against the released "
            "adapted checkpoint rather than a synthetic stand-in. All three "
            "released files match the SHA-256 values recorded in the research "
            "repository's own archive manifest. The comparison is independent "
            "on the audio side — the golden came through the research "
            "repository's vendored laion_clap, this package depends on the "
            "published release — so text embeddings are bit-identical while "
            "per-issue similarities agree to 4.5e-07. The tolerance is set an "
            "order of magnitude above that measured worst case, because the "
            "audio path runs a resampler, a mel transform and a 72M-parameter "
            "encoder in float32 and two library copies accumulate in "
            "different orders.",
        "findings": [
            "extra_params is None in both released checkpoints: the trained "
            "SigLIP scale and bias were never persisted. Inference is "
            "unaffected (cosine similarity never touches them), but "
            "recomputing the training loss from a released checkpoint uses "
            "the initialization values.",
            "the checkpoints carry dim_head and severity_head, auxiliary "
            "objectives the submitted inference path ignores. This package "
            "constructs them so the checkpoint loads with zero unexpected "
            "keys, which is what makes the key-coverage check meaningful.",
            "laion-clap declares neither torchvision (imported at module "
            "load) nor torchaudio (the 44.1-to-48 kHz resample at the model "
            "boundary); both are in the [model] extra.",
        ],
    },
    "issue_evidence": {
        "paper_claim":
            "e_i(A) = s(A, q_i) - s(A, q_0), where q_0 is the clean-state "
            "description; mean evidence summarizes the 11 values and maximum "
            "evidence takes the strongest; each policy selects the candidate "
            "with the lowest aggregate (Section 4.3)",
        "source": [
            "scripts/eval4_common.py::all_criteria",
            "scripts/eval4_common.py::per_anchor_scores",
            "scripts/eval4_common.py::problemness_both",
            "scripts/eval4_common.py::embed_panel",
        ],
        "public": ["mixjudge/inference/evidence.py"],
        "golden": "inference.json",
        "tolerance": 1e-9,
        "tolerance_reason":
            "a subtraction and a mean over 11 float64 values",
        "naming": {
            "paper_mean_evidence": "mean_margin",
            "paper_max_evidence": "margin",
            "not_in_paper": ["mean", "maxfault"],
            "note":
                "the source calls the aggregate `problemness`; that word "
                "appears nowhere in the paper and is not used in this "
                "repository. `mean` and `maxfault` are the same aggregates "
                "without the clean-relative subtraction: they are NOT the "
                "paper's policies, and `recovery_median_mean` = .741 in "
                "particular is not the paper's R_med of .665.",
        },
    },
    "menu_selection": {
        "paper_claim":
            "a fixed menu of 31 processing candidates per raw vocal: no edit, "
            "18 single-control settings spanning gain, low- and mid-band "
            "equalization, compression, and reverb, and 12 two-control "
            "combinations drawn from the same operations (Section 4.3)",
        "source": [
            "scripts/eval_dry2wet.py::CHAIN",
            "scripts/eval_dry2wet.py::apply_chain",
            "scripts/eval4d_selection.py::build_grid",
            "scripts/eval4d_selection.py::COMBOS",
            "scripts/eval4_common.py::bell_hz_for",
        ],
        "public": ["mixjudge/inference/menu_selection.py"],
        "golden": "inference.json",
        "tolerance": "exact_on_names, 1e-6_on_audio",
        "tolerance_reason":
            "the candidate name set is discrete and must be exactly 31. The "
            "rendered audio goes through the same pedalboard filters as the "
            "recipes and carries the same cross-version caveat.",
    },
    "acoustic_distance": {
        "paper_claim":
            "D is the absolute RMS-level difference plus the mean absolute "
            "log-energy difference across eight octave bands from 62 Hz to "
            "16 kHz (Section 4.3)",
        "source": ["scripts/eval_dry2wet.py::mel_dist"],
        "public": ["mixjudge/inference/distance.py"],
        "golden": "inference.json",
        "tolerance": 1e-9,
        "tolerance_reason":
            "float64 FFT and sums throughout, no filter design involved",
    },
}

# Why each fixture signal exists. Phase 0 requires a stated reason per fixture.
FIXTURE_RATIONALE = {
    "vocal_full":
        "the accepting fixture for most recipes: carries body, presence, air, "
        "and sibilant bursts, and peaks at 0.42 so +6 dB stays clean while "
        "+10.5 dB clips, which is the boundary too_loud_level and "
        "too_loud_level_clipped split on",
    "vocal_dark":
        "band-limited, so dull_air has no air to cut and harsh_sibilance finds "
        "no sibilant content; also pushes harsh_presence past its headroom "
        "gate",
    "vocal_boxy":
        "an already-elevated 100-300 Hz zone, which thin_body_deficit refuses "
        "to cut",
    "vocal_bright_thin":
        "almost no low-mid body: the ineligible fixture for muddy_tone and the "
        "lacks-energy branch of thin_body_deficit and thin_presence_tilt",
    "vocal_mid_body":
        "a 100-300 Hz zone between thin_body_deficit's two gates, which is the "
        "only way to reach that recipe's accepting branch",
    "vocal_peaky_3k":
        "an extreme 2.5-3 kHz resonance, which thin_presence_tilt's "
        "pre-condition rejects",
    "vocal_dynamic":
        "a 25 dB crest factor, which is what makes over_compressed's limiter "
        "actually engage: vocal_full sits near 8 dB, already under even the "
        "severe 10 dB ceiling, so the recipe would apply makeup gain only",
    "vocal_flat":
        "crest factor below 2.0, the gate both compression recipes refuse",
    "vocal_reverberant":
        "paired with vocal_full as its dry reference, the eligible fixture for "
        "too_dry_dereverb; also the stand-in professional version in the menu "
        "selection example",
    "backing_full":
        "dense broadband backing, equal to the sum of backing_stems, at a peak "
        "that preserves the too_loud headroom boundary",
    "backing_lowmid":
        "dominated by the 200-500 Hz clash zone, the only level at which "
        "muddy_clash's mute test registers real interference",
    "backing_quiet":
        "more than 20 dB below the vocal, the gate under_compressed_fader "
        "refuses",
    "backing_near_silent":
        "far enough below the vocal that too_quiet_level's solver drives the "
        "attenuation past the vocal's own noise floor",
    "backing_sparse":
        "no 200-500 Hz content, so muddy_clash has nothing to clash with",
    "backing_incoherent":
        "band energy present but never simultaneous with the vocal's, which is "
        "what the temporal-coincidence gates in muddy_clash and "
        "masking_static reject",
    "backing_stems/bass": "part of backing_full; low register",
    "backing_stems/keys": "part of backing_full; dominates 200-500 Hz",
    "backing_stems/guitar": "part of backing_full; mid register",
    "backing_stems/drums": "part of backing_full; broadband transients",
    "masking_stems/keys":
        "the stem masking_static selects as the real competitor, being the one "
        "that corresponds to the vocal's measured presence peak",
    "masking_stems/guitar": "competing mid-band stem in the masking backing",
    "masking_stems/drums": "broadband stem giving the audibility gate a "
                           "genuine rest-of-mix to measure against",
    "masking_stems_quiet_competitor/keys":
        "the winning stem 30 dB down, so boosting it cannot mask anything and "
        "the mute test refuses the state",
    "masking_stems_quiet_competitor/guitar": "unchanged from masking_stems",
    "masking_stems_quiet_competitor/drums": "unchanged from masking_stems",
}

# Requirements of the rebuild plan that the source implementation cannot
# satisfy, recorded rather than worked around.
DECLARED_GAPS = [
    {
        "requirement":
            "Phase 3: at least one ineligible or boundary fixture per recipe "
            "returns the expected reason",
        "unsatisfied_for": ["too_wet_quantity", "too_wet_timing",
                            "too_dry_band_contrast"],
        "finding":
            "these three recipes have no rejecting branch in the source at "
            "all: every return path is ok=True. too_dry_band_contrast returns "
            "a distinctive non-empty reason at severe severity, which the "
            "suite pins as its boundary case; the two too_wet recipes apply no "
            "gate whatsoever.",
        "evidence": [
            "mixstate/dsp/too_wet.py::too_wet_quantity",
            "mixstate/dsp/too_wet.py::too_wet_timing",
            "mixstate/dsp/too_dry.py::too_dry_band_contrast",
        ],
        "resolution":
            "documented, not fabricated. Inventing a rejection these recipes "
            "do not implement would misrepresent the curriculum.",
    },
    {
        "requirement":
            "Phase 3: every recipe's acceptance behavior is exercised on both "
            "sides of each of its gates",
        "unsatisfied_for": ["masking_static"],
        "finding":
            "the audibility gate in `_get_winner_stem` (a stem that "
            "corresponds to the vocal's presence peak but is too quiet to be "
            "audibly boosted against the rest of the mix) is not reached by "
            "any synthetic fixture built so far: attenuating the winning stem "
            "enough to trip it also drops the mute-test gain below its "
            "threshold, so the mute test refuses first.",
        "evidence": ["mixstate/dsp/masking.py::_get_winner_stem"],
        "resolution":
            "three of masking_static's four gates are covered (temporal "
            "coincidence, per-stem presence, mute test). The audibility gate "
            "is covered by unit tests of the selection function in isolation, "
            "not end to end.",
    },
    {
        "requirement":
            "Phase 0: golden outputs can be regenerated from the source "
            "implementation; Phase 6: the public checkpoint reproduces source "
            "scores",
        "status": "LARGELY CLOSED in Phase 6 — see resolution",
        "unsatisfied_for": ["gpu_inference", "fusion_only_scores"],
        "finding":
            "no MixJudge checkpoint and no CLAP backbone checkpoint is present "
            "on the extraction machine. Every golden in this contract is "
            "therefore generated from a path that does not require trained "
            "weights: the recipes, the captions, the grouping, the losses, the "
            "fusion forward on fixed weights, the evidence arithmetic, the "
            "menu rendering, and the distance metric.",
        "evidence": [
            "docs/limitations/threats.md :: T9 (research repository)",
            "docs/generated/ARM_SEEDS.json :: checkpoints live under "
            "/workspace on the GPU server",
        ],
        "resolution":
            "The checkpoint archive became public during the rebuild, so "
            "Phase 6 ran its real gate: the adapted checkpoint, the CLAP "
            "backbone, and the fusion-only checkpoint were all downloaded and "
            "hash-verified against the research repository's archive "
            "manifest, and the public implementation reproduces the research "
            "implementation's issue similarities to 4.5e-07 on ten fixture "
            "states, with bit-identical text embeddings. Two items remain: "
            "GPU inference is untested for want of a CUDA device, and the "
            "fusion-only checkpoint is hash-verified but not score-verified "
            "(only the adapted arm has a golden).",
    },
    {
        "requirement": "Phase 3: DSP comparisons byte-exact where the "
                       "dependency permits",
        "unsatisfied_for": ["cross_version_dsp"],
        "finding":
            "pedalboard's Limiter, PeakFilter, and Reverb and SciPy's filter "
            "design are not guaranteed bit-stable across versions, and the "
            "extraction environment runs numpy 2.4.6 against a pyproject that "
            "pinned numpy<2.0.0 in the research repository.",
        "evidence": ["mixstate/dsp/eq.py"],
        "resolution":
            "the environment that produced each golden is recorded in the "
            "golden's own provenance block. Sample hashes are checked when "
            "versions match and skipped with an explicit message when they do "
            "not; the accept/reject decision, the reason string, and the "
            "acoustic measurements are always checked.",
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    goldens = {}
    provenance = None
    for path in sorted(GOLDEN.glob("*.json")):
        payload = json.loads(path.read_text())
        goldens[path.stem] = {
            "path": str(path.relative_to(PUBLIC)),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        if provenance is None:
            provenance = payload["provenance"]
        elif payload["provenance"] != provenance:
            goldens[path.stem]["provenance_differs"] = True
            goldens[path.stem]["provenance"] = payload["provenance"]

    missing = [name for name, spec in COMPONENTS.items()
               if spec["golden"] and spec["golden"].removesuffix(".json")
               not in goldens]

    signals_path = FIXTURES / "signals.py"
    recipes = json.loads((GOLDEN / "recipes.json").read_text())["golden"]

    return {
        "schema": "mixjudge/contract_manifest/1",
        "purpose":
            "Phase 0 behavioral contract: what this repository extracts, from "
            "where, pinned by which golden, within what tolerance, and what "
            "remains unverified.",
        "paper": PAPER,
        "submitted_config": SUBMITTED_CONFIG,
        "source_provenance": provenance,
        "fixture_generator": {
            "path": str(signals_path.relative_to(PUBLIC)),
            "sha256": sha256_file(signals_path),
            "sample_rate": recipes["sample_rate"],
            "redistributable": True,
            "redistribution_basis":
                "every fixture is synthesized from seeded NumPy; no sample "
                "originates from MedleyDB, MoisesDB, or MUSDB18-HQ, all of "
                "which are CC BY-NC-SA and whose ShareAlike term constrains "
                "redistributing derived audio",
            "signal_sha256": recipes["fixture_sha256"],
            "rationale": FIXTURE_RATIONALE,
        },
        "components": COMPONENTS,
        "goldens": goldens,
        "goldens_missing_for_components": missing,
        "coverage": {
            "n_issues": len(recipes["dimensions"]),
            "n_recipes": recipes["n_recipes"],
            "n_recipe_cases": len(recipes["cases"]),
            "recipes_with_accepting_case": sorted(
                {c["recipe"] for c in recipes["cases"] if c["ok"]}),
            "recipes_with_rejecting_case": sorted(
                {c["recipe"] for c in recipes["cases"] if not c["ok"]}),
        },
        "declared_gaps": DECLARED_GAPS,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify the committed manifest matches, do not write")
    args = ap.parse_args()

    built = build()
    if built["goldens_missing_for_components"]:
        print("FAIL: components without a golden file: "
              f"{built['goldens_missing_for_components']}", file=sys.stderr)
        return 1

    text = json.dumps(built, indent=1, sort_keys=True) + "\n"
    if args.check:
        if not MANIFEST.is_file():
            print(f"FAIL: {MANIFEST} does not exist", file=sys.stderr)
            return 1
        current = MANIFEST.read_text()
        if current != text:
            print("FAIL: contract_manifest.json is stale; "
                  "run scripts/build_contract_manifest.py", file=sys.stderr)
            return 1
        print(f"OK: {MANIFEST.relative_to(PUBLIC)} matches its sources")
        return 0

    MANIFEST.write_text(text)
    cov = built["coverage"]
    print(f"wrote {MANIFEST.relative_to(PUBLIC)} "
          f"({MANIFEST.stat().st_size/1024:.1f} KiB)")
    print(f"  {len(built['components'])} components, "
          f"{len(built['goldens'])} golden files")
    print(f"  {cov['n_recipes']} recipes, {cov['n_recipe_cases']} cases, "
          f"{len(cov['recipes_with_accepting_case'])} with an accepting case, "
          f"{len(cov['recipes_with_rejecting_case'])} with a rejecting case")
    print(f"  {len(built['declared_gaps'])} declared gaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
