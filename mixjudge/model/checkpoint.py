"""Loading, verifying, and inspecting a released MixJudge checkpoint.

A checkpoint carries its own training configuration under `args`, so the
architecture is reconstructed from the weights' own record rather than from a
flag the caller has to get right. That matters: a checkpoint trained with a
2048-wide fusion network will load silently into a 1024-wide one only to
produce confident nonsense, because `load_state_dict(strict=False)` reports a
shape mismatch as a missing key.

So this module checks. `load_checkpoint` refuses a checkpoint whose fusion or
adapted-encoder weights did not land, rather than returning a model that looks
fine.

Run it directly to verify or inspect a file:

    python -m mixjudge.model.checkpoint --verify path/to/best.pt
    python -m mixjudge.model.checkpoint --inspect path/to/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

#: The released checkpoints, by the filename they carry on Hugging Face.
#: Hashes are from the research repository's own archive-verification record.
RELEASED_CHECKPOINTS = {
    "e644dd4d6ce71d56__b2_joint_stage3_text2_best.pt": {
        "role": "adapted — the paper's main result",
        "sha256":
            "e644dd4d6ce71d56e0dcf4649de14991a5567d0603c4777fe47b6f66af20f68f",
        "bytes": 194834225,
        "arm": "b2_joint_stage3_text2",
    },
    "d53f2f4d916c0d87__sweep_c4_a6_full_best.pt": {
        "role": "fusion-only — both CLAP encoders frozen",
        "sha256":
            "d53f2f4d916c0d87fc863d2953c5690e75efaec00c15a16354eeb2e6c75e873a",
        "bytes": 31481493,
        "arm": "siglip_rank_full",
    },
    "fae3e9c087f2909c__music_audioset_epoch_15_esc_90.14.pt": {
        "role": "the frozen CLAP backbone both arms are built on",
        "sha256":
            "fae3e9c087f2909c28a09dc31c8dfcdacbc42ba44c70e972b58c1bd1caf6dedd",
        "bytes": 2352471003,
        "arm": None,
    },
}

HF_REPO = "Jasonho610/mixjudge-checkpoints"

#: Parameter-name prefixes, and what each group is.
KEY_GROUPS = {
    "fusion.": "the relational fusion network",
    "role_": "the three learnable role embeddings",
    "backbone.": "adapted CLAP encoder weights",
    "dim_head.": "an auxiliary issue classifier — never read at inference",
    "severity_head.": "an auxiliary severity regressor — never read at inference",
    "log_temp": "the InfoNCE temperature — unused by the submitted objective",
    "slot_adapter.": "an external-encoder projection, for post-paper arms",
    "audio_encoder.": "an external audio encoder, for post-paper arms",
}

#: Keys that must land for the model to be the one the checkpoint describes.
#: A fusion or adapted-encoder weight that fails to load is the failure mode
#: that produces a plausible number from the wrong weights.
CRITICAL_PREFIXES = ("fusion.", "role_", "backbone.", "audio_encoder.")


@dataclass
class CheckpointInfo:
    """What a checkpoint file says about itself."""

    path: Path
    args: dict
    state_dict: dict
    extra_params: dict | None = None
    sha256: str | None = None

    @property
    def fusion_hidden(self) -> int:
        """The fusion network's hidden width, read from the weights themselves.

        Preferred over `args`, because the weights are what will actually be
        loaded. The two agree in every released checkpoint, and
        `check_consistency` says so if they ever do not.
        """
        weight = self.state_dict.get("fusion.net.0.weight")
        if weight is None:
            raise KeyError(
                f"{self.path.name} carries no fusion.net.0.weight; it is not a "
                f"MixJudge fusion checkpoint")
        return int(weight.shape[0])

    @property
    def embed_dim(self) -> int:
        """The encoder's projected width, read from the role embeddings."""
        role = self.state_dict.get("role_stem")
        if role is None:
            raise KeyError(f"{self.path.name} carries no role embeddings")
        return int(role.shape[0])

    @property
    def is_adapted(self) -> bool:
        """Whether this checkpoint adapted its encoders, or froze them.

        Read from the presence of saved encoder weights, not from `args`: the
        trainer saves a `backbone.` key only for a parameter that was
        trainable, so their presence *is* the adaptation.
        """
        return any(k.startswith("backbone.") for k in self.state_dict)

    @property
    def scope(self) -> str:
        return "adapted" if self.is_adapted else "fusion-only"

    @property
    def unfreeze_text_layers(self) -> int:
        return int(self.args.get("unfreeze_text_layers") or 0)

    @property
    def unfreeze_audio_layers(self) -> int:
        return int(self.args.get("unfreeze_audio_layers") or 0)

    @property
    def lora_rank(self) -> int:
        return int(self.args.get("lora_r") or 0)

    @property
    def context_arm(self) -> str | None:
        return self.args.get("context_arm") or None

    @property
    def external_encoder(self) -> str | None:
        return self.args.get("external_encoder") or None

    def group_keys(self) -> dict[str, list[str]]:
        """Parameter names grouped by what they are."""
        grouped: dict[str, list[str]] = {name: [] for name in KEY_GROUPS}
        grouped["unrecognized"] = []
        for key in sorted(self.state_dict):
            for prefix in KEY_GROUPS:
                if key.startswith(prefix):
                    grouped[prefix].append(key)
                    break
            else:
                grouped["unrecognized"].append(key)
        return {name: keys for name, keys in grouped.items() if keys}

    def check_consistency(self) -> list[str]:
        """Disagreements between the recorded `args` and the actual weights."""
        problems = []
        recorded = self.args.get("fusion_hidden")
        if recorded is not None and int(recorded) != self.fusion_hidden:
            problems.append(
                f"args records fusion_hidden={recorded} but "
                f"fusion.net.0.weight is {self.fusion_hidden} wide")
        variant = self.args.get("fusion_variant")
        if variant not in (None, "full"):
            problems.append(
                f"fusion_variant={variant!r} is a post-paper slot ablation; "
                f"this package implements the submitted 'full' architecture "
                f"only")
        expected_in = 5 * self.embed_dim
        actual_in = int(self.state_dict["fusion.net.0.weight"].shape[1])
        if actual_in != expected_in:
            problems.append(
                f"fusion input is {actual_in} wide but five "
                f"{self.embed_dim}-d slots need {expected_in}")
        if self.lora_rank:
            problems.append(
                f"lora_r={self.lora_rank} is a post-paper arm; its adapters "
                f"cannot be loaded by this package")
        if self.external_encoder:
            problems.append(
                f"external_encoder={self.external_encoder!r} is a post-paper "
                f"arm this package does not implement")
        if self.context_arm:
            problems.append(
                f"context_arm={self.context_arm!r} is a post-paper slot "
                f"ablation this package does not implement")
        return problems

    def summary(self) -> str:
        lines = [
            f"{self.path.name}",
            f"  scope            {self.scope}",
            f"  arm              {self.args.get('out', '(unrecorded)')}"
            if self.args.get("out") else "  arm              (unrecorded)",
            f"  embed dim        {self.embed_dim}",
            f"  fusion           {5 * self.embed_dim} -> {self.fusion_hidden} "
            f"-> {self.fusion_hidden // 2} -> {self.embed_dim}",
            f"  tensors          {len(self.state_dict)}",
        ]
        if self.is_adapted:
            lines.append(
                f"  adapted          {self.unfreeze_text_layers} RoBERTa "
                f"layer(s), {self.unfreeze_audio_layers} HTSAT stage(s)")
        for name, keys in self.group_keys().items():
            label = KEY_GROUPS.get(name, "NOT RECOGNIZED")
            lines.append(f"  {name:<16} {len(keys):>3}  {label}")
        if self.extra_params:
            lines.append(f"  extra_params     {self.extra_params}")
        else:
            lines.append(
                "  extra_params     none — the trained SigLIP scale and bias "
                "were not persisted")
        problems = self.check_consistency()
        if problems:
            lines.append("  PROBLEMS:")
            lines.extend(f"    - {p}" for p in problems)
        return "\n".join(lines)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks so a 2 GB backbone fits in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: str | Path, expected_sha256: str | None = None) -> str:
    """Verify a checkpoint's SHA-256 and return it.

    With no expectation given, the filename is matched against
    `RELEASED_CHECKPOINTS`. An unrecognized filename is hashed and returned
    without judgement — plenty of legitimate checkpoints are not released ones.

    Raises:
        ValueError: if the hash does not match what was expected.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")

    digest = sha256_file(path)
    if expected_sha256 is None:
        known = RELEASED_CHECKPOINTS.get(path.name)
        if known is None:
            return digest
        expected_sha256 = known["sha256"]
        if known["bytes"] != path.stat().st_size:
            raise ValueError(
                f"{path.name} is {path.stat().st_size} bytes, but the released "
                f"file is {known['bytes']}; the download is incomplete or the "
                f"file is not the one it is named after")

    if digest != expected_sha256:
        raise ValueError(
            f"{path.name} hashes to {digest} but {expected_sha256} was "
            f"expected. Do not use it: a truncated or substituted checkpoint "
            f"loads without complaint and produces plausible nonsense.")
    return digest


def load_checkpoint(path: str | Path, verify: bool = True) -> CheckpointInfo:
    """Read a checkpoint and report what it contains.

    Loads weights onto the CPU and does not build a model — use
    `mixjudge.model.mixjudge.MixJudge.from_checkpoint` for that.

    Args:
        path: the checkpoint file.
        verify: check the SHA-256 against `RELEASED_CHECKPOINTS` when the
            filename is a released one.

    Raises:
        ValueError: on a hash mismatch, a missing `model_state`, or a recorded
            configuration this package does not implement.
    """
    import torch

    path = Path(path)
    digest = verify_file(path) if verify else None

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(
            f"{path.name} has no 'model_state'; it does not look like a "
            f"MixJudge checkpoint (top-level keys: "
            f"{sorted(payload)[:6] if isinstance(payload, dict) else type(payload)})")

    info = CheckpointInfo(
        path=path,
        args=payload.get("args") or {},
        state_dict=payload["model_state"],
        extra_params=payload.get("extra_params"),
        sha256=digest,
    )
    problems = info.check_consistency()
    if problems:
        raise ValueError(
            f"{path.name} records a configuration this package does not "
            f"implement:\n  " + "\n  ".join(problems))
    return info


def report_load(missing: list[str], unexpected: list[str]) -> None:
    """Raise if any critical weight failed to land.

    `load_state_dict(strict=False)` is used because a checkpoint legitimately
    omits the frozen encoder weights, which are reconstructed from the CLAP
    backbone. But a *fusion* or *adapted-encoder* key in either list means the
    model is not the one the checkpoint describes, and the resulting scores
    would be confident and wrong.
    """
    bad_unexpected = [k for k in unexpected
                      if k.startswith(CRITICAL_PREFIXES)]
    bad_missing = [k for k in missing if k.startswith(("fusion.", "role_"))]
    if bad_unexpected:
        raise RuntimeError(
            f"{len(bad_unexpected)} trained weight(s) in the checkpoint found "
            f"no home in the model, so they were silently discarded: "
            f"{bad_unexpected[:4]}. The architecture does not match the "
            f"checkpoint.")
    if bad_missing:
        raise RuntimeError(
            f"{len(bad_missing)} fusion or role parameter(s) got no value "
            f"from the checkpoint: {bad_missing[:4]}. The model would be "
            f"running on its initialization.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--verify", type=Path, metavar="PATH",
                        help="check a file's SHA-256 and exit")
    parser.add_argument("--inspect", type=Path, metavar="PATH",
                        help="describe a checkpoint's contents")
    parser.add_argument("--list", action="store_true",
                        help="list the released checkpoints and their hashes")
    args = parser.parse_args(argv)

    if args.list:
        print(f"Released checkpoints — https://huggingface.co/{HF_REPO}\n")
        for name, meta in RELEASED_CHECKPOINTS.items():
            print(f"  {name}")
            print(f"    {meta['role']}")
            print(f"    sha256 {meta['sha256']}")
            print(f"    {meta['bytes']:,} bytes\n")
        return 0

    target = args.verify or args.inspect or args.checkpoint
    if target is None:
        parser.error("give a checkpoint path, or --list")

    try:
        if args.verify or not args.inspect:
            digest = verify_file(target)
            known = RELEASED_CHECKPOINTS.get(Path(target).name)
            label = f" ({known['role']})" if known else " (not a released file)"
            print(f"OK  {Path(target).name}{label}")
            print(f"    sha256 {digest}")
            if args.verify:
                return 0
        print(load_checkpoint(target, verify=False).summary())
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "RELEASED_CHECKPOINTS", "HF_REPO", "KEY_GROUPS", "CRITICAL_PREFIXES",
    "CheckpointInfo", "sha256_file", "verify_file", "load_checkpoint",
    "report_load", "main",
]


if __name__ == "__main__":
    sys.exit(main())
