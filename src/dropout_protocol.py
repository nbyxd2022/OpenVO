"""Deterministic, ground-truth-free dropout protocols for VO evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np


def generate_block_mask(
    frame_count: int,
    removed_fraction: float,
    seed: int,
    min_block: int = 1,
    max_block: int = 5,
) -> dict[str, Any]:
    """Generate exact-count missing-frame blocks while retaining both endpoints."""
    if frame_count < 3:
        raise ValueError("At least three frames are required")
    if not 0.0 < removed_fraction < 1.0:
        raise ValueError("removed_fraction must lie strictly between zero and one")
    if not 1 <= min_block <= max_block:
        raise ValueError("Expected 1 <= min_block <= max_block")

    target = int(round(frame_count * removed_fraction))
    target = min(target, frame_count - 2)
    rng = np.random.default_rng(seed)

    lengths = []
    remaining = target
    while remaining:
        allowed = [
            length
            for length in range(min_block, min(max_block, remaining) + 1)
            if remaining - length == 0 or remaining - length >= min_block
        ]
        if not allowed:
            raise ValueError("Removed-frame target cannot satisfy the block limits")
        length = int(rng.choice(allowed))
        lengths.append(length)
        remaining -= length
    rng.shuffle(lengths)

    # Interior blocks are separated by at least one retained frame.  Allocate
    # every other retained frame randomly to the before/inter-block/after gaps.
    block_count = len(lengths)
    interior = frame_count - 2
    minimum_separators = block_count - 1
    spare = interior - target - minimum_separators
    if spare < 0:
        raise ValueError(
            "Requested dropout cannot be represented with separated blocks; "
            "reduce the fraction or increase max_block"
        )
    allocations = rng.multinomial(spare, np.full(block_count + 1, 1 / (block_count + 1)))
    gaps = allocations.astype(int)
    if block_count > 1:
        gaps[1:block_count] += 1

    blocks = []
    removed = []
    cursor = 1 + int(gaps[0])
    for index, length in enumerate(lengths):
        stop = cursor + length
        blocks.append({"start": cursor, "stop": stop - 1, "frames": length})
        removed.extend(range(cursor, stop))
        cursor = stop + int(gaps[index + 1])

    removed = np.asarray(removed, dtype=int)
    if (
        len(removed) != target
        or len(np.unique(removed)) != target
        or np.any(removed <= 0)
        or np.any(removed >= frame_count - 1)
    ):
        raise AssertionError("Generated block mask violates its invariants")
    kept = np.setdiff1d(np.arange(frame_count), removed, assume_unique=True)
    return {
        "seed": int(seed),
        "removed_fraction_requested": float(removed_fraction),
        "removed_fraction_actual": float(len(removed) / frame_count),
        "removed_count": int(len(removed)),
        "kept_count": int(len(kept)),
        "blocks": blocks,
        "removed_frames": removed.tolist(),
        "kept_frames": kept.tolist(),
    }


def build_full_sequence_manifest(
    frame_counts: dict[str, int],
    masks: int = 5,
    removed_fraction: float = 0.2,
    base_seed: int = 20270201,
    min_block: int = 1,
    max_block: int = 5,
) -> dict[str, Any]:
    """Pre-register full-sequence masks without consulting images, poses, or errors."""
    if masks < 1:
        raise ValueError("masks must be positive")
    manifest: dict[str, Any] = {
        "protocol": {
            "name": "full_kitti_irregular_block_dropout_v1",
            "model_outputs_used": False,
            "ground_truth_used": False,
            "endpoints_retained": True,
            "masks_per_sequence": int(masks),
            "removed_fraction": float(removed_fraction),
            "block_length_frames": [int(min_block), int(max_block)],
            "base_seed": int(base_seed),
        },
        "sequences": {},
    }
    for sequence in sorted(frame_counts):
        conditions = []
        for mask_index in range(masks):
            seed = base_seed + mask_index * 1000 + int(sequence)
            condition = generate_block_mask(
                frame_counts[sequence],
                removed_fraction,
                seed,
                min_block,
                max_block,
            )
            condition["name"] = f"mask_{mask_index:02d}"
            conditions.append(condition)
        manifest["sequences"][sequence] = {
            "frame_count": int(frame_counts[sequence]),
            "conditions": conditions,
        }
    return manifest


def validate_manifest_sequence(
    manifest: dict[str, Any], sequence: str, frames: np.ndarray
) -> list[dict[str, Any]]:
    """Return validated condition entries for one selected full sequence."""
    if sequence not in manifest.get("sequences", {}):
        raise KeyError(f"Dropout manifest has no KITTI sequence {sequence}")
    entry = manifest["sequences"][sequence]
    if int(entry["frame_count"]) != len(frames):
        raise ValueError(f"Dropout manifest frame count mismatch for {sequence}")
    names = set()
    validated = []
    for condition in entry["conditions"]:
        name = condition["name"]
        if name == "clean" or name in names:
            raise ValueError(f"Invalid or duplicate condition name {name!r}")
        names.add(name)
        removed = np.asarray(condition["removed_frames"], dtype=int)
        kept = np.asarray(condition["kept_frames"], dtype=int)
        if (
            not np.array_equal(np.union1d(removed, kept), frames)
            or np.intersect1d(removed, kept).size
            or kept[0] != frames[0]
            or kept[-1] != frames[-1]
            or np.any(np.diff(kept) <= 0)
        ):
            raise ValueError(f"Invalid frame partition for {sequence}/{name}")
        validated.append({**condition, "removed_frames": removed, "kept_frames": kept})
    return validated
