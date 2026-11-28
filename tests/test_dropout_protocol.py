import numpy as np

from dropout_protocol import (
    build_full_sequence_manifest,
    generate_block_mask,
    validate_manifest_sequence,
)


def test_block_mask_is_exact_deterministic_partition():
    first = generate_block_mask(271, 0.2, seed=17)
    second = generate_block_mask(271, 0.2, seed=17)
    assert first == second
    assert first["removed_count"] == round(271 * 0.2)
    assert first["kept_frames"][0] == 0
    assert first["kept_frames"][-1] == 270
    assert all(1 <= block["frames"] <= 5 for block in first["blocks"])
    assert all(
        left["stop"] + 1 < right["start"]
        for left, right in zip(first["blocks"], first["blocks"][1:])
    )


def test_manifest_has_distinct_reproducible_masks():
    manifest = build_full_sequence_manifest({"00": 101, "10": 121}, masks=3)
    again = build_full_sequence_manifest({"00": 101, "10": 121}, masks=3)
    assert manifest == again
    masks = manifest["sequences"]["00"]["conditions"]
    assert len({tuple(mask["removed_frames"]) for mask in masks}) == 3
    frames = np.arange(101)
    validated = validate_manifest_sequence(manifest, "00", frames)
    assert len(validated) == 3
    assert all(np.array_equal(np.union1d(x["removed_frames"], x["kept_frames"]), frames)
               for x in validated)
