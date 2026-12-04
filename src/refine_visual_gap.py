"""Experimental training-free visual residual refinement of a gap bridge.

Four observed frames A, B, C, D: B->C spans the missing frames. Transforms
follow KITTI/OpenVO: T_B_C maps C-camera coordinates into B-camera coordinates.
Landmarks are anchored in B with estimated depth. Depth scale is calibrated
ONLY on the regular A->B step, then frozen while fitting B->C. No ground truth
is accepted by this API. This calibrates to the odometry scale, not true scale.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from .refine_gap_translation import _rotation_matrix


@dataclass(frozen=True)
class VisualGapConfig:
    min_tracks: int = 48
    min_cells: int = 6
    pixel_sigma: float = 1.0
    inlier_px: float = 3.0
    min_inlier_fraction: float = 0.65
    min_parallax_px: float = 1.0
    max_validation_median_px: float = 2.0
    min_validation_gain: float = 0.10
    min_validation_gain_px: float = 0.10
    log_length_prior_sigma: float = 0.15
    rotation_prior_sigma_deg: float = 2.0
    max_length_ratio: float = 1.5
    max_rotation_deg: float = 5.0
    max_depth_scale: float = 2.0
    min_information_singular_value: float = 1.0
    min_information_ratio: float = 0.01
    max_nfev: int = 100

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.min_tracks < 16 or not isinstance(self.min_tracks, int):
            raise ValueError("min_tracks must be an integer >= 16")
        if not isinstance(self.min_cells, int) or self.min_cells > 16:
            raise ValueError("min_cells must be an integer <= 16")
        if not isinstance(self.max_nfev, int):
            raise ValueError("max_nfev must be an integer")
        for key in ("min_inlier_fraction", "min_validation_gain", "min_information_ratio"):
            if getattr(self, key) >= 1:
                raise ValueError(f"{key} must be below one")
        if self.max_length_ratio <= 1 or self.max_depth_scale <= 1:
            raise ValueError("Scale bounds must exceed one")


def _transform(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{name} must be homogeneous")
    rotation = value[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or np.linalg.det(rotation) < 0:
        raise ValueError(f"{name} must contain a proper rotation")
    return value


def project(points, camera):
    homogeneous = points @ camera.T
    # Invalid projections get a fixed residual dimension; acceptance checks
    # cheirality on the same tracks, never drops candidate-specific bad points.
    uv = homogeneous[:, :2] / np.maximum(homogeneous[:, 2:3], 1e-6)
    return uv, points[:, 2] > 0.1


def _cells(points, image_size):
    height, width = image_size
    grid = np.floor(points / [width, height] * 4).astype(int)
    grid = np.clip(grid, 0, 3)
    return len(np.unique(grid[:, 1] * 4 + grid[:, 0]))


def _rotation_spread(points, camera):
    rays = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(camera).T
    xy = rays[:, :2] / rays[:, 2:3]
    return float(np.linalg.eigvalsh(np.cov(xy.T))[0])


def refine_visual_gap(bridge, previous_step, next_step, observations, *, config=None, mode="joint"):
    """Return a corrected B->C transform or an EXACT copy of the input bridge.

    observations: source_uv (B), previous_uv (A), target_uv (C), next_uv (D),
    depth_source_m (B-camera z-depth), K, image_size_hw. Tracks correspond across
    all four frames; images must be undistorted and share the supplied K/size.
    Translation direction stays fixed. Fit log length + right SO(3) residual.
    A deterministic 75/25 track split is used for fit/acceptance. These tracks
    are not a dataset holdout. Parameters are unvalidated research defaults.
    """
    cfg = VisualGapConfig() if config is None else config
    if mode not in ("joint", "rotation_only", "length_only"):
        raise ValueError("mode must be joint, rotation_only or length_only")
    active = np.array({"joint": [0, 1, 2, 3], "rotation_only": [1, 2, 3], "length_only": [0]}[mode])
    bridge = _transform(bridge, "bridge")
    previous_step = _transform(previous_step, "previous_step")
    next_step = _transform(next_step, "next_step")
    diag = {"accepted": False, "reason": "unprocessed", "mode": mode, "config": asdict(cfg)}

    def reject(reason):
        diag["reason"] = reason
        return bridge.copy(), diag

    camera = np.asarray(observations["K"], dtype=float)
    if camera.shape != (3, 3) or not np.isfinite(camera).all() or not np.allclose(camera[2], [0, 0, 1]) or camera[0, 0] <= 0 or camera[1, 1] <= 0 or abs(np.linalg.det(camera)) < 1e-9:
        raise ValueError("K must be a finite nonsingular pinhole camera matrix")
    size = np.asarray(observations["image_size_hw"], dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("image_size_hw must contain positive height and width")
    depth = np.asarray(observations["depth_source_m"], dtype=float)
    if depth.ndim != 1:
        raise ValueError("depth_source_m must be a vector of camera z-depths")
    tracks = {}
    valid = np.isfinite(depth) & (depth > 0.1)
    for key in ("source_uv", "previous_uv", "target_uv", "next_uv"):
        points = np.asarray(observations[key], dtype=float)
        if points.shape != (len(depth), 2):
            raise ValueError(f"{key} must have shape [N,2]")
        valid &= np.isfinite(points).all(axis=1)
        valid &= ((points >= 0) & (points < size[::-1])).all(axis=1)
        tracks[key] = points
    diag["input_tracks"] = len(depth)
    tracks = {key: value[valid] for key, value in tracks.items()}
    depth = depth[valid]
    diag["valid_tracks"] = len(depth)
    if len(depth) < cfg.min_tracks:
        return reject("insufficient_tracks")
    if np.linalg.norm(bridge[:3, 3]) < 1e-6:
        return reject("near_zero_bridge_translation")
    source = tracks["source_uv"]
    split = np.random.default_rng(0).permutation(len(depth))
    val, fit = split[::4], np.delete(split, np.arange(0, len(split), 4))
    diag.update(fit_tracks=len(fit), validation_tracks=len(val))
    for ids in (fit, val):
        if _cells(source[ids], size) < cfg.min_cells or _rotation_spread(source[ids], camera) < 1e-4:
            return reject("poor_spatial_coverage")
    rays = np.column_stack((source, np.ones(len(source)))) @ np.linalg.inv(camera).T
    points = rays * depth[:, None]
    rotation_only, _ = project(rays @ previous_step[:3, :3].T, camera)
    parallax = np.linalg.norm(rotation_only - tracks["previous_uv"], axis=1)
    diag["calibration_parallax_px"] = float(np.median(parallax))
    if diag["calibration_parallax_px"] < cfg.min_parallax_px:
        return reject("low_calibration_parallax")

    def previous_pixels(log_scale):
        return project(np.exp(log_scale) * points @ previous_step[:3, :3].T + previous_step[:3, 3], camera)

    scale_bound = np.log(cfg.max_depth_scale)
    calibration = least_squares(
        lambda x: (previous_pixels(x[0])[0][fit] - tracks["previous_uv"][fit]).ravel() / cfg.pixel_sigma,
        np.zeros(1), bounds=(-scale_bound, scale_bound), loss="soft_l1", max_nfev=cfg.max_nfev,
    )
    diag["depth_scale"] = float(np.exp(calibration.x[0]))
    if not calibration.success or abs(calibration.x[0]) > 0.98 * scale_bound:
        return reject("depth_calibration_failed")
    prev_pixels, prev_valid = previous_pixels(calibration.x[0])
    prev_error = np.linalg.norm(prev_pixels - tracks["previous_uv"], axis=1)
    diag["calibration_validation_px"] = float(np.median(prev_error[val]))
    if not prev_valid.all() or diag["calibration_validation_px"] > cfg.max_validation_median_px or np.mean(prev_error[val] < cfg.inlier_px) < cfg.min_inlier_fraction:
        return reject("inconsistent_depth_or_regular_motion")
    # Calibration outliers are removed using A/B only, before C/D optimization.
    fit = fit[prev_error[fit] < cfg.inlier_px]
    val = val[prev_error[val] < cfg.inlier_px]
    if len(fit) < 24 or len(val) < 8:
        return reject("insufficient_calibrated_tracks")
    for ids in (fit, val):
        if _cells(source[ids], size) < cfg.min_cells:
            return reject("poor_calibrated_coverage")
    points *= diag["depth_scale"]

    def transform(x):
        output = bridge.copy()
        output[:3, 3] *= np.exp(x[0])
        output[:3, :3] = bridge[:3, :3] @ _rotation_matrix(x[1:])
        return output

    def visual(x):
        t = transform(x)
        in_c = (points - t[:3, 3]) @ t[:3, :3]
        in_d = (in_c - next_step[:3, 3]) @ next_step[:3, :3]
        c, good_c = project(in_c, camera)
        d, good_d = project(in_d, camera)
        errors = np.column_stack((c - tracks["target_uv"], d - tracks["next_uv"]))
        return errors, good_c & good_d

    sigmas = np.array([cfg.log_length_prior_sigma] + [np.radians(cfg.rotation_prior_sigma_deg)] * 3)
    bounds = np.array([np.log(cfg.max_length_ratio)] + [np.radians(cfg.max_rotation_deg)] * 3)

    def residual(x):
        errors, _ = visual(x)
        # soft_l1 on pixels, but leave the Gaussian prior quadratic. Transform
        # the pixel residual explicitly so the optimizer's loss stays linear.
        z = errors[fit].ravel() / cfg.pixel_sigma
        robust = z * np.sqrt(2 / (np.hypot(1, z) + 1))
        return np.concatenate((robust, x / sigmas))

    def expand(parameters):
        full = np.zeros(4)
        full[active] = parameters
        return full

    solution = least_squares(lambda parameters: residual(expand(parameters)), np.zeros(len(active)),
                             bounds=(-bounds[active], bounds[active]), max_nfev=cfg.max_nfev)
    x = expand(solution.x)
    diag.update(length_ratio=float(np.exp(x[0])), rotation_correction_deg=float(np.degrees(np.linalg.norm(x[1:]))), nfev=int(solution.nfev))
    if not solution.success:
        return reject("optimizer_failed")
    if np.any(np.abs(x) > 0.98 * bounds) or diag["rotation_correction_deg"] > cfg.max_rotation_deg:
        return reject("correction_outside_trust_region")
    initial, _ = visual(np.zeros(4))
    final, positive = visual(x)
    if not positive[np.r_[fit, val]].all():
        return reject("cheirality_failure")
    initial_error = np.linalg.norm(initial.reshape(-1, 2, 2), axis=2)
    final_error = np.linalg.norm(final.reshape(-1, 2, 2), axis=2)
    before, after = np.median(initial_error[val], axis=0), np.median(final_error[val], axis=0)
    diag.update(validation_before_px=before.tolist(), validation_after_px=after.tolist(), validation_inlier_fraction=float(np.mean(np.max(final_error[val], axis=1) < cfg.inlier_px)))
    required = np.maximum(cfg.min_validation_gain_px, cfg.min_validation_gain * before)
    if np.any(before - after < required) or np.any(after > cfg.max_validation_median_px) or diag["validation_inlier_fraction"] < cfg.min_inlier_fraction:
        return reject("no_independent_visual_gain")
    inliers = fit[np.max(final_error[fit], axis=1) < cfg.inlier_px]
    if len(inliers) < 24 or _cells(source[inliers], size) < cfg.min_cells:
        return reject("insufficient_final_inliers")
    # Evidence must be observable from visual residuals alone, not the prior.
    columns = []
    for j in active:
        delta = np.zeros(4)
        delta[j] = 1e-5
        derivative = (visual(x + delta)[0] - visual(x - delta)[0]) / 2e-5
        columns.append(derivative[inliers].ravel() * sigmas[j] / cfg.pixel_sigma)
    singular = np.linalg.svd(np.column_stack(columns), compute_uv=False)
    diag["visual_information_singular_values"] = singular.tolist()
    if singular[-1] < cfg.min_information_singular_value or singular[-1] / singular[0] < cfg.min_information_ratio:
        return reject("unobservable_visual_update")
    diag.update(accepted=True, reason="accepted")
    return transform(x), diag


def refine_visual_trajectory(poses, timestamps_s, nominal_period, observations_by_gap, *, config=None, mode="joint"):
    """Apply residuals to an ALREADY bridged trajectory, preserving normal steps.

    The caller may supply simple SE(3) or full V2 output. Every unsupported gap
    is explicitly reported. Missing observations never trigger synthetic data.
    """
    if mode not in ("joint", "rotation_only", "length_only"):
        raise ValueError("mode must be joint, rotation_only or length_only")
    poses = np.asarray(poses, dtype=float)
    times = np.asarray(timestamps_s, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2:
        raise ValueError("poses must have shape [N,4,4], N >= 2")
    for pose in poses:
        _transform(pose, "pose")
    if times.shape != (len(poses),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite, aligned and increasing")
    if not np.isfinite(nominal_period) or nominal_period <= 0:
        raise ValueError("nominal_period must be positive")
    intervals = np.diff(times)
    steps = np.linalg.solve(poses[:-1], poses[1:])
    refined = steps.copy()
    rows = []
    for i in np.flatnonzero(intervals >= 1.5 * nominal_period):
        if i == 0 or i + 1 == len(steps) or max(intervals[i - 1], intervals[i + 1]) > 1.5 * nominal_period:
            diag = {"accepted": False, "reason": "unsupported_neighboring_intervals"}
        elif int(i) not in observations_by_gap:
            diag = {"accepted": False, "reason": "missing_observations"}
        else:
            refined[i], diag = refine_visual_gap(steps[i], steps[i - 1], steps[i + 1], observations_by_gap[int(i)], config=config, mode=mode)
        rows.append({"gap_index": int(i), **diag})
    if not any(row["accepted"] for row in rows):
        return poses.copy(), rows
    output = [poses[0].copy()]
    for step in refined:
        output.append(output[-1] @ step)
    return np.asarray(output), rows
