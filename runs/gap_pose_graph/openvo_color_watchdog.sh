#!/usr/bin/env bash
# Non-resident 30-minute watchdog for full color KITTI depth and evaluation.

set -u

readonly REPO="/home/yangxd/OpenVO"
readonly HELPERS="/home/yangxd/OpenVO-smoke-I8j8Ec"
readonly KITTI="/home/yangxd/ov_ws/datasets/kitti/dataset"
readonly ROOT="${HELPERS}/gap_pose_graph/full_kitti_color_00_10_v1"
readonly SELECTION="${ROOT}/selection.json"
readonly PREPARED="${ROOT}/prepared"
readonly INTRINSICS="${HELPERS}/openvo_repro/priors/kitti_est_intrs.json"
readonly EXPERIMENT="${ROOT}/experiment"
readonly DROPOUT_MANIFEST="${EXPERIMENT}/dropout/dropout_manifest.json"
readonly DROPOUT_BASE_SEED="20271130"
readonly DROPOUT_MANIFEST_SHA256="bf61849cbbdc0f09a3a8ddbd7b3dfc90514fa892c67d3bb339eab48078b86aa3"
readonly PYTHON="/home/yangxd/miniconda3/envs/openvo39/bin/python"
readonly PREP_LOG="${ROOT}/prepare.log"
readonly PIPELINE_LOG="${ROOT}/pipeline.log"
readonly WATCHDOG_LOG="${ROOT}/watchdog.log"
readonly LOCK_FILE="${ROOT}/watchdog.lock"
readonly CRON_MARKER="OPENVO_COLOR_WATCHDOG_V1"

mkdir -p "${ROOT}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    exit 0
fi

log() {
    printf '%s %s\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" "$*" >>"${WATCHDOG_LOG}"
}

cached_depth_count() {
    "${PYTHON}" -c '
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
selection = json.loads(Path(sys.argv[2]).read_text())
print(sum(
    len(list((root / f"{sequence}_full_0/depth_cache").glob("*.png")))
    for sequence in selection["sequences"]
))
' "${PREPARED}" "${SELECTION}"
}

depth_active() {
    pgrep -f '[p]repare_nonoverlap_windows.py.*full_kitti_color_00_10_v1' >/dev/null ||
        pgrep -f '[p]repare_nonoverlap_windows.py.*full_kitti_color_00_01_v1' >/dev/null
}

depth_complete() {
    grep -qs 'Prepared 11 non-overlapping windows' "${PREP_LOG}" &&
        "${PYTHON}" -c '
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
selection = json.loads(Path(sys.argv[2]).read_text())
for sequence, values in selection["sequences"].items():
    expected = values["selected"]["full"]["frames"]
    item = root / f"{sequence}_full_0"
    metadata = json.loads((item / "metadata.json").read_text())
    if metadata.get("source_camera") != "image_2":
        raise SystemExit(1)
    if len(list((item / "depth_cache").glob("*.png"))) != expected:
        raise SystemExit(1)
' "${PREPARED}" "${SELECTION}"
}

pipeline_active() {
    pgrep -f '[r]un_full_color_pipeline.py.*full_kitti_color_00_10_v1' >/dev/null ||
        pgrep -f '[v]alidate_nonoverlap_windows.py.*full_kitti_color_00_10_v1' >/dev/null ||
        pgrep -f '[r]un_cycle_probe.py.*full_kitti_color_00_10_v1' >/dev/null ||
        pgrep -f '[r]un_full_dropout_pipeline.py.*full_kitti_color_00_10_v1' >/dev/null ||
        pgrep -f '[a]nalyze_full_dropout.py.*full_kitti_color_00_10_v1' >/dev/null
}

experiment_complete() {
    test -s "${EXPERIMENT}/clean_kitti_metrics.json" &&
        test -s "${EXPERIMENT}/dropout/dropout_kitti_metrics.json" &&
        test -s "${EXPERIMENT}/dropout/validation/report.json" &&
        test -s "${EXPERIMENT}/dropout/analysis/summary.json" &&
        "${PYTHON}" -c '
import hashlib, json, sys
from pathlib import Path

clean = json.loads(Path(sys.argv[1]).read_text())
validation = json.loads(Path(sys.argv[2]).read_text())
summary = json.loads(Path(sys.argv[3]).read_text())
manifest_path = Path(sys.argv[4])
if len(clean.get("baseline", {}).get("sequences", {})) != 11:
    raise SystemExit(1)
if len(clean.get("scale_consistent", {}).get("sequences", {})) != 11:
    raise SystemExit(1)
if len(validation.get("rows", [])) != 55:
    raise SystemExit(1)
if len(summary.get("protocol", {}).get("sequences", [])) != 11:
    raise SystemExit(1)
if "scale_consistent" not in summary.get("methods", {}):
    raise SystemExit(1)
if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != sys.argv[5]:
    raise SystemExit(1)
' "${EXPERIMENT}/clean_kitti_metrics.json" \
            "${EXPERIMENT}/dropout/validation/report.json" \
            "${EXPERIMENT}/dropout/analysis/summary.json" \
            "${DROPOUT_MANIFEST}" \
            "${DROPOUT_MANIFEST_SHA256}"
}

disable_self() {
    local current cleaned
    current="$(crontab -l 2>/dev/null || true)"
    cleaned="$(printf '%s\n' "${current}" | grep -v "${CRON_MARKER}" || true)"
    if test -n "${cleaned//[[:space:]]/}"; then
        printf '%s\n' "${cleaned}" | crontab -
    else
        crontab -r 2>/dev/null || true
    fi
}

restart_depth() {
    cd "${REPO}" || exit 1
    nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
        "${PYTHON}" runs/gap_pose_graph/prepare_nonoverlap_windows.py \
        --repo "${REPO}" \
        --helpers "${HELPERS}" \
        --kitti-gray "${KITTI}" \
        --color-root "${HELPERS}/priors" \
        --require-color \
        --selection "${SELECTION}" \
        --output "${PREPARED}" \
        --camera-file "${INTRINSICS}" \
        >>"${PREP_LOG}" 2>&1 &
    printf '%s\n' "$!" >"${ROOT}/watchdog_depth_restart_pid.txt"
}

restart_pipeline() {
    cd "${REPO}" || exit 1
    nohup env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
        LD_LIBRARY_PATH=/home/yangxd/miniconda3/envs/openvo39/lib:/usr/local/cuda-11.7/lib64 \
        "${PYTHON}" runs/gap_pose_graph/run_full_color_pipeline.py \
        --repo "${REPO}" \
        --helpers "${HELPERS}" \
        --kitti "${KITTI}" \
        --selection "${SELECTION}" \
        --prepared "${PREPARED}" \
        --intrinsics "${INTRINSICS}" \
        --workdir "${EXPERIMENT}" \
        --base-seed "${DROPOUT_BASE_SEED}" \
        >>"${PIPELINE_LOG}" 2>&1 &
    printf '%s\n' "$!" >"${ROOT}/watchdog_pipeline_restart_pid.txt"
}

if ! depth_complete; then
    if depth_active; then
        completed="$(cached_depth_count 2>/dev/null || printf 'unknown')"
        log "HEALTHY depth active; cached depth files=${completed}/23201."
    else
        log "RESTART depth incomplete and inactive; resuming cached color depth generation."
        restart_depth
    fi
    exit 0
fi

if experiment_complete; then
    log "COMPLETE 11 clean and 55 dropout conditions verified; disabling schedule."
    disable_self
    exit 0
fi

if pipeline_active; then
    clean_edges="$(find "${EXPERIMENT}/clean_validation" -name '*_cycle_edges.npz' -type f 2>/dev/null | wc -l)"
    dropout_edges="$(find "${EXPERIMENT}/dropout/validation" -name '*_cycle_edges.npz' -type f 2>/dev/null | wc -l)"
    log "HEALTHY inference active; clean=${clean_edges}/11 dropout=${dropout_edges}/55."
    exit 0
fi

log "RESTART depth complete and experiment incomplete; resuming cached color evaluation."
restart_pipeline
