#!/usr/bin/env bash
# Hourly non-resident watchdog for the preregistered TGSC-V2 holdout.

set -u

readonly REPO="/home/yangxd/OpenVO"
readonly HELPERS="/home/yangxd/OpenVO-smoke-I8j8Ec"
readonly KITTI="/home/yangxd/ov_ws/datasets/kitti/dataset"
readonly COLOR_ROOT="${HELPERS}/gap_pose_graph/full_kitti_color_00_10_v1"
readonly ROOT="${HELPERS}/gap_pose_graph/tgsc_v2_holdout_20271201"
readonly SELECTION="${COLOR_ROOT}/selection.json"
readonly PREPARED="${COLOR_ROOT}/prepared"
readonly INTRINSICS="${HELPERS}/openvo_repro/priors/kitti_est_intrs.json"
readonly CLEAN_METRICS="${COLOR_ROOT}/experiment/clean_kitti_metrics.json"
readonly MANIFEST="${ROOT}/dropout_manifest.json"
readonly MANIFEST_SHA256="1c4ab3cd91f6010b1778487c2dd0311c0478595cd37f54d806ce61062e0ee582"
readonly PYTHON="/home/yangxd/miniconda3/envs/openvo39/bin/python"
readonly LOG="${ROOT}/watchdog.log"
readonly PIPELINE_LOG="${ROOT}/pipeline.log"
readonly LOCK="${ROOT}/watchdog.lock"
readonly CRON_MARKER="TGSC_V2_HOLDOUT_WATCHDOG"

mkdir -p "${ROOT}"
exec 9>"${LOCK}"
if ! flock -n 9; then
    exit 0
fi

log() {
    printf '%s %s\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" "$*" >>"${LOG}"
}

active() {
    pgrep -f '[r]un_full_dropout_pipeline.py.*tgsc_v2_holdout_20271201' >/dev/null ||
        pgrep -f '[v]alidate_nonoverlap_windows.py.*tgsc_v2_holdout_20271201' >/dev/null ||
        pgrep -f '[r]un_cycle_probe.py.*tgsc_v2_holdout_20271201' >/dev/null
}

complete() {
    test -s "${ROOT}/dropout_kitti_metrics.json" &&
        test -s "${ROOT}/validation/report.json" &&
        test "$(find "${ROOT}/condition_trajectories" -path '*/tgsc_v2/*.txt' -type f 2>/dev/null | wc -l)" -eq 55 &&
        test "$(sha256sum "${MANIFEST}" | cut -d' ' -f1)" = "${MANIFEST_SHA256}" &&
        "${PYTHON}" -c '
import json, sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text())
report = json.loads(Path(sys.argv[2]).read_text())
tgsc = metrics.get("pooled_over_condition_sequence", {}).get("tgsc_v2", {})
if tgsc.get("condition_sequence_count") != 55:
    raise SystemExit(1)
if len(report.get("rows", [])) != 55:
    raise SystemExit(1)
' "${ROOT}/dropout_kitti_metrics.json" "${ROOT}/validation/report.json"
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

restart() {
    cd "${REPO}" || exit 1
    nohup env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
        LD_LIBRARY_PATH=/home/yangxd/miniconda3/envs/openvo39/lib:/usr/local/cuda-11.7/lib64 \
        "${PYTHON}" runs/gap_pose_graph/run_full_dropout_pipeline.py \
        --repo "${REPO}" \
        --helpers "${HELPERS}" \
        --kitti "${KITTI}" \
        --selection "${SELECTION}" \
        --prepared "${PREPARED}" \
        --intrinsics "${INTRINSICS}" \
        --clean-metrics "${CLEAN_METRICS}" \
        --workdir "${ROOT}" \
        --masks 5 \
        --removed-fraction 0.2 \
        --base-seed 20271201 \
        >>"${PIPELINE_LOG}" 2>&1 &
    printf '%s\n' "$!" >"${ROOT}/pipeline.pid"
}

if complete; then
    log "COMPLETE 55/55 frozen holdout conditions and TGSC metrics verified; disabling schedule."
    disable_self
    exit 0
fi

if active; then
    edges="$(find "${ROOT}/validation" -name '*_cycle_edges.npz' -type f 2>/dev/null | wc -l)"
    trajectories="$(find "${ROOT}/condition_trajectories" -path '*/tgsc_v2/*.txt' -type f 2>/dev/null | wc -l)"
    log "HEALTHY holdout active; edge caches=${edges}/55 trajectories=${trajectories}/55."
    exit 0
fi

edges="$(find "${ROOT}/validation" -name '*_cycle_edges.npz' -type f 2>/dev/null | wc -l)"
log "RESTART holdout inactive and incomplete; resuming from ${edges}/55 cached conditions."
restart
