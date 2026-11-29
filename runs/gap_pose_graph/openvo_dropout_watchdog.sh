#!/usr/bin/env bash
# Hourly, non-resident watchdog for the frozen full-KITTI dropout experiment.

set -u

readonly REPO="/home/yangxd/OpenVO"
readonly HELPERS="/home/yangxd/OpenVO-smoke-I8j8Ec"
readonly KITTI="/home/yangxd/ov_ws/datasets/kitti/dataset"
readonly SELECTION="${HELPERS}/gap_pose_graph/full_kitti_00_10/selection.json"
readonly PREPARED="${HELPERS}/gap_pose_graph/full_kitti_00_10/prepared"
readonly INTRINSICS="${HELPERS}/openvo_repro/priors/kitti_est_intrs.json"
readonly CLEAN_METRICS="${HELPERS}/gap_pose_graph/full_kitti_00_10/kitti_metrics.json"
readonly WORK="${HELPERS}/gap_pose_graph/full_kitti_dropout_v1"
readonly PYTHON="/home/yangxd/miniconda3/envs/openvo39/bin/python"
readonly PIPELINE_LOG="${WORK}/pipeline.log"
readonly WATCHDOG_LOG="${WORK}/watchdog.log"
readonly LOCK_FILE="${WORK}/watchdog.lock"
readonly CRON_MARKER="OPENVO_DROPOUT_WATCHDOG_V1"
readonly MIN_FREE_MIB=8500

mkdir -p "${WORK}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    exit 0
fi

log() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" >>"${WATCHDOG_LOG}"
}

pipeline_active() {
    pgrep -f '[r]un_full_dropout_pipeline.py.*full_kitti_dropout_v1' >/dev/null ||
        pgrep -f '[v]alidate_nonoverlap_windows.py.*full_kitti_dropout_v1' >/dev/null ||
        pgrep -f '[r]un_cycle_probe.py.*full_kitti_dropout_v1' >/dev/null
}

experiment_complete() {
    test -s "${WORK}/dropout_kitti_metrics.json" &&
        test -s "${WORK}/full_kitti_report.md" &&
        test -s "${WORK}/validation/report.json" &&
        "${PYTHON}" -c \
            'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if len(r.get("rows", [])) == 55 else 1)' \
            "${WORK}/validation/report.json"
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

oom_observed() {
    grep -qsE 'CUDA out of memory|OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED' \
        "${PIPELINE_LOG}" 2>/dev/null ||
        find "${WORK}/validation" -name run.log -type f -exec \
            grep -lE 'CUDA out of memory|OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED' {} + \
            2>/dev/null | grep -q .
}

if experiment_complete; then
    log "COMPLETE: 55 conditions and final reports verified; disabling hourly schedule."
    disable_self
    exit 0
fi

if pipeline_active; then
    completed="$(find "${WORK}/validation" -name '*_cycle_edges.npz' -type f 2>/dev/null | wc -l)"
    log "HEALTHY: pipeline active; completed edge caches=${completed}/55."
    exit 0
fi

if ! oom_observed; then
    log "STOPPED: experiment incomplete and inactive, but no OOM signature was found; manual review required."
    exit 0
fi

free_mib="$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
if ! [[ "${free_mib}" =~ ^[0-9]+$ ]]; then
    log "WAIT: OOM observed, but GPU free memory could not be read."
    exit 0
fi
if (( free_mib < MIN_FREE_MIB )); then
    log "WAIT: OOM observed; GPU 0 has ${free_mib} MiB free, below ${MIN_FREE_MIB} MiB restart threshold."
    exit 0
fi

log "RESTART: OOM observed and GPU 0 has ${free_mib} MiB free; resuming cached pipeline."
cd "${REPO}" || exit 1
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    "${PYTHON}" runs/gap_pose_graph/run_full_dropout_pipeline.py \
    --repo "${REPO}" \
    --helpers "${HELPERS}" \
    --kitti "${KITTI}" \
    --selection "${SELECTION}" \
    --prepared "${PREPARED}" \
    --intrinsics "${INTRINSICS}" \
    --clean-metrics "${CLEAN_METRICS}" \
    --workdir "${WORK}" \
    --masks 5 \
    --removed-fraction 0.2 \
    --base-seed 20270201 \
    >>"${PIPELINE_LOG}" 2>&1 &
printf '%s\n' "$!" >"${WORK}/watchdog_last_restart_pid.txt"
