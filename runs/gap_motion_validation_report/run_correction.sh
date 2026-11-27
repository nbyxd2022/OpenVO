set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$root")
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export OPENBLAS_NUM_THREADS=1
for settings in '04 0 18' '05 600 10' '07 0 10'; do
    read -r seq start blocks <<< "$settings"
    if [[ $# -gt 0 && "$1" != "$seq" ]]; then continue; fi
    for mode in burst scattered; do
        data="$work/roads_gap_patterns/KITTI_${seq}_${start}_$blocks/$mode"
        observed="$data/observed"
        baseline="$observed/KITTI_X/OpenVO/model_ep-022/$seq.txt"
        gt="$repo/odom-eval/dataset/kitti/gt_poses/$seq.txt"
        output="$root/${seq}_$mode"
        python "$repo/src/refine_gap_translation.py" --poses "$baseline" --timestamps-ns "$observed/timestamps_ns.txt" --output-dir "$output"
        python "$root/evaluate_motion.py" --baseline "$baseline" --frames "$data/kept_frames.txt" --timestamps "$observed/timestamps_ns.txt" --truth "$gt" --output "$output"
    done
done
