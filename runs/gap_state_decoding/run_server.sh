set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$root")
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/cuda-11.7/lib64"
cd "$repo"
for settings in '04 0 18' '05 600 10' '07 0 10'; do
    read -r seq start blocks <<< "$settings"
    source_dir="$work/roads_gap_patterns/KITTI_${seq}_${start}_${blocks}/burst"
    output="$root/results/$seq"
    python -u "$root/run_full_independent.py" \
        --seq "$seq" \
        --source "$source_dir" \
        --intrinsics "$work/openvo_repro/priors/kitti_est_intrs.json" \
        --output "$output" \
        --repo "$repo" \
        --helpers "$work" \
        --depth-units-per-meter 256 \
        > "$root/run_${seq}.log" 2>&1
    baseline="$output/KITTI_X/OpenVO/model_ep-022/$seq.txt"
    correction="$output/correction"
    python "$repo/src/refine_gap_translation.py" \
        --poses "$baseline" \
        --timestamps-ns "$source_dir/observed/timestamps_ns.txt" \
        --output-dir "$correction"
    python "$work/gap_motion_ablations/evaluate_motion.py" \
        --baseline "$baseline" \
        --frames "$source_dir/kept_frames.txt" \
        --timestamps "$source_dir/observed/timestamps_ns.txt" \
        --truth "$repo/odom-eval/dataset/kitti/gt_poses/$seq.txt" \
        --output "$correction" \
        > "$root/evaluate_${seq}.log"
done
printf '0\n' > "$root/complete.exit"
