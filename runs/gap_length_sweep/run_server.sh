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
for settings in '05 600 10' '07 0 10'; do
    read -r seq start blocks <<< "$settings"
    python -u "$root/run_sweep.py" \
        --seq "$seq" \
        --start "$start" \
        --blocks "$blocks" \
        --rgb "$work/priors" \
        --depth "$work/gap_motion_ablations/priors/depth_est_intrs" \
        --times "$HOME/ov_ws/datasets/kitti/dataset/sequences/$seq/times.txt" \
        --truth "$repo/odom-eval/dataset/kitti/gt_poses/$seq.txt" \
        --intrinsics "$work/openvo_repro/priors/kitti_est_intrs.json" \
        --output "$root/results_validation/$seq" \
        --repo "$repo" \
        --helpers "$work" \
        --depth-units-per-meter 256 \
        > "$root/sweep_${seq}.log" 2>&1
done
printf '0\n' > "$root/complete.exit"
