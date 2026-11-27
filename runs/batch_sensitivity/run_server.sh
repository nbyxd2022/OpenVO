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
source_dir="$work/roads_gap_patterns/KITTI_05_600_10/burst"
python -u "$root/run_batch_sweep.py" \
    --seq 05 \
    --source "$source_dir" \
    --truth "$repo/odom-eval/dataset/kitti/gt_poses/05.txt" \
    --intrinsics "$work/openvo_repro/priors/kitti_est_intrs.json" \
    --output "$root/results" \
    --repo "$repo" \
    --helpers "$work" \
    --depth-units-per-meter 256 \
    > "$root/sweep.log" 2>&1
printf '0\n' > "$root/complete.exit"
