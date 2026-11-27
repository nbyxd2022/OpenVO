set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$root")
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/cuda-11.7/lib64"
export PYTHONPATH="$work/campus/Street_01/prep:$repo/processor/WildCamera:$repo/processor/Metric3D:$repo/processor"
cd "$repo"
python -u "$root/prepare_depth.py" > "$root/prepare.log" 2>&1
python -u "$work/gap_length_sweep/run_sweep.py" \
    --seq 07 \
    --start 700 \
    --blocks 10 \
    --rgb "$work/priors" \
    --depth "$root/priors/depth_est_intrs" \
    --times "$HOME/ov_ws/datasets/kitti/dataset/sequences/07/times.txt" \
    --truth "$repo/odom-eval/dataset/kitti/gt_poses/07.txt" \
    --intrinsics "$work/openvo_repro/priors/kitti_est_intrs.json" \
    --output "$root/results" \
    --repo "$repo" \
    --helpers "$work" \
    --depth-units-per-meter 256 \
    --published-only \
    > "$root/experiment.log" 2>&1
printf '0\n' > "$root/complete.exit"
