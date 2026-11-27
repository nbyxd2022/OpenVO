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
python -u "$root/run_experiment.py" \
    --work "$work" \
    --repo "$repo" \
    --intrinsics "$work/openvo_repro/priors/kitti_est_intrs.json" \
    --output "$root/results" \
    --depth-units-per-meter 256 \
    > "$root/experiment.log" 2>&1
printf '0\n' > "$root/complete.exit"
