set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$root")
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/cuda-11.7/lib64"
mode=normalized
python "$root/normalize_depth.py"
    /usr/bin/time -p python -u "$work/openvo_repro/run_kitti.py" infer --seq 04 --kitti "$work/priors" --priors "$root/$mode" --weight "$repo/model_ep-022.pt" --flow "$repo/kitti.yaml" --out "$root/runs/$mode" >"$root/$mode.log" 2>&1
