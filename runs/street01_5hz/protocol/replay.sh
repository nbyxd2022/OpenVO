#!/usr/bin/env bash
set -e -o pipefail
camp=$(cd "$(dirname "$0")" && pwd)
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/cuda-11.7/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$camp/prep:$repo/processor/WildCamera:$repo/processor/Metric3D:$repo/processor"
cd "$repo"
if [[ ${1:-} == --regenerate-priors ]]; then
    python "$camp/prepare_priors.py"
fi
bash "$camp/compare.sh"
python "$camp/evaluate.py"
