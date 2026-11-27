set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/cuda-11.7/lib64"
export PYTHONPATH="$root/../Street_01/prep:$repo/processor/WildCamera:$repo/processor/Metric3D:$repo/processor"
if [[ ${1:-} == --preprocess ]]; then
    cd "$root"
    mkdir -p rgb sequences
    if [[ ! -s image_ns.txt ]]; then
        PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages LD_LIBRARY_PATH=/opt/ros/noetic/lib /usr/bin/python3 extract.py
    fi
    cd "$repo"
    python -u "$root/prepare_priors.py"
fi
cd "$root"
python -u run_vo.py
python "$repo/src/refine_translation.py" --poses experiment/M2DGR/OpenVO/model_ep-022/Street_02.txt --images rgb_5hz --depths depth_5hz --intrinsics estimated.json --seq Street_02 --output-dir experiment/translation
python experiment/translation/evaluate_translation.py
