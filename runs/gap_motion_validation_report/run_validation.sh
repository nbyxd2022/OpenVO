set -eo pipefail
trial=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$trial")
repo="$HOME/OpenVO"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate openvo39
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/cuda-11.7/lib64"
export PYTHONPATH="$work/campus/Street_01/prep:$repo/processor/WildCamera:$repo/processor/Metric3D:$repo/processor"
cd "$repo"
python -u "$trial/prepare_windows.py" > "$trial/prepare.log" 2>&1
printf '0\n' > "$trial/prepare.exit"
for row in '05 600' '07 0'; do
  read -r seq start <<< "$row"
  python -u "$work/roads_gap_patterns/run_patterns.py" --seq "$seq" --start "$start" --blocks 10 --data "$work/priors" --priors "$trial/priors" --times "$HOME/ov_ws/datasets/kitti/dataset/sequences/$seq/times.txt" --gt "$repo/odom-eval/dataset/kitti/gt_poses/$seq.txt" --depth-units-per-meter 256 > "$trial/run$seq.log" 2>&1
done
