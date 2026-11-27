set -eo pipefail
cd "$(dirname "$0")"
python -u run_vo.py >vo.log 2>&1
python "$HOME/OpenVO/src/refine_rotation.py" --poses experiment/M2DGR/OpenVO/model_ep-022/Street_01.txt --images rgb_5hz --intrinsics estimated.json --seq Street_01 --weight 0.5 --output experiment/fused.txt >fusion.log 2>&1
