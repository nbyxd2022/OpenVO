set -eo pipefail
cd "$(dirname "$0")/.."
seq=$1
poses="$HOME/OpenVO/results/KITTI_X/openvo_nusc_gt/model_ep-022/$seq.txt"
if [ "$seq" = 04 ]; then
    poses=runs/04_271frames_encoder16/KITTI_X/OpenVO/model_ep-022/04.txt
fi
python "$HOME/OpenVO/src/refine_rotation.py" --seq "$seq" --images "priors/sequences/$seq/image_2" --intrinsics openvo_repro/priors/kitti_est_intrs.json --poses "$poses" --weight "$2" --output "regional_trial/mean_weight/$seq.txt"
