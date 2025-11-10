# nohup bash ./scripts/eval/eval_ckpt_BPSD_V0_Double.sh > log/eval_ckpt_BPSD_V0_Double.log 2>&1 &

export CUDA_VISIBLE_DEVICES=7
MODEL_DIR="runs/Transformer-T5/251007-185013_NoContextDouble"
CKPT_PATH="$MODEL_DIR/cpt/latest.ckpt"

python evaluate.py \
  --config-path="$MODEL_DIR" \
  --config-name="experiment_config" \
  hydra.job.chdir=false \
  accelerator=gpu devices=1 \
  model.checkpoint_path="$CKPT_PATH" \
  training.log_dir="$MODEL_DIR/eval" \
  data.dataset_dir="dataset/BPSD" \
  data.dataset_dirs=["dataset/BPSD"]
