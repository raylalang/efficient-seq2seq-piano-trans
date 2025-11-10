# nohup bash ./scripts/eval/eval_ckpt_MAESTRO_V0_MNID_BPSD_ckpt_Double.sh > log/eval_ckpt_MAESTRO_V0_MNID_BPSD_ckpt_Double.log 2>&1 &

export CUDA_VISIBLE_DEVICES=5
MODEL_DIR="runs/Transformer-T5/251101-235034_NoContextMNIDTuningDouble"
CKPT_PATH="$MODEL_DIR/cpt/latest.ckpt"

python evaluate.py \
  --config-path="$MODEL_DIR" \
  --config-name="experiment_config" \
  hydra.job.chdir=false \
  accelerator=gpu devices=1 \
  model.checkpoint_path="$CKPT_PATH" \
  model.enable_mnid=false \
  training.log_dir="$MODEL_DIR/eval" \
  data.dataset_dir="dataset/maestro-v3.0.0" \
  data.dataset_dirs=["dataset/maestro-v3.0.0"]
