# nohup bash ./scripts/eval/evaluate_V6A_MNID_Binary.sh > log/evaluate_V6A_MNID_Binary.log 2>&1 &

export CUDA_VISIBLE_DEVICES=4
MODEL_DIR="runs/Transformer-T5/251122-183112_MNID_Binary"
CKPT_PATH="$MODEL_DIR/cpt/latest.ckpt"

python evaluate.py \
  --config-path="$MODEL_DIR" \
  --config-name="experiment_config" \
  hydra.job.chdir=false \
  accelerator=gpu devices=1 \
  model.checkpoint_path="$CKPT_PATH" \
  training.log_dir="$MODEL_DIR/eval"