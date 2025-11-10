# nohup bash ./scripts/eval/eval_ckpt_V5_BarConcat_Double.sh > log/eval_ckpt_V5_BarConcat_Double.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6

MODEL_DIR="runs/Transformer-T5/251013-155507_BarConcatDoubleContext"
CKPT_PATH="$MODEL_DIR/cpt/latest.ckpt"

python evaluate.py \
  --config-path="$MODEL_DIR" \
  --config-name="experiment_config" \
  hydra.job.chdir=false \
  accelerator=gpu devices=1 \
  model.checkpoint_path="$CKPT_PATH" \
  training.log_dir="$MODEL_DIR/eval"
