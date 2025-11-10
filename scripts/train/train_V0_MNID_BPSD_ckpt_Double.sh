# nohup bash ./scripts/train/train_V0_MNID_BPSD_ckpt_Double.sh > log/train_V0_MNID_BPSD_ckpt_Double.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6,7
config=experiment_T5_V0
CKPT="runs/Transformer-T5/251007-185013_NoContextDouble/cpt/latest.ckpt"
NOTES="NoContextMNIDTuningDouble"

python train.py --config-name="$config" \
  accelerator=gpu \
  devices=2 \
  +model.context_mode=null \
  +model.context_fuse=null \
  +model.enable_mnid=true \
  model.checkpoint_path="$CKPT" \
  model.strict_checkpoint=false \
  training.training_steps=20000 \
  training.online_testing=false \
  +training.lambda_mnid=0.3 \
  +training.mnid_lr_multiplier=4.0 \
  training.notes="$NOTES" \
  data.n_frames=1024 \
  data.max_token_length=2048 \
  data.dataset_dir="dataset/BPSD" \
  data.dataset_dirs=["dataset/BPSD"]
