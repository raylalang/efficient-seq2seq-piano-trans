# nohup bash ./scripts/train/train_V6A_MNID_BCE3.sh > log/train_V6A_MNID_BCE3.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6,7
CONFIG=experiment_T5_V6_MNID
CKPT="runs/Transformer-T5/251007-185013_NoContextDouble/cpt/latest.ckpt"
NOTES="MNID_BCE3"

python train.py --config-name="$CONFIG" \
  accelerator=gpu \
  devices=2 \
  model.checkpoint_path="$CKPT" \
  model.strict_checkpoint=false \
  +model.mnid.type=bce3 \
  +model.mnid.enable_bounds=true \
  +model.mnid.lambda_mnid=0.3 \
  +model.mnid.lambda_boundary=0.5 \
  +model.mnid.lambda_cons=0.1 \
  +model.mnid.lambda_bal=0.05 \
  +model.mnid.lambda_mutex=0.05 \
  training.training_steps=20000 \
  training.online_testing=false \
  training.notes="$NOTES" \