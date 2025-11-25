# nohup bash ./scripts/train/train_V6B_MNID_BIOE.sh > log/train_V6B_MNID_BIOE.log 2>&1 &

export CUDA_VISIBLE_DEVICES=7

CONFIG=experiment_T5_V6_MNID
NOTES="MNID_BIOE"

python train.py --config-name="$CONFIG" \
  accelerator=gpu \
  devices=1 \
  model.strict_checkpoint=false \
  model.mnid.type=bioe \
  training.notes="$NOTES" \