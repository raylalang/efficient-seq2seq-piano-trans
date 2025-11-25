# nohup bash ./scripts/train/train_V6A_MNID_Binary.sh > log/train_V6A_MNID_Binary.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6

CONFIG=experiment_T5_V6_MNID
NOTES="MNID_Binary"

python train.py --config-name="$CONFIG" \
  accelerator=gpu \
  devices=1 \
  model.strict_checkpoint=false \
  model.mnid.type=binary \
  training.notes="$NOTES" \