# nohup bash ./scripts/train/train_V6B_MNID_BIOE.sh > log/train_V6B_MNID_BIOE.log 2>&1 &

export CUDA_VISIBLE_DEVICES=4,5
CONFIG=experiment_T5_V6_MNID
CKPT="runs/Transformer-T5/251007-185013_NoContextDouble/cpt/latest.ckpt"
NOTES="MNID_BIOE"

python train.py --config-name="$CONFIG" \
  accelerator=gpu \
  devices=2 \
  model.checkpoint_path="$CKPT" \
  model.strict_checkpoint=false \
  +model.mnid.type=bioe \
  +model.mnid.enable_bounds=false \
  +model.mnid.class_weights=[4.0,2.0,1.0,4.0] \
  +model.mnid.ignore_index=255 \
  training.training_steps=20000 \
  training.online_testing=false \
  training.notes="$NOTES" \