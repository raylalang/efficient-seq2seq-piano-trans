# nohup bash ./scripts/motif_discovery/export_mnid_from_model.sh > log/export_mnid_from_model.log 2>&1 &

export CUDA_VISIBLE_DEVICES=4
MODEL_DIR="runs/Transformer-T5/251122-183112_MNID_Binary"
CKPT_PATH="$MODEL_DIR/cpt/latest.ckpt"
    
python export_mnid_from_model.py \
  --config-path="$MODEL_DIR" \
  --config-name="experiment_config" \
  model.checkpoint_path=$CKPT_PATH