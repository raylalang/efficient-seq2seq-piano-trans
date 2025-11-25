# nohup bash ./scripts/motif_discovery/export_motif_instances.sh > log/export_motif_instances.log 2>&1 &

export CUDA_VISIBLE_DEVICES=5
MODEL_DIR="runs/Transformer-T5/251122-183114_MNID_BIOE"
CKPT_PATH="$MODEL_DIR/cpt/latest.ckpt"

python export_motif_instances.py \
  --config $MODEL_DIR/experiment_config.yaml \
  --checkpoint $CKPT_PATH \
  --out_dir $MODEL_DIR/motif_instances \
  --splits test \
