# nohup bash ./scripts/motif_discovery/train_motif_instance_contrastive.sh > log/train_motif_instance_contrastive.log 2>&1 &

export CUDA_VISIBLE_DEVICES=5
MODEL_DIR="runs/Transformer-T5/251122-183114_MNID_BIOE"
INSTANCE_DIR="$MODEL_DIR/motif_instances"


python train_motif_instance_contrastive.py \
  --emb $INSTANCE_DIR/instances_X.npy \
  --idx $INSTANCE_DIR/instances_idx.npy \
  --meta $INSTANCE_DIR/instances_meta.csv \
  --out_dir $MODEL_DIR/motif_embedding \
  --label_col motif_class_id
