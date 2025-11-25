# nohup bash ./scripts/motif_discovery/eval_motif_instance_contrastive.sh > log/eval_motif_instance_contrastive.log 2>&1 &

export CUDA_VISIBLE_DEVICES=5
MODEL_DIR="runs/Transformer-T5/251122-183114_MNID_BIOE"

python eval_motif_instance_contrastive.py \
  --emb $MODEL_DIR/motif_instances/test_instances_X.npy \
  --idx $MODEL_DIR/motif_instances/test_instances_idx.npy \
  --meta $MODEL_DIR/motif_instances/test_instances_meta.csv \
  --ckpt $MODEL_DIR/motif_embedding/motif_embedding.pt \
  --k_candidates 100 \
  --n_queries 1000

