# nohup bash ./scripts/motif_discovery/mine_motifs_csa_from_mnid_model.sh > log/mine_motifs_csa_from_mnid_model.log 2>&1 &

export CUDA_VISIBLE_DEVICES=4
MODEL_DIR="runs/Transformer-T5/251122-183112_MNID_Binary"

python mine_motifs_csa_from_mnid_model.py \
  --export_root $MODEL_DIR/mnid_export \
  --out_dir $MODEL_DIR/motif_discovery \
  --tau -0.75 \
  --num_workers 5 \