#!/usr/bin/env bash
# nohup bash ./mine_motifs_csa.sh > log/mine_motifs_csa.log 2>&1 &
# nohup bash ./mine_motifs_csa.sh > log/mine_motifs_csa_melody.log 2>&1 &
set -euo pipefail

# Keep NumPy/BLAS single-threaded inside each worker
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

MIDI_DIR="dataset/maestro-v3.0.0"
MIDI_LIST="dataset/maestro-v3.0.0/subset_all.tsv"
OUT_DIR="dataset/maestro-v3.0.0/csa"
# OUT="dataset/maestro-v3.0.0/csa_melody"
WORKERS=16

python -u motif_discovery/mine_motifs_csa.py \
  --midi_dir "${MIDI_DIR}" \
  --midi_list "${MIDI_LIST}" \
  --out_dir "${OUT_DIR}" \
  --variant all \
  --horizontalTolerance 0 \
  --verticalTolerance 1 \
  --adjacentTolerance 2 12 \
  --min_notes 4 \
  --min_cardinality 0.5 \
  --n_context 12 \
  --workers ${WORKERS} \
  --cache_notes \
  --fast_io \
  --chunksize 32
