set -euo pipefail

ROOT="dataset/Beethoven_Piano_Sonata_Dataset_v2"
BPSMOTIF="dataset/Beethoven_motif/csv_label"
OUTDIR="dataset/Beethoven_motif/out"

declare -A MAP
MAP[Op002No1-01]="${BPSMOTIF}/01-1.csv"
MAP[Op002No2-01]="${BPSMOTIF}/02-1.csv"
MAP[Op002No3-01]="${BPSMOTIF}/03-1.csv"
MAP[Op007-01]="${BPSMOTIF}/04-1.csv"
MAP[Op010No1-01]="${BPSMOTIF}/05-1.csv"
MAP[Op010No2-01]="${BPSMOTIF}/06-1.csv"
MAP[Op010No3-01]="${BPSMOTIF}/07-1.csv"
MAP[Op013-01]="${BPSMOTIF}/08-1.csv"
MAP[Op014No1-01]="${BPSMOTIF}/09-1.csv"
MAP[Op014No2-01]="${BPSMOTIF}/10-1.csv"
MAP[Op022-01]="${BPSMOTIF}/11-1.csv"
MAP[Op026-01]="${BPSMOTIF}/12-1.csv"
MAP[Op027No1-01]="${BPSMOTIF}/13-1.csv"
MAP[Op027No2-01]="${BPSMOTIF}/14-1.csv"
MAP[Op028-01]="${BPSMOTIF}/15-1.csv"
MAP[Op031No1-01]="${BPSMOTIF}/16-1.csv"
MAP[Op031No2-01]="${BPSMOTIF}/17-1.csv"
MAP[Op031No3-01]="${BPSMOTIF}/18-1.csv"
MAP[Op049No1-01]="${BPSMOTIF}/19-1.csv"
MAP[Op049No2-01]="${BPSMOTIF}/20-1.csv"
MAP[Op053-01]="${BPSMOTIF}/21-1.csv"
MAP[Op054-01]="${BPSMOTIF}/22-1.csv"
MAP[Op057-01]="${BPSMOTIF}/23-1.csv"
MAP[Op078-01]="${BPSMOTIF}/24-1.csv"
MAP[Op079-01]="${BPSMOTIF}/25-1.csv"
MAP[Op081a-01]="${BPSMOTIF}/26-1.csv"
MAP[Op090-01]="${BPSMOTIF}/27-1.csv"
MAP[Op101-01]="${BPSMOTIF}/28-1.csv"
MAP[Op106-01]="${BPSMOTIF}/29-1.csv"
MAP[Op109-01]="${BPSMOTIF}/30-1.csv"
MAP[Op110-01]="${BPSMOTIF}/31-1.csv"
MAP[Op111-01]="${BPSMOTIF}/32-1.csv"

PERFS=("AS35" "FG58" "FJ62" "WK64")

mkdir -p "${OUTDIR}"

for WORK in \
  Op002No1-01 Op002No2-01 Op002No3-01 Op007-01 Op010No1-01 Op010No2-01 Op010No3-01 \
  Op013-01 Op014No1-01 Op014No2-01 Op022-01 Op026-01 Op027No1-01 Op027No2-01 \
  Op028-01 Op031No1-01 Op031No2-01 Op031No3-01 Op049No1-01 Op049No2-01 \
  Op053-01 Op054-01 Op057-01 Op078-01 Op079-01 Op081a-01 Op090-01 \
  Op101-01 Op106-01 Op109-01 Op110-01 Op111-01
do
  python project_motifs.py \
    --root "${ROOT}" \
    --work "${WORK}" \
    --performances "${PERFS[@]}" \
    --motif_csv "${MAP[${WORK}]}" \
    --outdir "${OUTDIR}"
done
