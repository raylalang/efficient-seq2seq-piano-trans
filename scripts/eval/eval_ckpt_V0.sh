# nohup bash ./scripts/eval/eval_ckpt_V0.sh > log/eval_ckpt_V0.log 2>&1 &

export CUDA_VISIBLE_DEVICES=5
CKPT_V0=runs/Transformer-T5/251006-115142_NoContext/cpt/latest.ckpt

python evaluate.py --config-name=experiment_T5_V0 \
  accelerator=gpu devices=1 \
  model.checkpoint_path=$CKPT_V0 \
  training.log_dir="/home/ray/Research/efficient-seq2seq-piano-trans/runs/Transformer-T5/251006-115142_NoContext/eval"