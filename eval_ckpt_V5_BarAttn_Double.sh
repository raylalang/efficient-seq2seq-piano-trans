# nohup bash ./eval_ckpt_V5_BarAttn_Double.sh > eval_ckpt_V5_BarAttn_Double.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6
CKPT_V5=runs/Transformer-T5/251011-154113_BarAttnDoubleContext/cpt/latest.ckpt

python evaluate.py --config-name=experiment_T5_V5_BeatBarContext \
  hydra.job.chdir=false \
  accelerator=gpu devices=1 \
  model.checkpoint_path=$CKPT_V5 \
  data.n_frames=1024 \
  data.max_token_length=2048 \
  training.log_dir="/home/ray/Research/efficient-seq2seq-piano-trans/runs/Transformer-T5/251011-154113_BarAttnDoubleContext/eval"