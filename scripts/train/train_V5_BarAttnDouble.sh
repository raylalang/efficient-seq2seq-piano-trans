# nohup bash ./scripts/train/train_V5_BarAttnDouble.sh > log/train_V5_BarAttnDouble.log 2>&1 &

export CUDA_VISIBLE_DEVICES=5,6
config=experiment_T5_V5_BeatBarContext

python train.py --config-name=$config\
  accelerator=gpu\
  devices=2\
  model.use_context=true\
  model.context_mode=bar\
  model.context_fuse=attn\
  training.training_steps=100000\
  training.online_testing=false\
  training.notes="BarAttnDoubleContext"\
  data.n_frames=1024\
  data.max_token_length=2048