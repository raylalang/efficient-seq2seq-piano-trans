# nohup bash ./scripts/train/train_V5_BeatConcatDouble.sh > log/train_V5_BeatConcatDouble.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6,7
config=experiment_T5_V5_BeatBarContext

python train.py --config-name=$config\
  accelerator=gpu\
  devices=2\
  model.use_context=true\
  model.context_mode=beat\
  model.context_fuse=concat\
  training.training_steps=100000\
  training.online_testing=false\
  training.notes="BeatConcatDoubleContext"\
  data.n_frames=1024\
  data.max_token_length=2048