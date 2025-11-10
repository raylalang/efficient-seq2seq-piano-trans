# nohup bash ./scripts/train/train_V0_Double.sh > log/train_V0_Double.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6,7
config=experiment_T5_V0

python train.py --config-name=$config\
  accelerator=gpu\
  devices=2\
  +model.context_mode=null\
  +model.context_fuse=null\
  training.training_steps=100000\
  training.online_testing=false\
  training.notes="NoContextDouble"\
  data.n_frames=1024\
  data.max_token_length=2048

