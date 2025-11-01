# nohup bash ./train_V5_BeatBarGatedDouble.sh > train_V5_BeatBarGatedDouble.log 2>&1 &

export CUDA_VISIBLE_DEVICES=6,7
config=experiment_T5_V5_BeatBarContext

python train.py --config-name=$config\
  accelerator=gpu\
  devices=2\
  model.use_context=true\
  model.context_mode=beat_bar\
  model.context_fuse=gated\
  +model.rhythm_gate.phase_embed_dim=32\
  +model.rhythm_gate.num_phase_bins=32\
  +model.rhythm_gate.max_alpha=0.8\
  training.training_steps=100000\
  training.online_testing=false\
  training.notes="BeatBarGatedDoubleContext"\
  data.n_frames=1024\
  data.max_token_length=2048