CUDA_VISIBLE_DEVICES=0

# Set to 1 to enable FP8 GEMM and optimized VAE inference.
# Please install vLLM from requirements.txt before enabling this option.
FLASHHEAD_LOSSY_ACCEL=1

CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES FLASHHEAD_LOSSY_ACCEL=$FLASHHEAD_LOSSY_ACCEL python generate_video.py \
    --ckpt_dir models/SoulX-FlashHead-1_3B \
    --wav2vec_dir models/wav2vec2-base-960h \
    --model_type pro \
    --cond_image examples/girl.png \
    --audio_path examples/podcast_sichuan_16k.wav \
    --audio_encode_mode stream
