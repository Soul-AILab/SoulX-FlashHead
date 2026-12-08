import os

# opt in to FP8 GEMM, optimized VAE and fused RMSNorm + RoPE (may slightly affect output quality)
USE_LOSSY_ACCEL = os.environ.get("FLASHHEAD_LOSSY_ACCEL", "0") == "1"
