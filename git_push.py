#!/usr/bin/env python3
"""
git_push.py - 변경사항 커밋 & 푸시
"""
import subprocess
import sys
import os

repo = r"C:\Foundry\Griptape\griptape-local-gpu-nodes"
os.chdir(repo)

cmds = [
    ["git", "add", "-A"],
    ["git", "commit", "-m",
     "feat: Add Real-ESRGAN image upscaler (torch only, no basicsr/realesrgan)\n\n"
     "- model_server/server.py: Add /upscale endpoint\n"
     "  - RRDBNet architecture implemented in pure torch (no external deps)\n"
     "  - Tile inference with tile_pad=32 to prevent seam artifacts\n"
     "  - pixel_unshuffle preprocessing for RealESRGAN_x2plus (num_in_ch=12)\n"
     "  - Auto-download model weights from GitHub releases on first use\n"
     "  - fp16 inference on GPU, auto-unload after 5min idle\n"
     "  - Models: x4plus, x4plus_anime_6B, x2plus\n"
     "- nodes/image_upscaler.py: New ImageUpscaler node\n"
     "  - Scale dropdown (2x / 4x) instead of tile_size parameter\n"
     "  - Auto model/scale mismatch correction\n"
     "- griptape-nodes-library-model-server.json: Register ImageUpscaler\n"
     "- README.md: Update with upscaler docs and changelog v1.3"
    ],
    ["git", "push", "origin", "main"],
]

for cmd in cmds:
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"STDERR: {result.stderr}")
        sys.exit(result.returncode)

print("\n✅ Push complete!")
