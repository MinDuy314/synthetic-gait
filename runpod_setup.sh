#!/usr/bin/env bash
set -euo pipefail

# RunPod PyTorch Pod Bootstrap & Training Script
# Recommended template: RunPod PyTorch 2.x (CUDA 12.x)

echo "=== GPU Check ==="
nvidia-smi || true
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available())"

echo "=== Installing Training Dependencies ==="
pip install --no-cache-dir -r requirements_train.txt

CONFIG_PATH="${1:-train_config.json}"
echo "=== Starting Training ($CONFIG_PATH) ==="
python train_gait_model.py --config "$CONFIG_PATH"
