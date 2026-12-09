#!/bin/bash
# Run from the repository root on a Colab T4 GPU: bash training/train_colab.sh
set -e
ROOT=$(pwd)
git clone https://github.com/ylacombe/finetune-hf-vits.git
cd finetune-hf-vits
git checkout 6f3f51f4d667f5c3eef89484d151ffd39d2c2b89
pip install -q -r requirements.txt "transformers==4.46.3" "datasets[audio]==2.21.0" "accelerate==1.1.1"
cd monotonic_align && mkdir -p monotonic_align && python setup.py build_ext --inplace && cd ..
python "$ROOT/training/prepare_data.py" data/train
accelerate launch run_vits_finetuning.py "$ROOT/training/train_config.json"
