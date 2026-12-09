# Multilingual Storefront TTS (Option 3): Indian English

Simpo.ai Campus Hiring 2026. Fine-tuning a VITS text-to-speech model on one Indian English speaker.

## Results (mean opinion score, 1 to 5; 3 listeners, 3 texts, 6 clips)

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Naturalness | 4.33 | 4.67 |
| Clarity | 5.00 | 5.00 |

Naturalness was 0.34 higher for the fine-tuned model; clarity was equal. This is a very small test, so it does not prove a reliable improvement.

## Contents

| Path | What it holds |
|---|---|
| `inference.py` | Text to `.wav` |
| `training/` | Data preparation, settings, training script |
| `model/` | Model access and export |
| `audio_samples/` | Base and fine-tuned clips |
| `evaluation/` | Texts, individual ratings, averages, check script |
| `report/` | Two-page report |

## Run

```bash
pip install -r requirements.txt
python inference.py --model model/finetuned --text "All shirts are 20% off." --out sale.wav
python inference.py --model facebook/mms-tts-eng --text "All shirts are 20% off." --out base.wav
python evaluation/calculate_mos.py
```

Download the fine-tuned model first: see `model/README.md`.

## Research & Experimentation Log

### GPU and libraries
Google Colab, Tesla T4 (15 GB). Python 3.13, PyTorch 2.14.1+cu130, transformers 4.46.3, datasets 2.21.0, accelerate 1.1.1.

### Dataset
- [CMU ARCTIC](http://www.festvox.org/cmu_arctic/), speaker `ksp` (male, Indian English), 16 kHz.
- Downloaded from the Hugging Face mirror [MikhailT/cmu-arctic](https://huggingface.co/datasets/MikhailT/cmu-arctic).
- Licence: BSD-style (original). The mirror is tagged MIT.
- Used 227 clips, 12.52 minutes, 2 to 10 seconds each, random seed 42.

### Model choice
[facebook/mms-tts-eng](https://huggingface.co/facebook/mms-tts-eng): VITS, 16 kHz like the data, CC-BY-NC 4.0. Training started from `ylacombe/mms-tts-eng-train` using [finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) (commit `6f3f51f`).

### Weights updated
The training script freezes nothing: text encoder, posterior encoder, flow, duration predictor and decoder are updated. The discriminator is also trained but is not needed for inference.

### Training settings
Batch 16, learning rate 2e-5, seed 456. Full values: `training/train_config.json`.
Epochs, steps and training time of the final run: Final training run: 1 epoch, 15 optimization steps, approximately 17 seconds. Batch size 16. Training completed successfully and saved the model weights and configuration.
(`train_config.json` holds the 1-epoch test value; change it to the final run's value.)

### Failed runs
1. The Festvox download ran at about 41 KB/s. Switched to the Hugging Face mirror.
2. The first training test stopped during audio filtering with 2 preprocessing workers (repeated `BufferError`). Planned fix: single process.
3. The training script initially failed with `KeyError: 'speaker_id'` because the batch did not contain that field. Fixed it by changing `batch["speaker_id"]` to `batch.get("speaker_id")`. Training then completed successfully in 15 steps.


### Evaluation
3 listeners rated naturalness and clarity from 1 to 5 on 3 texts (6 clips).
Blind setup (hidden names, random order, similar loudness): Model names were hidden using anonymous clip IDs (Clip_01 to Clip_06). The six clips were shuffled, and audio loudness was normalised to approximately the same level. Three different listeners independently rated all six clips.

### AI assistance and my decision
- AI (Claude) helped choose the dataset and model, wrote the code and settings, helped with errors, and drafted this README and the report.
- One important decision I made myself: I chose to use the English MMS VITS checkpoint and fine-tune it on the selected CMU ARCTIC speaker data. I also decided to compare both models using identical storefront announcements to make the evaluation fair.
