# Fine-tuned model

**Download link:** (https://drive.google.com/drive/folders/1-7e7DWooIFoxP2N2LosXQBQ8xIw5Chj0?usp=sharing)

The weights are too large for a normal GitHub file (100 MB limit).

1. Export: `python model/export_model.py <checkpoint folder> model/finetuned`
2. Zip `model/finetuned` and attach it to a GitHub Release (or upload it to Hugging Face).
3. Put the link above.

Use: `python inference.py --model model/finetuned --text "Welcome to our store."`

Licence: CC-BY-NC 4.0 (from the base model, non-commercial use).
