"""Drop the training-only discriminator and save the model for inference.
python model/export_model.py CHECKPOINT_FOLDER model/finetuned"""
import sys
from transformers import AutoTokenizer, VitsModel

src, dst = sys.argv[1], sys.argv[2]
VitsModel.from_pretrained(src).save_pretrained(dst)
AutoTokenizer.from_pretrained(src).save_pretrained(dst)
print("Saved to", dst)
