"""Turn text into a .wav file.
python inference.py --text "Shop closes at 9." --model path/or/repo --out out.wav
Use --model facebook/mms-tts-eng for the original (base) voice."""
import argparse, re
from num2words import num2words


def clean_text(text):
    """The tokenizer has no digits or symbols, so write them as words."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(?:₹|Rs\.?)\s*(\d+(?:\.\d+)?)", r"\1 rupees", text)
    text = text.replace("%", " percent")
    text = re.sub(r"\d+(?:\.\d+)?",
                  lambda m: f" {num2words(float(m[0]) if '.' in m[0] else int(m[0]))} ",
                  text)
    return re.sub(r"\s+([.,!?])", r"\1", " ".join(text.split()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--model", required=True, help="fine-tuned folder/repo, or facebook/mms-tts-eng")
    p.add_argument("--out", default="output.wav")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    import soundfile as sf
    import torch
    from transformers import AutoTokenizer, VitsModel, set_seed

    model = VitsModel.from_pretrained(a.model).eval()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    set_seed(a.seed)
    with torch.no_grad():
        wav = model(**tokenizer(clean_text(a.text), return_tensors="pt")).waveform[0].numpy()
    sf.write(a.out, wav, model.config.sampling_rate)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
