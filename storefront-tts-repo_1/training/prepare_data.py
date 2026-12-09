"""Recreate the training set: CMU ARCTIC speaker ksp, about 12.5 minutes."""
import io, os, random, sys
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset

out = sys.argv[1] if len(sys.argv) > 1 else "data/train"
os.makedirs(out, exist_ok=True)
ds = load_dataset("MikhailT/cmu-arctic", split="ksp").cast_column("audio", Audio(decode=False))

ids = list(range(len(ds)))
random.Random(42).shuffle(ids)
rows, total = [], 0
for i in ids:
    row = ds[i]
    wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
    sec = len(wav) / sr
    if not 2 <= sec <= 10:
        continue
    sf.write(f"{out}/{row['file']}", wav, sr)
    rows.append({"file_name": row["file"], "text": row["text"], "seconds": round(sec, 2)})
    total += sec
    if total >= 12.5 * 60:
        break
pd.DataFrame(rows).to_csv(f"{out}/metadata.csv", index=False)
print("Clips:", len(rows), "Minutes:", round(total / 60, 2))
