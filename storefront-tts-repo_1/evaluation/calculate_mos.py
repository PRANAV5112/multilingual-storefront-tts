"""Check that ratings.csv gives the averages in results.csv.
model must be 'base' or 'finetuned'."""
import csv, pathlib

here = pathlib.Path(__file__).parent
rows = list(csv.DictReader(open(here / "ratings.csv", encoding="utf-8-sig")))
if not rows:
    raise SystemExit("ratings.csv is empty: add the real listener ratings first.")
if len({r["listener"] for r in rows}) != 3:
    raise SystemExit("Expected ratings from exactly 3 listeners.")
ok = True
for want in csv.DictReader(open(here / "results.csv")):
    group = [r for r in rows if r["model"] == want["model"]]
    for metric in ("naturalness", "clarity"):
        values = [int(r[metric]) for r in group]
        if not values or not all(1 <= v <= 5 for v in values):
            raise SystemExit(f"Missing or invalid {metric} ratings for {want['model']}")
        mean = sum(values) / len(values)
        match = abs(mean - float(want[metric])) < 0.006
        ok &= match
        print(f"{want['model']:10} {metric:12} {mean:.2f} (n={len(values)}) {'OK' if match else 'MISMATCH'}")
raise SystemExit(0 if ok else 1)
