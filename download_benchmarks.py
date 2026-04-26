"""
download_benchmarks.py — Run ONCE on any machine with internet access.
Saves HaluEval and TruthfulQA datasets to disk so Stage 5 works offline.

Usage:
    pip install datasets
    python download_benchmarks.py
"""
import os
from datasets import load_dataset

DATA = "data"
os.makedirs(DATA, exist_ok=True)

print("Downloading HaluEval (pminervini/HaluEval, qa_samples)...")
halueval = load_dataset("pminervini/HaluEval", "qa_samples")
halueval.save_to_disk(os.path.join(DATA, "halueval"))
print(f"  Saved to {DATA}/halueval")

print("Downloading TruthfulQA (truthful_qa, generation)...")
truthfulqa = load_dataset("truthful_qa", "generation")
truthfulqa.save_to_disk(os.path.join(DATA, "truthfulqa"))
print(f"  Saved to {DATA}/truthfulqa")

print("\nDone! Stage 5 will now load these datasets from disk.")
