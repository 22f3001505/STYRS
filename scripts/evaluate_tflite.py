"""Evaluate the bundled binary model with the Streamlit input scale and cutoff."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Defective", "Good")
CUTOFF = 0.60


def main():
    model = Interpreter(model_path=str(ROOT / "solar_cell_model.tflite"))
    model.allocate_tensors()
    source, = model.get_input_details()
    output, = model.get_output_details()
    _, height, width, _ = source["shape"]
    counts = Counter()
    writer = csv.writer(sys.stdout)
    writer.writerow(["file", "label", "prediction", "top_score"])

    for label in LABELS:
        images = sorted((ROOT / "solar_data" / "test" / label).glob("*.jpg"))
        if not images:
            raise SystemExit(f"No validation images for {label}")
        for path in images:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((width, height))
                pixels = np.asarray(rgb, dtype=np.float32)[None, ...] / 255.0
            model.set_tensor(source["index"], pixels)
            model.invoke()
            scores = model.get_tensor(output["index"])[0]
            if scores.shape != (2,) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid model output for {path.name}")
            top = int(np.argmax(scores))
            score = float(scores[top])
            prediction = LABELS[top] if score >= CUTOFF else "Uncertain"
            counts[label, prediction] += 1
            writer.writerow([path.name, label, prediction, f"{score:.6f}"])

    print("Label,Defective,Good,Uncertain", file=sys.stderr)
    for label in LABELS:
        totals = [counts[label, pred] for pred in (*LABELS, "Uncertain")]
        print(label, *totals, sep=",", file=sys.stderr)


if __name__ == "__main__":
    main()
