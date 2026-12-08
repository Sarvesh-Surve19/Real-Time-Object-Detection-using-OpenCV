"""Summarize and optionally plot confidence scores from a CSV file."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_scores(path: Path) -> list[dict[str, str | float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append({"image": row["image"], "object": row["object"], "confidence": float(row["confidence"])})
    if not rows:
        raise ValueError(f"No confidence records found in {path}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize observed YOLO confidence scores.")
    parser.add_argument("csv_path", nargs="?", type=Path, default=Path("results/confidence_scores.csv"))
    parser.add_argument("--plot", type=Path, help="Optional output path for a bar chart.")
    args = parser.parse_args()

    rows = load_scores(args.csv_path)
    scores = [float(row["confidence"]) for row in rows]
    print(f"Records: {len(scores)}")
    print(f"Mean confidence: {sum(scores) / len(scores):.2f}")
    print(f"Minimum confidence: {min(scores):.2f}")
    print(f"Maximum confidence: {max(scores):.2f}")

    if args.plot:
        import matplotlib.pyplot as plt

        labels = [f"Image {row['image']} — {row['object']}" for row in rows]
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(8, 4.5))
        plt.bar(labels, scores, color="#2563eb")
        plt.axhline(0.5, color="#dc2626", linestyle="--", label="Detection threshold (0.50)")
        plt.ylim(0, 1)
        plt.ylabel("Confidence")
        plt.title("Observed YOLOv8n Confidence Scores")
        plt.xticks(rotation=20, ha="right")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.plot, dpi=160)
        print(f"Saved plot: {args.plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
