import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.metrics import structural_similarity as ssim


PAPER_UIEB = {
    "psnr": 23.9232,
    "ssim": 0.9079,
}


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def psnr(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf"), mse
    return 20 * math.log10(255.0 / math.sqrt(mse)), mse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    rows = []
    skipped = []

    for pred_path in sorted(pred_dir.glob("*")):
        if pred_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue

        gt_path = gt_dir / pred_path.name
        if not gt_path.exists():
            skipped.append({"name": pred_path.name, "reason": "missing_gt"})
            continue

        try:
            pred = open_rgb(pred_path)
            gt = open_rgb(gt_path)
        except (UnidentifiedImageError, OSError) as exc:
            skipped.append({"name": pred_path.name, "reason": type(exc).__name__})
            continue

        if gt.size != pred.size:
            gt = gt.resize(pred.size)

        pred_array = np.asarray(pred, dtype=np.uint8)
        gt_array = np.asarray(gt, dtype=np.uint8)
        pred_psnr, pred_mse = psnr(pred, gt)
        pred_ssim = float(ssim(pred_array, gt_array, channel_axis=2, data_range=255))

        rows.append(
            {
                "name": pred_path.name,
                "psnr": pred_psnr,
                "ssim": pred_ssim,
                "mse": pred_mse,
            }
        )

    if not rows:
        raise RuntimeError("No valid prediction/GT pairs were found.")

    psnr_values = np.array([row["psnr"] for row in rows], dtype=np.float64)
    ssim_values = np.array([row["ssim"] for row in rows], dtype=np.float64)

    summary = {
        "count": len(rows),
        "skipped": skipped,
        "mean_psnr": float(psnr_values.mean()),
        "median_psnr": float(np.median(psnr_values)),
        "mean_ssim": float(ssim_values.mean()),
        "median_ssim": float(np.median(ssim_values)),
        "paper_uieb_test90": PAPER_UIEB,
        "delta_vs_paper": {
            "psnr": float(psnr_values.mean() - PAPER_UIEB["psnr"]),
            "ssim": float(ssim_values.mean() - PAPER_UIEB["ssim"]),
        },
    }

    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "psnr", "ssim", "mse"])
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
