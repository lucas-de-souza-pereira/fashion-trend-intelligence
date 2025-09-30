import csv, json
from pathlib import Path
from PIL import Image
import numpy as np

from fashion_trend_intel.config import cfg
from fashion_trend_intel.postprocess import display_with_overlay_and_legend

def pick_examples():
    """
    montre des exemples d'overlay dans outputs\ viz\ report_samples
    critères : (worst/ median/ best/)
    """


    rows = list(csv.DictReader(open("outputs/metrics/per_image.csv", newline="", encoding="utf-8")))
    rows.sort(key=lambda r: float(r["miou_ex_bg"]))  # du pire au meilleur

    worst  = rows[:3]
    mid_i  = len(rows)//2
    median = rows[max(0,mid_i-1):min(len(rows), mid_i+2)]
    best   = rows[-3:]

    base = Path("reports/slides/samples")
    folders = {
        "worst":  base / "worst",
        "median": base / "median",
        "best":   base / "best",
    }
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)

    # dataset index 
    index_path = getattr(cfg, "DATASET", Path("data/processed")) / "dataset.json"
    ds = json.loads(open(index_path, "r", encoding="utf-8").read())
    by_id = {str(d["id"]): d for d in ds}

    def save_overlay(row, subdir):
        d = by_id[str(row["id"])]
        pred_mask = np.array(Image.open(d["mask_pred"]))
        out_file  = folders[subdir] 
        display_with_overlay_and_legend(
            img_number=int(d["id"]),
            img_path=Path(d["img"]),
            mask_gt=Path(d["mask_gt"]) if d.get("mask_gt") else None,
            pred_mask=pred_mask,
            save=True,
            save_path=out_file,
        )

    for r in worst:  save_overlay(r, "worst")
    for r in median: save_overlay(r, "median")
    for r in best:   save_overlay(r, "best")

    print(f"OK → {base.as_posix()} (worst/ median/ best/)")
