from __future__ import annotations
from pathlib import Path
import json, csv, random, statistics
import numpy as np
from PIL import Image
from typing import Any, List, Dict, Tuple
from fashion_trend_intel.config import cfg


# ------------------ utilitaires I/O ------------------

def load_json(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Le JSON doit être une liste d'objets. Trouvé: {type(data).__name__}")
    return data

def load_mask_uint8(path: str | Path) -> np.ndarray:
    """Charge un masque indexé (PNG/L) -> np.uint8 (H,W)."""
    p = Path(path)
    arr = np.array(Image.open(p).convert("L"))
    return arr.astype(np.uint8)

def resize_mask_to(mask: np.ndarray, target_hw: Tuple[int,int]) -> np.ndarray:
    """NEAREST pour préserver les indices."""
    H, W = target_hw
    if mask.shape[:2] == (H, W):
        return mask
    return np.array(Image.fromarray(mask).resize((W, H), Image.NEAREST), dtype=np.uint8)

# ------------------ métriques ------------------

def counts_per_class(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Retourne TP, FP, FN (longueur = num_classes) en sommant sur l'image."""
    TP = np.zeros(num_classes, dtype=np.int64)
    FP = np.zeros(num_classes, dtype=np.int64)
    FN = np.zeros(num_classes, dtype=np.int64)

    for c in range(num_classes):
        pc = (pred == c)
        gc = (gt   == c)
        tp = (pc & gc).sum()
        fp = (pc & ~gc).sum()
        fn = (~pc & gc).sum()
        TP[c] += int(tp); FP[c] += int(fp); FN[c] += int(fn)
    return TP, FP, FN

def iou_dice_from_counts(TP: np.ndarray, FP: np.ndarray, FN: np.ndarray) -> Tuple[np.ndarray,np.ndarray]:
    denom_iou  = TP + FP + FN
    denom_dice = 2*TP + FP + FN
    iou  = np.divide(TP, denom_iou, out=np.full_like(TP, np.nan, dtype=float), where=denom_iou!=0)
    dice = np.divide(2*TP, denom_dice, out=np.full_like(TP, np.nan, dtype=float), where=denom_dice!=0)
    return iou, dice

# ------------------ évaluation principale ------------------

def evaluate_dataset_core(
    dataset_path: Path,
    out_dir: Path,
    class_mapping: Dict[str,int],
    bg_name: str = "Background",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_json(dataset_path)

    bg_index = class_mapping.get(bg_name, 0)
    num_classes = max(class_mapping.values()) + 1
    index_to_name = {v:k for k,v in class_mapping.items()}

    TP = np.zeros(num_classes, dtype=np.int64)
    FP = np.zeros(num_classes, dtype=np.int64)
    FN = np.zeros(num_classes, dtype=np.int64)
    support_imgs = np.zeros(num_classes, dtype=np.int64)  # nb d'images où la classe apparaît en GT

    total_pixels = 0
    correct_pixels = 0

    per_image_rows = []
    n_total = 0
    n_used  = 0
    skipped = 0

    for row in data:
        n_total += 1
        gt_path = row.get("mask_gt") or ""
        pred_path = row.get("mask_pred") or ""
        if not gt_path or not Path(gt_path).exists():
            skipped += 1
            continue
        if not pred_path or not Path(pred_path).exists():
            skipped += 1
            continue

        try:
            gt   = load_mask_uint8(gt_path)
            pred = load_mask_uint8(pred_path)
        except Exception as e:
            print(f"[skip] {row.get('id')} — lecture masque échouée: {e}")
            skipped += 1
            continue

        # aligne les tailles (on met pred à la taille GT)
        pred = resize_mask_to(pred, gt.shape[:2])

        # pixel accuracy
        correct_pixels += (pred == gt).sum()
        total_pixels   += gt.size

        # per-class counts (exclure BG pour les moyennes plus tard)
        TP_i, FP_i, FN_i = counts_per_class(pred, gt, num_classes)
        TP += TP_i; FP += FP_i; FN += FN_i

        # support (classe présente en GT sur cette image ?)
        for c in range(num_classes):
            if (gt == c).any():
                support_imgs[c] += 1

        # per-image macro (hors BG, uniquement classes présentes en GT)
        iou_i, dice_i = iou_dice_from_counts(TP_i, FP_i, FN_i)
        present = (TP_i + FN_i) > 0
        present[bg_index] = False
        miou_ex_bg  = np.nanmean(iou_i[present]) if present.any() else np.nan
        mdice_ex_bg = np.nanmean(dice_i[present]) if present.any() else np.nan

        per_image_rows.append({
            "id": row.get("id"),
            "name": row.get("name", ""),
            "miou_ex_bg": float(0.0 if np.isnan(miou_ex_bg) else miou_ex_bg),
            "mdice_ex_bg": float(0.0 if np.isnan(mdice_ex_bg) else mdice_ex_bg),
        })
        n_used += 1

    # agrégation globale
    iou, dice = iou_dice_from_counts(TP, FP, FN)

    # macro/micro
    present_global = (TP + FN) > 0
    present_global[bg_index] = False  # exclure BG
    miou_ex_bg  = float(np.nanmean(iou[present_global])) if present_global.any() else float("nan")
    mdice_ex_bg = float(np.nanmean(dice[present_global])) if present_global.any() else float("nan")

    # micro (pondéré par pixels) : calcule IoU_micro via somme TP/(TP+FP+FN)
    iou_micro  = float(np.nansum(TP[1:]) / max(1, np.nansum(TP[1:]+FP[1:]+FN[1:])))
    dice_micro = float((2*np.nansum(TP[1:])) / max(1, (2*np.nansum(TP[1:]) + np.nansum(FP[1:]) + np.nansum(FN[1:]))))
    pixel_acc  = float(correct_pixels / max(1, total_pixels))

    # per-class dict
    per_class = {}
    for c in range(num_classes):
        name = index_to_name.get(c, f"class_{c}")
        per_class[name] = {
            "index": int(c),
            "iou": float(0.0 if np.isnan(iou[c]) else iou[c]),
            "dice": float(0.0 if np.isnan(dice[c]) else dice[c]),
            "support_images": int(support_imgs[c]),
        }

    summary = {
        "dataset": dataset_path.relative_to(cfg.ROOT).as_posix(),
        "n_images_total": n_total,
        "n_images_used": n_used,
        "n_skipped": skipped,
        "bg_index": int(bg_index),
        "classes_evaluated": [index_to_name.get(c, f"class_{c}") for c in range(num_classes)],
        "per_class": per_class,
        "macro": {
            "miou_ex_bg": miou_ex_bg,
            "mdice_ex_bg": mdice_ex_bg,
        },
        "micro": {
            "iou_micro_ex_bg": iou_micro,
            "dice_micro_ex_bg": dice_micro,
        },
        "pixel_acc": pixel_acc,
    }

    # écrit les sorties
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "name", "miou_ex_bg", "mdice_ex_bg"])
        w.writeheader()
        w.writerows(per_image_rows)

    print(f"[OK] {n_used}/{n_total} images évaluées — summary: {(out_dir/'summary.json').as_posix()}")

def bootstrap_miou():
    vals = []
    with open("outputs/metrics/per_image.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals.append(float(r["miou_ex_bg"]))

    B = 1000
    samples = []
    rng = random.Random(42)
    for _ in range(B):
        smp = [rng.choice(vals) for _ in range(len(vals))]
        samples.append(statistics.mean(smp))

    samples.sort()
    ci_lower = samples[int(0.025*B)]
    ci_upper = samples[int(0.975*B)]

    sum_path = Path("outputs/metrics/summary.json")
    s = json.loads(sum_path.read_text(encoding="utf-8"))
    s["macro"]["miou_ex_bg_ci95_image-wise"] = [ci_lower, ci_upper]
    sum_path.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CI95 mIoU image-wise mis à jour dans summary.json")


# ------------------ main CLI ------------------

def evaluate_dataset():
    """
    Analyse les données pour fournir la performance du model dans outputs\metrics\summary.json
    """

    ds_path = getattr(cfg, "DATASET", Path("data/processed")) / "dataset.json"
    out_metrics = getattr(cfg, "METRICS_DIR", Path("outputs/metrics"))
    class_map = getattr(cfg, "CLASS_MAPPING", {"Background":0})

    evaluate_dataset_core(ds_path, out_metrics, class_map)
    bootstrap_miou()


def run_evaluation():
    """
    Calcule summary.json + per_image.csv + CI95 dans outputs/metrics/.
    """
    ds_path    = getattr(cfg, "DATASET", Path("data/processed")) / "dataset.json"
    out_dir    = getattr(cfg, "METRICS_DIR", Path("outputs/metrics"))
    class_map  = getattr(cfg, "CLASS_MAPPING", {"Background":0})

    out_dir.mkdir(parents=True, exist_ok=True)
    evaluate_dataset_core(ds_path, out_dir, class_map)
    bootstrap_miou()