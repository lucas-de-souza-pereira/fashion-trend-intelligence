from __future__ import annotations
from pathlib import Path
import json, csv, math, statistics, random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


from prepare_report_data.evaluate_dataset import run_evaluation
from prepare_report_data.plot_per_class_iou import plot_per_class_iou
from prepare_report_data.pick_examples import pick_examples
from evaluate_latency import latency_summary


# ──────────────────────────────────────────────────────────────────────────────
# Entrées attendues 
# ──────────────────────────────────────────────────────────────────────────────
try:
    # si installé en dev (pip install -e .)
    from fashion_trend_intel.config import cfg
except Exception:
    cfg = None

ROOT = Path.cwd()
DATASET_PATH   = cfg.DATASET / "dataset.json"              # chemins img/masks prédits
METRICS_DIR    = getattr(cfg, "METRICS_DIR", ROOT / "outputs" / "metrics")
SUMMARY_JSON   = METRICS_DIR / "summary.json"                  # métriques globales
PER_IMAGE_CSV  = METRICS_DIR / "per_image.csv"                 # mIoU par image
LAT_SUMMARY    = METRICS_DIR / "latency_summary.json"          # p50/mean/p95 latence

TEMPLATE_MD    = ROOT / "template_report.md"                
OUT_MD         = ROOT / "reports" / "slides" / "EVALUATION_REPORT.md"
SLIDES_DIR     = ROOT / "reports" / "slides"

# images que le script va produire si absentes
IOU_BY_CLASS_PNG   = SLIDES_DIR / "iou_par_classe.png"   
MIOU_DIST_PNG      = SLIDES_DIR / "miou_distribution.png"
CLASS_FREQ_PNG     = SLIDES_DIR / "class_frequency.png"
GRID_3x3_PNG       = SLIDES_DIR / "qual_examples_grid.png"
SAMPLES_DIR        = SLIDES_DIR / "samples"                       

# palette / mapping (fallback si cfg pas dispo)
CLASS_MAPPING = getattr(cfg, "CLASS_MAPPING", {"Background": 0})
INDEX_TO_NAME = {v: k for k, v in CLASS_MAPPING.items()}
NUM_CLASSES   = max(CLASS_MAPPING.values()) + 1
CUSTOM_COLORS = getattr(cfg, "CUSTOM_COLORMAP", {})  # {idx:(r,g,b)}

BG_IDX = CLASS_MAPPING.get("Background", 0)

# ──────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ──────────────────────────────────────────────────────────────────────────────
def pct(x: float, nd=2) -> str:
    return f"{100.0*float(x):.{nd}f}"

def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))

def write_text(path: Path, txt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt, encoding="utf-8")

def load_per_image_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": int(r["id"]),
                "name": r.get("name",""),
                "miou": float(r["miou_ex_bg"]),
                "mdice": float(r["mdice_ex_bg"]),
            })
    return rows

def make_palette(num_classes: int) -> np.ndarray:
    """Retourne (num_classes,3) en uint8."""
    pal = np.zeros((num_classes, 3), dtype=np.uint8)
    if CUSTOM_COLORS:
        for i,(r,g,b) in CUSTOM_COLORS.items():
            if 0 <= i < num_classes: pal[i] = (r, g, b)
        # fallback pour indices manquants
        cmap = plt.get_cmap("tab20", lut=num_classes)
        for i in range(num_classes):
            if pal[i].sum() == 0:
                r,g,b,_ = cmap(i)
                pal[i] = (int(r*255), int(g*255), int(b*255))
    else:
        import matplotlib.cm as cm
        cmap = plt.get_cmap("tab20", lut=num_classes)
        for i in range(num_classes):
            r,g,b,_ = cmap(i)
            pal[i] = (int(r*255), int(g*255), int(b*255))
    return pal

def overlay_image(img_path: Path, mask_path: Path, alpha=0.6, bg_index=0) -> Image.Image:
    """Fusionne mask indexé sur l'image en gardant le BG transparent."""
    img = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    m   = np.array(Image.open(mask_path))
    if m.ndim == 3: m = m[...,0]
    if m.shape[:2] != img.shape[:2]:
        m = np.array(Image.fromarray(m).resize((img.shape[1], img.shape[0]), Image.NEAREST))

    pal = make_palette(NUM_CLASSES)
    colors = pal[m]  # (H,W,3)
    # alpha map: 0 pour BG, alpha sinon
    a = np.where(m == bg_index, 0.0, alpha).astype(np.float32)
    a = a[..., None]  # (H,W,1)

    out = img*(1.0 - a) + colors*a
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)

def ensure_miou_distribution(rows: list[dict]) -> None:
    if MIOU_DIST_PNG.exists(): return
    vals = [r["miou"] for r in rows]
    plt.figure(figsize=(6,4))
    plt.hist(vals, bins=15)
    plt.xlabel("mIoU par image (hors BG)")
    plt.ylabel("Fréquence")
    plt.title("Distribution mIoU")
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(MIOU_DIST_PNG, dpi=150); plt.close()

def ensure_class_frequency(per_class: dict) -> None:
    if CLASS_FREQ_PNG.exists(): return
    names, sups = [], []
    for name, st in per_class.items():
        if name.lower()=="background": continue
        names.append(name); sups.append(int(st.get("support_images", 0)))
    order = sorted(range(len(names)), key=lambda i: sups[i], reverse=True)
    names = [names[i] for i in order]; sups = [sups[i] for i in order]
    plt.figure(figsize=(8,4))
    plt.bar(names, sups)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Nb d'images (support GT)")
    plt.title("Fréquence des classes")
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(CLASS_FREQ_PNG, dpi=150); plt.close()

def make_md_table_per_class(per_class: dict) -> str:
    rows = []
    for name, st in per_class.items():
        if name.lower() == "background": continue
        rows.append((name, float(st["iou"]), int(st.get("support_images",0))))
    rows.sort(key=lambda t: t[1], reverse=True)
    lines = ["| Classe | IoU | Support |", "|---|---:|---:|"]
    for n,i,s in rows:
        lines.append(f"| {n} | {pct(i,1)}% | {s} |")
    return "\n".join(lines)

def bootstrap_ci95(values: list[float], B=1000, seed=42) -> tuple[float,float]:
    if not values: return (float("nan"), float("nan"))
    rng = random.Random(seed)
    sm = []
    for _ in range(B):
        smp = [rng.choice(values) for _ in range(len(values))]
        sm.append(statistics.mean(smp))
    sm.sort()
    return sm[int(0.025*B)], sm[int(0.975*B)]

def rel_to_md(p: Path) -> str:
    """Chemin relatif depuis le dossier du MD; fallback absolu si impossible."""
    try:
        return p.resolve().relative_to(OUT_MD.parent.resolve()).as_posix()
    except Exception:
        return p.as_posix()


# ──────────────────────────────────────────────────────────────────────────────
# Rapport
# ──────────────────────────────────────────────────────────────────────────────
def main():
    if not TEMPLATE_MD.exists():
        raise SystemExit(f"✖ Template introuvable : {TEMPLATE_MD}")

    # 0) Calcul des métriques (summary.json + per_image.csv + CI95)
    run_evaluation()

    # 1) Graph IoU par classe + échantillons worst/median/best (images enregistrées)
    plot_per_class_iou()
    pick_examples()

    # 2) Latence : si on a déjà latency.csv => résumer ; sinon, on peut le calculer (attention: API)
    metrics_dir = METRICS_DIR
    lat_csv = metrics_dir / "latency.csv"
    lat_json = metrics_dir / "latency_summary.json"
    if lat_json.exists():
        pass  # déjà OK
    elif lat_csv.exists():
        latency_summary()  # calcule latency_summary.json à partir du CSV existant
    else:
        print("[INFO] Pas de latence mesurée (aucun outputs/metrics/latency.csv trouvé) lancer evaluate_latency.py.")

    # data
    dataset = read_json(DATASET_PATH) if DATASET_PATH.exists() else []
    summary = read_json(SUMMARY_JSON)
    per_image_rows = load_per_image_rows(PER_IMAGE_CSV)

    # graphes 
    ensure_miou_distribution(per_image_rows)
    ensure_class_frequency(summary["per_class"])

    # KPIs
    used   = int(summary.get("n_images_used", 0))
    total  = int(summary.get("n_images_total", used))
    skip   = int(summary.get("n_skipped", total - used))
    macro_miou = float(summary["macro"]["miou_ex_bg"])
    macro_dice = float(summary["macro"]["mdice_ex_bg"])
    micro_iou  = float(summary["micro"]["iou_micro_ex_bg"])
    pixel_acc  = float(summary["pixel_acc"])

    vals = [r["miou"] for r in per_image_rows]
    miou_mean, miou_std = float(np.mean(vals)), float(np.std(vals))
    p10, p90 = np.percentile(vals, [10, 90])

    # CI95 si dispo sinon bootstrap sur mIoU image-wise
    ci95 = summary["macro"].get("miou_ex_bg_ci95")
    if ci95 and isinstance(ci95, (list,tuple)) and len(ci95)==2:
        ci_low, ci_high = float(ci95[0]), float(ci95[1])
        ci95_block = f"**IC95** mIoU macro : **[{pct(ci_low,2)}%; {pct(ci_high,2)}%]**"
    else:
        lo, hi = bootstrap_ci95(vals, B=1000, seed=42)
        ci95_block = f"**IC95** mIoU image-wise : **[{pct(lo,2)}%; {pct(hi,2)}%]**"

    # IoU classe (table)
    per_class_table = make_md_table_per_class(summary["per_class"])

    # picks 3 pires / 3 médianes / 3 meilleures
    per_image_rows.sort(key=lambda r: r["miou"])
    worst = per_image_rows[:3]
    best  = per_image_rows[-3:][::-1]
    mid   = len(per_image_rows)//2
    median = per_image_rows[max(0, mid-1): min(len(per_image_rows), mid+2)]

    # map id -> row dataset (chemins)
    by_id = {int(d["id"]): d for d in dataset}

    # generate 9 overlays (images individuelles) + grid 3×3
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    grid_imgs = []
    picks_list = [*worst, *median, *best]
    names_for_slots = [
        "worst1","worst2","worst3",
        "median1","median2","median3",
        "best1","best2","best3",
    ]
    placeholders = {}
    for slot, r in zip(names_for_slots, picks_list):
        d = by_id.get(r["id"])
        if not d:
            placeholders[f"{slot}_img"] = ""
            placeholders[f"{slot}_caption"] = f"id {r['id']} — mIoU {pct(r['miou'],1)}%"
            continue
        ov = overlay_image(Path(d["img"]), Path(d["mask_pred"]), alpha=0.6, bg_index=BG_IDX)
        out_path = SAMPLES_DIR / f"{slot}_overlay_id{r['id']}.png"
        ov.save(out_path)
        placeholders[f"{slot}_img"] = rel_to_md(out_path)
        placeholders[f"{slot}_caption"] = f"id {r['id']} — mIoU {pct(r['miou'],1)}% — {d.get('name','')}"

        grid_imgs.append(np.array(ov))

    # grid 3×3
    if grid_imgs:
        fig, axes = plt.subplots(3, 3, figsize=(12, 10))
        for ax, arr in zip(axes.ravel(), grid_imgs):
            ax.imshow(arr); ax.axis("off")
        plt.tight_layout()
        SLIDES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(GRID_3x3_PNG, dpi=150); plt.close()

    # latence & coût
    rate = 0.00012  # $/s
    images = 500_000
    days   = 30

    if LAT_SUMMARY.exists():
        lat = read_json(LAT_SUMMARY)
        p50, mean, p95 = float(lat["p50_ms"]), float(lat["mean_ms"]), float(lat["p95_ms"])
    else:
        # fallback : si dataset contient latency_ms
        lat_vals = [float(d.get("latency_ms", np.nan)) for d in dataset if d.get("latency_ms") is not None]
        lat_vals = [v for v in lat_vals if not math.isnan(v)]
        if lat_vals:
            arr = np.array(lat_vals)
            p50, mean, p95 = np.percentile(arr, 50), float(np.mean(arr)), np.percentile(arr, 95)
        else:
            p50 = mean = p95 = 1000.0  # 1s défaut

    def cost_from_ms(ms: float) -> dict[str,str]:
        sec = ms/1000.0
        per_img = sec * rate
        total   = per_img * images
        per_day = total / days
        return {
            "sec": f"{sec:.3f}",
            "img": f"${per_img:.8f}",
            "total": f"${total:.2f}",
            "day": f"${per_day:.2f}",
        }

    c_p50  = cost_from_ms(p50)
    c_mean = cost_from_ms(mean)
    c_p95  = cost_from_ms(p95)

    # Résumé exécutif (phrase auto)
    exec_summary_comment = (
        f"Niveau global **solide** (mIoU macro {pct(macro_miou,2)}%), "
        f"stabilité correcte (σ={pct(miou_std,2)}%) ; "
        f"les pires cas restent au-dessous de {pct(p10,1)}% de mIoU."
    )

    # Sections forces / risques / next steps (auto à partir des classes)
    strengths, risks = [], []
    for name, st in summary["per_class"].items():
        if name.lower()=="background": continue
        iou = float(st["iou"]); sup = int(st.get("support_images", 0))
        if iou >= 0.80:
            strengths.append(f"- **{name}** : IoU {pct(iou,1)}% (n={sup})")
        if iou < 0.60 or sup < 5:
            risks.append(f"- **{name}** : IoU {pct(iou,1)}% (n={sup}) — classe rare ou ambiguë")

    strengths_bullets = "\n".join(strengths) if strengths else "- —"
    risks_bullets     = "\n".join(risks) if risks else "- —"
    next_steps_bullets = "\n".join([
        "- Vérifier/renforcer l’annotation des classes faibles (support < 5).",
        "- Normaliser la taille d’entrée pour stabiliser la latence.",
        "- Rapporter la mIoU image-wise en plus de la macro pour suivre les cas difficiles.",
        "- Prévoir +20% de marge coût pour cold starts / retries.",
    ])

    # Rendu
    repl = {
        "title": "Évaluation Segmentation Vêtements",
        "run_date": Path(SUMMARY_JSON).stat().st_mtime,  # timestamp brut; 
        "used_images": used,
        "total_images": total,
        "skipped_images": skip,
        "macro_miou_pct": pct(macro_miou,2),
        "macro_dice_pct": pct(macro_dice,2),
        "micro_iou_pct": pct(micro_iou,2),
        "pixel_acc_pct": pct(pixel_acc,2),
        "miou_mean_pct": pct(miou_mean,2),
        "miou_std_pct": pct(miou_std,2),
        "miou_p10_pct": pct(p10,1),
        "miou_p90_pct": pct(p90,1),
        "ci95_block": ci95_block,
        "exec_summary_comment": exec_summary_comment,

        "iou_by_class_chart": rel_to_md(IOU_BY_CLASS_PNG),
        "per_class_table": per_class_table,

        "examples_grid": rel_to_md(GRID_3x3_PNG),
        # 9 images + captions
        **placeholders,

        "miou_distribution_chart": rel_to_md(MIOU_DIST_PNG),
        "class_frequency_chart": rel_to_md(CLASS_FREQ_PNG),
        "stability_comment": (
            f"mIoU moyenne **{pct(miou_mean,2)}%**, σ **{pct(miou_std,2)}%**, "
            f"P10–P90 **{pct(p10,1)}%–{pct(p90,1)}%**."
        ),

        "serverless_rate": f"{rate:.5f}",
        "cost_buffer_pct": "20%",

        "cost_p50_sec": c_p50["sec"], "cost_p50_img": c_p50["img"],
        "cost_p50_total": c_p50["total"], "cost_p50_day": c_p50["day"],
        "cost_mean_sec": c_mean["sec"], "cost_mean_img": c_mean["img"],
        "cost_mean_total": c_mean["total"], "cost_mean_day": c_mean["day"],
        "cost_p95_sec": c_p95["sec"], "cost_p95_img": c_p95["img"],
        "cost_p95_total": c_p95["total"], "cost_p95_day": c_p95["day"],

        "strengths_bullets": strengths_bullets,
        "risks_bullets": risks_bullets,
        "next_steps_bullets": next_steps_bullets,
    }

    template = TEMPLATE_MD.read_text(encoding="utf-8")
    rendered = template.format(**repl)
    write_text(OUT_MD, rendered)
    print(f"[OK] Rapport → {OUT_MD.as_posix()}")

if __name__ == "__main__":
    main()
