from time import perf_counter
from pathlib import Path
import csv, json, os
from tqdm import tqdm
from fashion_trend_intel.config import cfg
from fashion_trend_intel.preprocess import segment_one_image
import numpy as np


def evaluate_latency():

    # dossier des métriques
    metrics_dir = getattr(cfg, "METRICS_DIR", Path("outputs/metrics"))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    lat_csv = metrics_dir / "latency.csv"

    # préparer l'écriture (append + header si nouveau fichier)
    write_header = not lat_csv.exists()
    lat_f = lat_csv.open("a", newline="", encoding="utf-8")
    lat_writer = csv.DictWriter(lat_f, fieldnames=["id", "name", "latency_ms"])
    if write_header:
        lat_writer.writeheader()

    dataset = json.loads(open(cfg.DATASET/"dataset.json","r",encoding="utf-8").read())


    print("Calcul de la latence...")
    with tqdm(total=len(dataset),
            unit="img",
            ncols=100,                                 
            bar_format="{l_bar}{bar} {n_fmt}/{total_fmt}") as pbar: 

        for i,d in enumerate(dataset):
            fname = f"image_{d['id']}.png"
            pbar.set_description_str(f"{i}/{len(dataset)} · {os.path.basename(fname)}")

            t0 = perf_counter()
            results = segment_one_image(d["img"])
            t_ms = (perf_counter() - t0) * 1000.0

            lat_writer.writerow({
                "id": d["id"],
                "name": d.get("name", ""),
                "latency_ms": f"{t_ms:.1f}",
            })
            pbar.update(1)

    lat_f.close()


def latency_summary():

    lat = []
    with open("outputs/metrics/latency.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lat.append(float(r["latency_ms"]))

    arr = np.array(lat)
    stats = {
        "count": int(arr.size),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }
    Path("outputs/metrics/latency_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


# ──────────────────────────────────────────────────────────────────────────────
# Lancer l'évaluation de la latence
# ──────────────────────────────────────────────────────────────────────────────
def main():

    evaluate_latency()
    latency_summary()


if __name__ == "__main__":
    main()
