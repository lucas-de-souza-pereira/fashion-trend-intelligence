from pathlib import Path
import json, matplotlib.pyplot as plt


def plot_per_class_iou():
    """
    fourni un graphique des performances par classe dans reports\slides
    """


    summary = json.loads(Path("outputs/metrics/summary.json").read_text(encoding="utf-8"))
    per_class = summary["per_class"]

    names, ious, supports = [], [], []
    for name, stats in per_class.items():
        if name.lower() == "background":
            continue
        names.append(name)
        ious.append(stats["iou"])
        supports.append(stats.get("support_images", 0))

    # tri par IoU
    order = sorted(range(len(names)), key=lambda i: ious[i], reverse=True)
    names    = [names[i]    for i in order]
    ious     = [ious[i]     for i in order]
    supports = [supports[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))

    x = list(range(len(names)))
    bars = ax.bar(x, ious)

    ax.set_xticks(x, names)  

    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")

    ax.set_ylabel("IoU")
    ax.set_title("IoU par classe (hors BG)")
    ax.set_ylim(0, 1) 

    # annotate: “n=xx” au-dessus de chaque barre
    for b, n in zip(bars, supports):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                f"n={n}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    Path("reports/slides").mkdir(parents=True, exist_ok=True)
    fig.savefig("reports/slides/iou_par_classe.png", dpi=150)
    plt.close(fig)
