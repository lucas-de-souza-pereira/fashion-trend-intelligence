import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from typing import Optional 
import matplotlib.gridspec as gridspec
import json, os
from tqdm import tqdm

from .config import cfg  

def make_cmap(
    idx_to_rgb: dict[int, tuple[int,int,int]],
    num_classes: int,
    bg_index: int = 0,
    bg_color=(230, 230, 230)
) -> tuple[ListedColormap, BoundaryNorm]:
    """Colormap avec BG OPAQUE (pour le panneau 'Masque')."""

    
    colors = np.zeros((num_classes, 4), float)
    colors[:] = (0, 0, 0, 1)  # défaut: noir opaque
    for i, (r, g, b) in idx_to_rgb.items():
        if 0 <= i < num_classes:
            colors[i, :3] = (r/255, g/255, b/255)
            colors[i, 3]  = 1.0
    # BG visible (opaque) dans le panneau 'Masque'
    br, bgc, bb = bg_color
    if 0 <= bg_index < num_classes:
        colors[bg_index, :3] = (br/255, bgc/255, bb/255)
        colors[bg_index, 3]  = 1.0

    cmap  = ListedColormap(colors)
    norm  = BoundaryNorm(np.arange(num_classes + 1) - 0.5, cmap.N)
    return cmap, norm

def _build_legend_handles_labels(mask: np.ndarray,
                                idx_to_rgb: dict[int, tuple[int,int,int]],
                                index_to_name: dict[int, str],
                                bg_index: int):
    
    present = [int(i) for i in np.unique(mask).tolist() if i != bg_index]
    handles, labels = [], []
    for i in present:
        r, g, b = idx_to_rgb.get(i, (0, 0, 0))
        handles.append(Patch(facecolor=(r/255, g/255, b/255), edgecolor="none"))
        labels.append(index_to_name.get(i, f"Class {i}"))
    return handles, labels

def display_with_overlay_and_legend(
    img_number: int,
    img_path: Path,
    mask_gt: Path,
    pred_mask: np.ndarray,
    save: Optional[bool] = None,
    save_path : Optional[Path] = None,
    show : Optional[bool] = None,
    bg_index: Optional[int] = None,
):
    # --- config ---
    index_to_name = getattr(cfg, "INDEX_TO_NAME", {v: k for k, v in cfg.CLASS_MAPPING.items()})
    num_classes   = getattr(cfg, "NUM_CLASSES", max(index_to_name) + 1)
    if bg_index is None:
        bg_index = cfg.CLASS_MAPPING.get("Background", 0)
    idx_to_rgb = cfg.CUSTOM_COLORMAP
    alpha = 0.6
    # --- image & masques (resize si besoin) ---
    img = np.asarray(Image.open(img_path).convert("RGB"))
    m_pred = pred_mask.astype(np.uint8)
    if m_pred.shape[:2] != img.shape[:2]:
        m_pred = np.array(Image.fromarray(m_pred).resize((img.shape[1], img.shape[0]), Image.NEAREST))

    gt_path = Path(mask_gt)
    if gt_path.exists():
        gt_arr = np.array(Image.open(gt_path))
        if gt_arr.ndim == 3:  # si jamais masque RGB, on le convertit
            gt_arr = np.array(Image.open(gt_path).convert("L"))
        m_gt = gt_arr.astype(np.uint8)
        if m_gt.shape[:2] != img.shape[:2]:
            m_gt = np.array(Image.fromarray(m_gt).resize((img.shape[1], img.shape[0]), Image.NEAREST))
    else:
        m_gt = None 

    # --- colormap (BG opaque pour "Masque") ---
    cmap, norm = make_cmap(idx_to_rgb, num_classes, bg_index=bg_index)

    # --- figure : 2 lignes × 4 colonnes (dernière colonne = légende) ---
    fig = plt.figure(figsize=(20, 10), constrained_layout=True)
    gs  = gridspec.GridSpec(nrows=2, ncols=4, figure=fig, width_ratios=[1, 1, 1, 0.35])

    # Ligne 1 : prédiction
    ax_p_img     = fig.add_subplot(gs[:, 0])
    ax_p_mask    = fig.add_subplot(gs[0, 1])
    ax_p_overlay = fig.add_subplot(gs[0, 2])
    ax_p_legend  = fig.add_subplot(gs[0, 3])

    ax_p_img.imshow(img); ax_p_img.set_title(f"Image original n°{img_number}"); ax_p_img.axis("off")
    ax_p_mask.imshow(m_pred, cmap=cmap, norm=norm, interpolation="nearest"); ax_p_mask.set_title("Masque Prédit"); ax_p_mask.axis("off")
    ax_p_overlay.imshow(img)
    alpha_map = np.where(m_pred == bg_index, 0.0, alpha)
    ax_p_overlay.imshow(m_pred, cmap=cmap, norm=norm, interpolation="nearest", alpha=alpha_map)
    ax_p_overlay.set_title("Overlay Prédit"); ax_p_overlay.axis("off")

    ax_p_legend.axis("off")
    h_p, l_p = _build_legend_handles_labels(m_pred, idx_to_rgb, index_to_name, bg_index)
    if h_p:
        ax_p_legend.legend(h_p, l_p, loc="center left", frameon=True, framealpha=0.9, fontsize=9)

    # Ligne 2 : ground truth 
    ax_g_mask    = fig.add_subplot(gs[1, 1])
    ax_g_overlay = fig.add_subplot(gs[1, 2])
    ax_g_legend  = fig.add_subplot(gs[1, 3])

    if m_gt is not None:
        ax_g_mask.imshow(m_gt, cmap=cmap, norm=norm, interpolation="nearest"); ax_g_mask.set_title("Masque GT"); ax_g_mask.axis("off")
        ax_g_overlay.imshow(img)
        alpha_map_gt = np.where(m_gt == bg_index, 0.0, alpha)
        ax_g_overlay.imshow(m_gt, cmap=cmap, norm=norm, interpolation="nearest", alpha=alpha_map_gt)
        ax_g_overlay.set_title("Overlay GT"); ax_g_overlay.axis("off")

        ax_g_legend.axis("off")
        h_g, l_g = _build_legend_handles_labels(m_gt, idx_to_rgb, index_to_name, bg_index)
        if h_g:
            ax_g_legend.legend(h_g, l_g, loc="center left", frameon=True, framealpha=0.9, fontsize=9)
    else:
        for ax in (ax_g_mask, ax_g_overlay, ax_g_legend):
            ax.axis("off")
        ax_g_mask.set_title("Masque GT indisponible")

    if save is not None:
        plt.savefig(save_path/f"Overlay_{img_number}.png")

    if show is not None:
        plt.show()

    plt.close()

def read_json():
    with open(cfg.DATASET/"dataset.json", 'r', encoding='utf-8') as f:
        d =  json.load(f)
    return d 


def create_overlay():

    dataset = read_json()
    print("Création des overlays...")
    with tqdm(total=len(dataset),
        unit="img",
        ncols=100,                                 
        bar_format="{l_bar}{bar} {n_fmt}/{total_fmt}") as pbar: 

        for i,d in enumerate(dataset):
            fname = f"Overlay_{d['id']}.png"
            pbar.set_description_str(f"{i}/{len(dataset)} · {os.path.basename(fname)}")

            mask_pred = np.array(Image.open(d["mask_pred"]))
            display_with_overlay_and_legend(d["id"], d["img"], d["mask_gt"],mask_pred, save=True, save_path=cfg.VIZ)

            pbar.update(1)

            