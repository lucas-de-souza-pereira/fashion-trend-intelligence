# {title}

_Date du run : {run_date}_

## 1) Résumé exécutif

- **Jeu évalué :** {used_images}/{total_images} images (ignorées : {skipped_images})
- **mIoU (macro, hors BG)** : **{macro_miou_pct}%**
- **Dice (macro, hors BG)** : **{macro_dice_pct}%**
- **IoU (micro, hors BG)** : **{micro_iou_pct}%**
- **Pixel accuracy** : **{pixel_acc_pct}%**
- **Stabilité mIoU image-wise** : moyenne **{miou_mean_pct}%**, écart-type **{miou_std_pct}%**, P10–P90 **{miou_p10_pct}%–{miou_p90_pct}%**
- {ci95_block}

> **Lecture rapide :** {exec_summary_comment}

---

## 2) IoU par classe (hors Background)

![IoU par classe]({iou_by_class_chart})

> **Légende** : barre = IoU, annotation = support (nb d’images contenant la classe).

### Détails par classe

{per_class_table}

---

## 3) Exemples visuels (pires / médians / meilleurs)

### 3.1 — Vue mosaïque 3×3
> Pires (rang bas), **Médians**, Meilleurs (rang haut).  
> _Si vous préférez les 9 images séparées, voir §3.2._
> _Pour voir les overlays avec comparatifs aller dans reports/slides/samples_

![Mosaïque 3×3]({examples_grid})

### 3.2 — 9 exemples individuels

| Pire #1 | Pire #2 | Pire #3 |
|:--:|:--:|:--:|
| <img src="{worst1_img}" width="300"/> | <img src="{worst2_img}" width="300"/> | <img src="{worst3_img}" width="300"/> |
| {worst1_caption} | {worst2_caption} | {worst3_caption} |

| Médian #1 | Médian #2 | Médian #3 |
|:--:|:--:|:--:|
| <img src="{median1_img}" width="300"/> | <img src="{median2_img}" width="300"/> | <img src="{median3_img}" width="300"/> |
| {median1_caption} | {median2_caption} | {median3_caption} |

| Meilleur #1 | Meilleur #2 | Meilleur #3 |
|:--:|:--:|:--:|
| <img src="{best1_img}" width="300"/> | <img src="{best2_img}" width="300"/> | <img src="{best3_img}" width="300"/> |
| {best1_caption} | {best2_caption} | {best3_caption} |

---

## 4) Stabilité & couverture

**Distribution mIoU par image (hors BG)**  
![Distribution mIoU]({miou_distribution_chart})

**Couverture / fréquence des classes (GT)**  
![Fréquence des classes]({class_frequency_chart})

**Analyse courte** : {stability_comment}

---

## 5) Latence & coût (500 000 images / 30 jours)

| Centile | Latence (s) | Coût / image ($) | Total 30 j ($) | / jour ($) |
|:--|--:|--:|--:|--:|
| p50 | {cost_p50_sec} | {cost_p50_img} | {cost_p50_total} | {cost_p50_day} |
| mean | {cost_mean_sec} | {cost_mean_img} | {cost_mean_total} | {cost_mean_day} |
| p95 | {cost_p95_sec} | {cost_p95_img} | {cost_p95_total} | {cost_p95_day} |

> **Hypothèse** : tarif serverless = {serverless_rate}$/s.  
> **Note** : prévoir une marge (+{cost_buffer_pct}%) pour cold starts / retries.

---

## 6) Conclusion & recommandations

### Ce qui fonctionne bien
{strengths_bullets}

### Points de vigilance
{risks_bullets}

### Prochaines étapes concrètes
{next_steps_bullets}

---

## Annexe — Définitions des métriques

- **IoU (Intersection over Union)** : aire(intersection) / aire(union) pour une classe donnée.  
- **mIoU macro** : moyenne simple des IoU **par classe** (hors BG).  
- **IoU micro** : calculé au niveau **pixel global** (pondéré par la taille des régions).  
- **Dice** : 2·TP / (2·TP + FP + FN) ; corrélé à l’IoU, plus optimiste.  
- **Pixel accuracy** : pourcentage de pixels correctement classés (hors calibrage de classes).

