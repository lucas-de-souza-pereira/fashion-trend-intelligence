# Évaluation Segmentation Vêtements

_Date du run : 1759241359.0669913_

## 1) Résumé exécutif

- **Jeu évalué :** 50/50 images (ignorées : 0)
- **mIoU (macro, hors BG)** : **63.23%**
- **Dice (macro, hors BG)** : **74.20%**
- **IoU (micro, hors BG)** : **74.17%**
- **Pixel accuracy** : **96.16%**
- **Stabilité mIoU image-wise** : moyenne **56.71%**, écart-type **10.49%**, P10–P90 **45.1%–70.6%**
- **IC95** mIoU image-wise : **[53.77%; 59.72%]**

> **Lecture rapide :** Niveau global **solide** (mIoU macro 63.23%), stabilité correcte (σ=10.49%) ; les pires cas restent au-dessous de 45.1% de mIoU.

---

## 2) IoU par classe (hors Background)

![IoU par classe](iou_par_classe.png)

> **Légende** : barre = IoU, annotation = support (nb d’images contenant la classe).

### Détails par classe

| Classe | IoU | Support |
|---|---:|---:|
| Skirt | 94.3% | 10 |
| Pants | 91.2% | 35 |
| Upper-clothes | 88.7% | 41 |
| Hat | 85.7% | 13 |
| Face | 83.9% | 50 |
| Scarf | 81.9% | 3 |
| Hair | 80.6% | 46 |
| Dress | 80.5% | 13 |
| Bag | 73.8% | 24 |
| Sunglasses | 70.4% | 13 |
| Belt | 56.2% | 10 |
| Left-leg | 42.7% | 29 |
| Left-arm | 34.7% | 43 |
| Right-arm | 34.3% | 47 |
| Left-shoe | 31.4% | 44 |
| Right-leg | 24.4% | 31 |
| Right-shoe | 20.4% | 47 |

---

## 3) Exemples visuels (pires / médians / meilleurs)

### 3.1 — Vue mosaïque 3×3
> Pires (rang bas), **Médians**, Meilleurs (rang haut).  
> _Si vous préférez les 9 images séparées, voir §3.2._
> _Pour voir les overlays avec comparatifs aller dans reports/slides/samples_

![Mosaïque 3×3](qual_examples_grid.png)

### 3.2 — 9 exemples individuels

| Pire #1 | Pire #2 | Pire #3 |
|:--:|:--:|:--:|
| <img src="samples/worst1_overlay_id26.png" width="300"/> | <img src="samples/worst2_overlay_id34.png" width="300"/> | <img src="samples/worst3_overlay_id39.png" width="300"/> |
| id 26 — mIoU 36.3% — image_26 | id 34 — mIoU 38.9% — image_34 | id 39 — mIoU 40.2% — image_39 |

| Médian #1 | Médian #2 | Médian #3 |
|:--:|:--:|:--:|
| <img src="samples/median1_overlay_id48.png" width="300"/> | <img src="samples/median2_overlay_id4.png" width="300"/> | <img src="samples/median3_overlay_id18.png" width="300"/> |
| id 48 — mIoU 55.1% — image_48 | id 4 — mIoU 55.2% — image_4 | id 18 — mIoU 57.1% — image_18 |

| Meilleur #1 | Meilleur #2 | Meilleur #3 |
|:--:|:--:|:--:|
| <img src="samples/best1_overlay_id21.png" width="300"/> | <img src="samples/best2_overlay_id43.png" width="300"/> | <img src="samples/best3_overlay_id37.png" width="300"/> |
| id 21 — mIoU 79.7% — image_21 | id 43 — mIoU 75.2% — image_43 | id 37 — mIoU 74.4% — image_37 |

---

## 4) Stabilité & couverture

**Distribution mIoU par image (hors BG)**  
![Distribution mIoU](miou_distribution.png)

**Couverture / fréquence des classes (GT)**  
![Fréquence des classes](class_frequency.png)

**Analyse courte** : mIoU moyenne **56.71%**, σ **10.49%**, P10–P90 **45.1%–70.6%**.

---

## 5) Latence & coût (500 000 images / 30 jours)

| Centile | Latence (s) | Coût / image ($) | Total 30 j ($) | / jour ($) |
|:--|--:|--:|--:|--:|
| p50 | 1.182 | $0.00014188 | $70.94 | $2.36 |
| mean | 1.284 | $0.00015406 | $77.03 | $2.57 |
| p95 | 1.402 | $0.00016829 | $84.15 | $2.80 |

> **Hypothèse** : tarif serverless = 0.00012$/s.  
> **Note** : prévoir une marge (+20%%) pour cold starts / retries.

---

## 6) Conclusion & recommandations

### Ce qui fonctionne bien
- **Hat** : IoU 85.7% (n=13)
- **Hair** : IoU 80.6% (n=46)
- **Upper-clothes** : IoU 88.7% (n=41)
- **Skirt** : IoU 94.3% (n=10)
- **Pants** : IoU 91.2% (n=35)
- **Dress** : IoU 80.5% (n=13)
- **Face** : IoU 83.9% (n=50)
- **Scarf** : IoU 81.9% (n=3)

### Points de vigilance
- **Belt** : IoU 56.2% (n=10) — classe rare ou ambiguë
- **Left-shoe** : IoU 31.4% (n=44) — classe rare ou ambiguë
- **Right-shoe** : IoU 20.4% (n=47) — classe rare ou ambiguë
- **Left-leg** : IoU 42.7% (n=29) — classe rare ou ambiguë
- **Right-leg** : IoU 24.4% (n=31) — classe rare ou ambiguë
- **Left-arm** : IoU 34.7% (n=43) — classe rare ou ambiguë
- **Right-arm** : IoU 34.3% (n=47) — classe rare ou ambiguë
- **Scarf** : IoU 81.9% (n=3) — classe rare ou ambiguë

### Prochaines étapes concrètes
- Vérifier/renforcer l’annotation des classes faibles (support < 5).
- Normaliser la taille d’entrée pour stabiliser la latence.
- Rapporter la mIoU image-wise en plus de la macro pour suivre les cas difficiles.
- Prévoir +20% de marge coût pour cold starts / retries.

---

## Annexe — Définitions des métriques

- **IoU (Intersection over Union)** : aire(intersection) / aire(union) pour une classe donnée.  
- **mIoU macro** : moyenne simple des IoU **par classe** (hors BG).  
- **IoU micro** : calculé au niveau **pixel global** (pondéré par la taille des régions).  
- **Dice** : 2·TP / (2·TP + FP + FN) ; corrélé à l’IoU, plus optimiste.  
- **Pixel accuracy** : pourcentage de pixels correctement classés (hors calibrage de classes).

