# Fashion Trend Intelligence — Segmentation de vêtements & reporting

Ce projet fournit un **pipeline de bout en bout** pour analyser des photos de mode avec la **Segmentation Sémantique** (modèle SegFormer via l’API Hugging Face). Il permet de **traiter des lots d’images**, **produire des masques indexés**, **générer des overlays lisibles**, puis **évaluer** la qualité (IoU/Dice, macro/micro) et la **latence**, avant de compiler un **rapport prêt à partager**.


### Ce que fait le pipeline
- **Inference** : envoie des images (*png/jpg*) au modèle SegFormer (Hugging Face Inference API) et sauvegarde les **masques prédits** (`outputs/masks_pred/`).
- **Visualisation** : crée des **overlays** colorés et une **palette** par classe (hors fond), avec des figures prêtes pour les slides (`outputs/viz/`, `reports/slides/`).
- **Évaluation** : calcule **IoU/Dice par classe**, **moyennes macro/micro** (hors background), **Pixel Accuracy** et **IC95** de la mIoU (bootstrap).
- **Latence & coût** : mesure **p50/p95 latence** et propose une **estimation de coût** par volume d’images.
- **Rapport automatique** : assemble tableaux/graphes/exemples (pires, médianes, meilleurs) dans un **Markdown** reproductible (`reports/slides/EVALUATION_REPORT.md`).


> Installation simple (Conda ou `venv`), scripts prêts à l’emploi :  
> `test_api`, `segment_one`, `segment_batch`, `create_report`, `evaluate_latency`.


## Aperçu visuel

![Exemple overlay](./reports/slides/samples/best/Overlay_21.png)

## 📄 Rapport complet

- **Markdown du rapport** : [`reports/slides/EVALUATION_REPORT.md`](./reports/slides/EVALUATION_REPORT.md)
- **Figures clés** :
  - IoU par classe : [`reports/slides/iou_par_classe.png`](./reports/slides/iou_par_classe.png)
  - Distribution mIoU : [`reports/slides/miou_distribution.png`](./reports/slides/miou_distribution.png)
  - Fréquences de classes : [`reports/slides/class_frequency.png`](./reports/slides/class_frequency.png)
  - Exemples (pires/médians/meilleurs) : [`reports/slides/samples/`](./reports/slides/samples/)


## Table des matières

- [Aperçu visuel](#aperçu-visuel)
- [Arborescence (raccourcie)](#arborescence-raccourcie)
- [Installation](#installation)
  - [Option A — Avec Conda (recommandé)](#option-a--avec-conda-recommandé)
  - [Option B — Sans Conda (environnement-virtuel-venv--pip)](#option-b--sans-conda-environnement-virtuel-venv--pip)
- [Utilisation rapide](#utilisation-rapide)
  - [Tester l’API (smoke test)](#1-tester-lapi-smoke-test)
  - [Segmenter une image — visualisation rapide](#2-segmenter-une-image--visualisation-rapide)
  - [Segmenter un lot dimages](#3-segmenter-un-lot-dimages)
  - [Générer--mettre-à-jour-le-rapport-complet](#4-générer--mettre-à-jour-le-rapport-complet)
  - [Mesurer la latence de lAPI (optionnel)](#5-mesurer-la-latence-de-lapi-optionnel)
- [Configuration](#configuration)
- [Conseils & Dépannage](#conseils--dépannage)
- [Licence / Droits](#licence--droits)
- [Roadmap courte](#roadmap-courte)

---





## Arborescence (raccourcie)
```
.
├─ .env                         # secrets (HF_TOKEN, MODEL_ID)
├─ environment.yml              # environnement Conda
├─ pyproject.toml               # paquet Python (src/fashion_trend_intel)
├─ src/fashion_trend_intel/     # package (config, api, preprocess, postprocess, visualize, metrics...)
├─ scripts/
│  ├─ test_api.py               # smoke test API HF
│  ├─ segment_one.py            # 1 image → overlay
│  ├─ segment_batch.py          # lot d’images → masks_pred + dataset.json
│  ├─ create_report.py          # orchestre toutes les étapes & met à jour le rapport
│  └─ evaluate_latency.py       # mesure latence API → latency.csv + summary.json
├─ data/
│  ├─ dataset/
│  │  ├─ dataset.json           # chemin des images
│  ├─ raw/
│  │  ├─ imgs/                  # vos images d’entrée (*.png/jpg)
│  │  └─ masks/                 # (optionnel) GT: mask_{id}.png (indices de classes)
├─ outputs/
│  ├─ masks_pred/               # masques prédits (PNG indexés)
│  ├─ viz/                      # overlays/échantillons
│  └─ metrics/                  # summary.json, per_image.csv, latence...
└─ reports/
    └─ slides/                   # figures pour le rapport + EVALUATION_REPORT.md
```

## Installation

### Option A — Avec Conda (recommandé)

#### Prérequis
- Conda/Miniconda (ou Anaconda) installé
- Python géré via Conda (le `environment.yml` cible Python 3.13)

#### Étapes

```bash
# 1) Créer puis activer l’environnement
conda env create -f environment.yml
conda activate fti

# 2) Installer le package du projet en mode dev (editable)
pip install -e .
```

#### Secrets `.env` (obligatoire)
Crée un fichier `.env` à la racine du repo :
```
HF_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
MODEL_ID=sayeed99/segformer_b3_clothes
```
- `HF_TOKEN` = ton jeton Hugging Face (ne jamais le commiter)
- `MODEL_ID` = modèle SegFormer “clothes”

---

### Option B — Sans Conda (environnement virtuel venv + pip)

#### Prérequis
- Python 3.10+ installé (3.11/3.12 OK)
- Windows : coche “Add Python to PATH” à l’installation

#### Étapes

```bash
# 1) Créer et activer un venv à la racine du repo
python -m venv .venv

# Activer le venv
# - Windows PowerShell :
.venv\Scripts\Activate.ps1
# - macOS / Linux :
source .venv/bin/activate

# 2) Mettre pip à jour puis installer le package du projet
python -m pip install -U pip
pip install -e .
```

*(Optionnel) Si tu préfères passer par `requirements.txt` :*
```bash
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

#### Secrets `.env` (obligatoire)
Crée un fichier `.env` à la racine du repo :
```
HF_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
MODEL_ID=sayeed99/segformer_b3_clothes
```

---

## Utilisation

### 1) Tester l’API (smoke test)
python scripts/test_api.py

### 2) Segmenter une image — visualisation rapide
```bash
python scripts/segment_one.py
```
Charge 1 image, envoie à l’API, récupère le masque, affiche/sauvegarde l’overlay.

### 3) Segmenter un lot d’images
```bash
python scripts/segment_batch.py
```
Itère sur `data/raw/imgs/`, enregistre les masques prédits dans `outputs/masks_pred/`, construit `data/processed/dataset.json`, sauvegarde overlays dans `outputs/viz/`.

### 4) Générer / mettre à jour le rapport complet
```bash
python scripts/create_report.py
```
- Évaluation : IoU/Dice par classe, macro/micro, pixel acc, ,Bootstrap CI95 (mIoU image-wise) → `outputs/metrics/summary.json`, `outputs/metrics/per_image.csv`
- Graphes : IoU par classe, distribution mIoU, fréquences de classe → `reports/slides/*.png`
- Exemples overlays → `reports/slides/samples/`
- Rapport Markdown final → `reports/slides/EVALUATION_REPORT.md`

### 5) Mesurer la latence de l’API
```bash
python scripts/evaluate_latency.py
```
Appelle l’API sur un échantillon → écrit `outputs/metrics/latency.csv`, produit `outputs/metrics/latency_summary.json`.

## Configuration

La plupart des paramètres sont dans `src/fashion_trend_intel/config.py` (via `cfg`) :
- API_URL, HEADERS (construits avec `.env`)
- TIMEOUT, PAUSE_SECONDS, MAX_RETRIES
- Chemins : DATA_RAW, DATA_PROCESSED, MASKS_PRED, VIZ, METRICS_DIR, …
- CLASS_MAPPING, CUSTOM_COLORMAP, INDEX_TO_NAME, etc.

## Conseils & Dépannage

- **Chemins relatifs vs absolus** : privilégie des liens relatifs à `reports/slides/` pour le Markdown.
- **Content-Type** : seules des images png/jpeg passent à l’API.
- **Erreurs API 429/503/500** : le client effectue des retries avec pause.
- **Matplotlib** : ferme les figures après sauvegarde (`plt.close()`).
- **Windows** : utilise `/` ou `Path(...).as_posix()` pour les chemins dans le Markdown.

## Licence / Droits

Vérifie les conditions d’utilisation du modèle Hugging Face et les aspects RGPD/AI Act si tu traites des images de personnes.

## Roadmap courte

- Nettoyage/équilibrage des GT pour les classes rares (belt/scarf/shoes).
- Post-process morphologique (suppression des îlots minuscules).
- Fine-tuning SegFormer-B3/B4 sur vos données.
- Tableau de bord : suivi mIoU, latence p50/p95, coûts.
