# SAER — DCGAN | Exécution Locale (CPU)

Entraînement du DCGAN sur un shard Arrow unique en local, sans GPU.

---

## Prérequis

- Windows 10/11
- Python 3.10+ (testé sur Python 3.14)
- PowerShell 5+

---

## Structure du projet

```
projet_local_saer/
├── data/
│   └── ffhq256_local/
│       └── data-00000-of-00016.arrow   ← à placer manuellement
├── utils/
│   ├── loader.py                        ← FFHQDataset (PyTorch Dataset)
│   ├── metrics.py                       ← calcul du FID
│   └── visualizer.py                   ← show_grid, plot_losses
├── Saer/
│   ├── config.py                        ← LocalConfig / RunPodConfig
│   ├── model.py                         ← Generator + Discriminator
│   ├── train.py                         ← boucle d'entraînement
│   ├── notebook.ipynb                   ← notebook de validation locale
│   ├── api/
│   │   └── serve.py                     ← API Flask /generate
│   └── outputs/
│       ├── checkpoints/                 ← poids sauvegardés (.pth)
│       ├── generated_images/            ← grilles d'images par epoch
│       └── metrics/                     ← courbes de perte
├── requirements.txt
└── README_local.md
```

---

## Installation

### 1. Générer la structure du projet

Ouvre PowerShell dans le dossier `Projet_DeepLearning/` :

```powershell
powershell -ExecutionPolicy Bypass -File ".\setup_saer.ps1"
```

### 2. Placer le fichier de données

Copie `data-00000-of-00016.arrow` dans :

```
projet_local_saer/data/ffhq256_local/
```

### 3. Installer les dépendances

```powershell
cd projet_local_saer
pip install -r requirements.txt
```

---

## Entraînement

```powershell
cd Saer
python train.py
```

Ce que tu vois pendant l'entraînement :

```
[Config] Mode : local | Image : 64px | Latent : 100 | Batch : 32 | Device : cpu
[FFHQDataset] 4375 images chargées
Epoch 1/5 | Batch 0/136 | G: 0.6931 | D: 0.6931
Epoch 1/5 | Batch 50/136 | G: 0.8245 | D: 0.5312
...
[Checkpoint] outputs/checkpoints/dcgan_epoch1.pth
```

**Durée estimée** : ~15–30 min par epoch sur CPU selon la machine.

---

## Configuration

Le mode s'ajuste dans `Saer/config.py` :

```python
MODE = "local"   # "local" ou "runpod"
```

| Paramètre    | Valeur locale |
|--------------|---------------|
| `IMG_SIZE`   | 64 px         |
| `LATENT_DIM` | 100           |
| `BATCH_SIZE` | 32            |
| `EPOCHS`     | 5             |
| `LR_G / LR_D`| 0.0002        |
| `DEVICE`     | cpu           |

---

## Notebook de validation

```powershell
cd Saer
jupyter notebook notebook.ipynb
```

Le notebook couvre dans l'ordre :

- Vérification du dataset (forme des tenseurs, exemples réels)
- Inspection de l'architecture (nombre de paramètres, forward pass)
- Lancement de l'entraînement via `train()`
- Visualisation des courbes de perte
- Génération d'images depuis un checkpoint
- Calcul du score FID (optionnel, lent sur CPU)

---

## Génération d'images après entraînement

```python
import torch, glob
from Saer.model  import Generator
from Saer.config import cfg

G = Generator(cfg.LATENT_DIM, cfg.IMG_SIZE)
state = torch.load("outputs/checkpoints/dcgan_epoch5.pth", map_location="cpu")
G.load_state_dict(state["G"])
G.eval()

z = torch.randn(16, cfg.LATENT_DIM, 1, 1)
with torch.no_grad():
    fake = G(z)
```

---

## API Flask

```powershell
cd Saer/api
python serve.py
```

Endpoint disponible :

| Route       | Méthode | Description                        |
|-------------|---------|------------------------------------|
| `/generate` | POST    | Génère n images (retourne base64)  |
| `/health`   | GET     | Vérifie que l'API est active       |

Exemple de requête :

```bash
curl -X POST http://localhost:5003/generate \
     -H "Content-Type: application/json" \
     -d '{"n": 4}'
```

---

## Fichiers clés modifiés par rapport au script .ps1 original

| Fichier                  | Modification                                              |
|--------------------------|-----------------------------------------------------------|
| `utils/loader.py`        | Nouveau — `FFHQDataset` (remplace `dataset_loader.py`)    |
| `Saer/config.py`         | Réécriture — interface `cfg.ATTRIBUT` (classes Python)    |
| `utils/visualizer.py`    | `show_grid()` remplace `show_real_samples()`              |
| `Saer/train.py`          | Adapté — utilise `FFHQDataset` et `cfg.ATTRIBUT`          |

---

## Limitations connues

- Un seul shard de 4 375 images (sur 70 000 disponibles) — suffisant pour valider l'architecture, pas pour obtenir un bon FID.
- Pas de GPU — entraînement lent, résultats visuels limités après 5 epochs.
- Pour un entraînement complet, passer sur RunPod (voir `README_runpod.md`).
