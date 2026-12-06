# Malaria parasite classification (deep learning + image processing)

Classifies blood-cell images as **Parasitized** or **Uninfected**, compares 5 CNNs, and serves a web app (FastAPI backend + HTML/CSS/JS frontend) with Grad-CAM explanations.

```
run.py                  start the app (python run.py)
train.py                train + evaluate all models -> models/*.pt, results/*.json
compare.py              results/report.md + results/comparison.png
train_colab.ipynb       train on a free Colab GPU instead of your PC
backend/                app.py (API) · preprocess.py (OpenCV) · models.py · gradcam.py
frontend/               index.html · style.css · app.js
data/                   put the dataset here
REPORT.md               project report template
.vscode/launch.json     F5 run/train configurations
```

## Run in VS Code (Windows / macOS / Linux)
Needs Python 3.9–3.12 and the VS Code Python extension.

1. **File > Open Folder** and choose `malaria-classification`.
2. Open a terminal (**Terminal > New Terminal**) and create the environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows      |  source venv/bin/activate   # macOS/Linux
   pip install -r requirements.txt
   ```
   If VS Code asks for an interpreter: Ctrl+Shift+P > *Python: Select Interpreter* > choose the `venv` one.
3. **Get the dataset.** Download "Cell Images for Detecting Malaria" from Kaggle (`iarunava/cell-images-for-detecting-malaria`), unzip it into `data/` so folders named `Parasitized` and `Uninfected` exist somewhere under `data/`. Or with the Kaggle CLI:
   ```bash
   pip install kaggle
   kaggle datasets download -d iarunava/cell-images-for-detecting-malaria -p data --unzip
   ```
4. **Smoke test (2–5 min):** `python train.py --limit 300 --epochs 1 --workers 0`
5. **Full training:** `python train.py --epochs 8 --workers 0` (CPU: several hours; use `train_colab.ipynb` for a GPU), then `python compare.py`.
6. **Start the app:** `python run.py` (or press F5 > *Run web app*) and open http://localhost:8000.
7. In the app: upload any image from `data/**/Parasitized` or `Uninfected`, pick a model, click **Classify image**. The **Compare models** tab fills from `results/`.

Without trained models the app still runs and shows the image-processing view.

## Options
`--models resnet18,custom_cnn` · `--img-size 128` · `--batch 64` · `--no-pretrained` (offline) · `--limit N` (images per class)

## Troubleshooting
- `ModuleNotFoundError: backend` – run commands from the project root folder.
- Training hangs on Windows – keep `--workers 0`.
- `No images found` – check folder names are exactly `Parasitized` and `Uninfected`.
- Pretrained weights download on first use (internet needed); offline use `--no-pretrained`.
- Charts/fonts need internet (CDN); the app works without them, minus charts.
- Docker: `docker build -t malaria . && docker run -p 8000:8000 malaria` (mount `models/` and `results/` as volumes).

## Notes
- Metrics use Parasitized as the positive class, computed on a held-out 15% test set; duplicates in the Kaggle zip are removed before splitting.
- The split is by image, not patient (no patient IDs), so scores can be optimistic.
- No weights or results are bundled. Educational/research use only, not a medical device.
