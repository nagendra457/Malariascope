# Malaria Parasite Classification using Deep Learning and Image Processing
*Project report template. Replace the bracketed items with your own results and cite sources you have actually read.*

## 1. Abstract
Malaria diagnosis by microscopy is slow and depends on operator skill. This project builds an automated classifier for thin-smear cell images (Parasitized vs Uninfected) using an OpenCV preprocessing pipeline and five CNN models, compares them on a held-out test set, and serves the best models through a web application with Grad-CAM explanations. Best model: [name], F1 [x], recall [x].

## 2. Problem statement and objectives
- Classify individual blood-cell images as Parasitized or Uninfected.
- Compare a custom CNN against transfer-learning models on accuracy, recall, F1, AUC, size and speed.
- Provide an interface for upload, prediction, explanation and model comparison.

## 3. Literature survey
[Add 5-8 papers you have read on CNN-based malaria detection, transfer learning and Grad-CAM, one paragraph each.]

## 4. Dataset
NIH/NLM thin-smear cell images (27,558 cells, balanced classes). Stratified 70/15/15 split, seed 42. Split is by image, not patient.

## 5. Methodology
1. **Preprocessing** (`backend/preprocess.py`): CLAHE on LAB lightness, 3x3 Gaussian blur, resize (128 px), ImageNet normalisation.
2. **Augmentation** (train only): horizontal/vertical flips, 90-degree rotations, brightness jitter 0.9-1.1.
3. **Models** (`backend/models.py`): Custom 4-block CNN (BatchNorm, dropout 0.4); ResNet-18, MobileNetV2, EfficientNet-B0, DenseNet-121 pretrained on ImageNet and fine-tuned.
4. **Training**: AdamW (lr 1e-3 custom CNN, 3e-4 pretrained; wd 1e-4), cosine schedule, cross-entropy, best-validation-accuracy checkpoint.
5. **Evaluation**: accuracy, precision, recall, F1, ROC-AUC, confusion matrix (Parasitized = positive), parameters, latency, training time.
6. **Explainability**: Grad-CAM on each model's last convolutional stage.

## 6. System architecture
Browser (frontend/index.html) -> FastAPI (`/api/predict`, `/api/results`, `/api/models`) -> preprocessing -> PyTorch models -> probabilities, ensemble average, Grad-CAM.

## 7. Results
[Paste `results/report.md` and `results/comparison.png`. Discuss: best model, recall vs precision trade-off, size/speed vs accuracy, confusion-matrix errors, Grad-CAM observations.]

## 8. Limitations
- Image-level split can inflate scores; no patient IDs available.
- Single-cell crops from one dataset; not tested on full smears, other stains or microscopes.
- Not clinically validated.

## 9. Conclusion and future work
[Summarise findings.] Future work: patient-level splits, external validation, whole-smear detection (YOLO/Faster R-CNN), model quantisation for mobile.
