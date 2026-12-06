
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from train import collect, DS
from backend.models import build_model, CLASSES


ROOT = Path(__file__).resolve().parent

# The five classifiers used in the research comparison.
ENSEMBLE_MODELS = [
    "custom_cnn",
    "resnet18",
    "resnet50",
    "mobilenet_v2",
    "efficientnet_b0",
]


def evaluate_model(name, test_items, device, batch_size):
    checkpoint_path = ROOT / "models" / f"{name}.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    saved_classes = checkpoint["classes"]
    if saved_classes != CLASSES:
        raise ValueError(
            f"Class order mismatch in {name}: {saved_classes}"
        )

    image_size = checkpoint["size"]

    # Rebuild architecture without downloading pretrained weights.
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()

    # Same preprocessing and no augmentation as the original test set.
    dataset = DS(test_items, image_size, train=False)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    all_probabilities = []
    all_labels = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            probabilities = torch.softmax(
                model(images), dim=1
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )
            all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_probabilities)
    labels = np.concatenate(all_labels)

    print(
        f"{name}: evaluated {len(labels)} images "
        f"using image size {image_size}"
    )

    return probabilities, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Recreating original test split...")

    # Recreate exactly the original stratified split.
    items = collect(args.data, 0)
    labels = [label for _, label in items]

    train_items, temporary_items = train_test_split(
        items,
        test_size=0.30,
        stratify=labels,
        random_state=42
    )

    validation_items, test_items = train_test_split(
        temporary_items,
        test_size=0.50,
        stratify=[label for _, label in temporary_items],
        random_state=42
    )

    print("Total images:", len(items))
    print("Test images:", len(test_items))

    if len(test_items) != 4134:
        raise ValueError(
            "Expected 4134 test images, but found "
            f"{len(test_items)}. Check the dataset and original split."
        )

    model_probabilities = []
    reference_labels = None

    # Evaluate all five saved classifiers.
    for name in ENSEMBLE_MODELS:
        probabilities, current_labels = evaluate_model(
            name,
            test_items,
            device,
            args.batch
        )

        if reference_labels is None:
            reference_labels = current_labels
        elif not np.array_equal(reference_labels, current_labels):
            raise ValueError("Test label ordering does not match.")

        model_probabilities.append(probabilities)

    # Soft voting: arithmetic mean of class probabilities.
    ensemble_probabilities = np.mean(
        np.stack(model_probabilities, axis=0),
        axis=0
    )

    actual = reference_labels
    predicted = ensemble_probabilities.argmax(axis=1)

    # Parasitized is class 0 and is treated as the positive class.
    actual_positive = (actual == 0).astype(int)
    predicted_positive = (predicted == 0).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(actual_positive, predicted_positive)
        ),
        "precision": float(
            precision_score(
                actual_positive,
                predicted_positive,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                actual_positive,
                predicted_positive,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                actual_positive,
                predicted_positive,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                actual_positive,
                ensemble_probabilities[:, 0]
            )
        )
    }

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).tolist()

    result = {
        "name": "soft_voting_ensemble",
        "method": "Arithmetic mean of five models' softmax probabilities",
        "models": ENSEMBLE_MODELS,
        "test_images": len(actual),
        "classes": CLASSES,
        "positive_class": "Parasitized",
        "metrics": metrics,
        "confusion_matrix": matrix
    }

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    output_path = results_dir / "ensemble.json"

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print("\nENSEMBLE TEST RESULTS")
    print("---------------------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(matrix))

    print("\nSaved results to:", output_path)


if __name__ == "__main__":
    main()
