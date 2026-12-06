"""Grad-CAM: shows which image regions drove the predicted class."""

import cv2
import numpy as np
import torch


def _target(model, name):
    return {
        # Custom CNN
        "custom_cnn": lambda: model.features[3][5],

        # ResNet models
        "resnet18": lambda: model.layer4[-1],
        "resnet50": lambda: model.layer4[-1],

        # MobileNet
        "mobilenet_v2": lambda: model.features[-1],

        # EfficientNet
        "efficientnet_b0": lambda: model.features[-1],

        # DenseNet
        "densenet121": lambda: model.features.denseblock4,
    }[name]()


def gradcam(model, name, x, class_idx, rgb):
    """
    Generate Grad-CAM visualization.

    Parameters:
        model: loaded PyTorch model
        name: model name
        x: 1xCxHxW tensor on model device
        class_idx: predicted class index
        rgb: uint8 HxWx3 original image

    Returns:
        RGB image with Grad-CAM heatmap overlay.
    """

    store = {}

    def fwd(_, __, out):
        store["a"] = out

        out.register_hook(
            lambda g: store.__setitem__("g", g)
        )

    # Find target layer
    target_layer = _target(model, name)

    # Register forward hook
    h = target_layer.register_forward_hook(fwd)

    try:
        model.zero_grad()

        with torch.enable_grad():
            out = model(x)

            # Backpropagate predicted class
            out[0, class_idx].backward()

    finally:
        h.remove()

    # Get gradients and activations
    gradients = store["g"]
    activations = store["a"]

    # Global average pooling of gradients
    weights = gradients.mean(
        (2, 3),
        keepdim=True
    )

    # Weighted combination of feature maps
    cam = torch.relu(
        (weights * activations).sum(1)
    )[0]

    # Move to CPU
    cam = cam.detach().cpu().numpy()

    # Resize CAM to original image size
    cam = cv2.resize(
        cam,
        (rgb.shape[1], rgb.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    # Normalize between 0 and 1
    cam = (
        cam - cam.min()
    ) / (
        cam.max() - cam.min() + 1e-8
    )

    # Create heatmap
    heat = cv2.applyColorMap(
        (cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    # OpenCV uses BGR, convert to RGB
    heat = heat[:, :, ::-1]

    # Blend original image + heatmap
    result = np.clip(
        0.55 * rgb + 0.45 * heat,
        0,
        255
    ).astype(np.uint8)

    return result