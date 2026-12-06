"""Image-processing pipeline (OpenCV). Used identically for training and inference."""
import base64
import cv2
import numpy as np

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def enhance(rgb: np.ndarray) -> np.ndarray:
    """CLAHE contrast on the L channel (LAB) followed by a light Gaussian denoise."""
    l, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return cv2.GaussianBlur(out, (3, 3), 0)


def to_tensor(rgb: np.ndarray, size: int):
    import torch
    img = cv2.resize(enhance(rgb), (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(img).float().div(255).permute(2, 0, 1)
    m = torch.tensor(MEAN).view(3, 1, 1)
    s = torch.tensor(STD).view(3, 1, 1)
    return (x - m) / s


def segment(rgb: np.ndarray):
    """Cell mask (non-black area) + Otsu threshold on green channel -> stain-dense regions.
    A visual aid only; classification is done by the CNNs."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cell = (gray > 15).astype(np.uint8)
    cell = cv2.morphologyEx(cell, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    g = rgb[:, :, 1]
    vals = g[cell > 0]
    if vals.size < 50:
        z = np.zeros_like(g)
        return z, z, 0.0, 0
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    stain = (((g < thr) & (cell > 0)).astype(np.uint8)) * 255
    stain = cv2.morphologyEx(stain, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _ = cv2.connectedComponents(stain)
    ratio = float((stain > 0).sum()) / max(int(cell.sum()), 1)
    return cell * 255, stain, ratio, n - 1


def _b64(img: np.ndarray) -> str:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def pipeline(rgb: np.ndarray, size: int = 256) -> dict:
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    enh = enhance(rgb)
    cell, stain, ratio, regions = segment(enh)
    overlay = enh.copy()
    cnts, _ = cv2.findContours(stain, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (255, 210, 0), 2)
    return {
        "stages": [
            {"name": "Original", "img": _b64(rgb)},
            {"name": "CLAHE + denoise", "img": _b64(enh)},
            {"name": "Cell mask", "img": _b64(cell)},
            {"name": "Stain-dense regions", "img": _b64(stain)},
            {"name": "Overlay", "img": _b64(overlay)},
        ],
        "stain_ratio": round(ratio, 4),
        "regions": int(regions),
    }
