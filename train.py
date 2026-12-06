"""Train + evaluate + compare several models on the NIH malaria cell-image dataset.
Usage: python train.py --data data --models all --epochs 8 --img-size 128
"""
import argparse, json, random, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from backend.preprocess import to_tensor
from backend.models import MODEL_NAMES, CLASSES, build_model

ROOT = Path(__file__).resolve().parent



def augment(img):
    if random.random() < .5: img = img[:, ::-1]
    if random.random() < .5: img = img[::-1]
    img = np.rot90(img, random.randint(0, 3))
    img = np.clip(img.astype(np.float32) * random.uniform(.9, 1.1), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


class DS(Dataset):
    def __init__(self, items, size, train):
        self.items, self.size, self.train = items, size, train

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        if self.train: img = augment(img)
        return to_tensor(img, self.size), y


def collect(data, limit):
    items = []
    for label, cls in enumerate(CLASSES):
        seen, files = set(), []  # de-duplicate: the Kaggle zip contains the images twice (would leak into test set)
        for p in sorted(Path(data).rglob(f"{cls}/*")):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name not in seen:
                seen.add(p.name); files.append(p)
        if limit: random.Random(0).shuffle(files); files = files[:limit]
        items += [(p, label) for p in files]
    if not items: raise SystemExit(f"No images found under '{data}'. See README (dataset section).")
    return items


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); P, Y = [], []
    for x, y in loader:
        P.append(torch.softmax(model(x.to(dev)), 1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def train_model(name, a, loaders, dev):
    tl, vl, te = loaders
    model = build_model(name, not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr or (1e-3 if name == "custom_cnn" else 3e-4), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    crit = nn.CrossEntropyLoss(); hist = []; best = (-1, None); t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tot = n = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        P, Y = predict(model, vl, dev); acc = float((P.argmax(1) == Y).mean())
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_acc": acc})
        if acc > best[0]: best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"[{name}] epoch {ep+1}/{a.epochs} loss {tot/n:.4f} val_acc {acc:.4f}", flush=True)
    train_time = time.time() - t0
    model.load_state_dict(best[1])
    P, Y = predict(model, te, dev)
    pred = P.argmax(1); ypos = (Y == 0).astype(int); ppos = (pred == 0).astype(int)  # Parasitized = positive
    fpr, tpr, _ = roc_curve(ypos, P[:, 0])
    idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
    x1 = te.dataset[0][0].unsqueeze(0).to(dev); model.eval()
    with torch.no_grad():
        for _ in range(5): model(x1)
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(30): model(x1)
        if dev.type == "cuda": torch.cuda.synchronize()
        lat = (time.perf_counter() - t) / 30 * 1000
    res = {
        "name": name, "device": str(dev), "img_size": a.img_size, "epochs": a.epochs,
        "params": sum(p.numel() for p in model.parameters()), "train_time_s": round(train_time, 1),
        "latency_ms": round(lat, 2), "best_val_acc": best[0],
        "metrics": {"accuracy": accuracy_score(ypos, ppos), "precision": precision_score(ypos, ppos, zero_division=0),
                    "recall": recall_score(ypos, ppos, zero_division=0), "f1": f1_score(ypos, ppos, zero_division=0),
                    "roc_auc": roc_auc_score(ypos, P[:, 0])},
        "confusion_matrix": confusion_matrix(Y, pred, labels=[0, 1]).tolist(),  # rows=actual, cols=predicted
        "roc": {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()}, "history": hist,
    }
    (ROOT / "models").mkdir(exist_ok=True); (ROOT / "results").mkdir(exist_ok=True)
    torch.save({"state": best[1], "size": a.img_size, "classes": CLASSES}, ROOT / "models" / f"{name}.pt")
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(res))
    print(f"[{name}] test: " + ", ".join(f"{k} {v:.4f}" for k, v in res["metrics"].items()), flush=True)


def summarize():
    rs = [json.loads(p.read_text()) for p in (ROOT / "results").glob("*.json") if p.stem != "summary"]
    rs.sort(key=lambda r: r["metrics"]["f1"], reverse=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps({"models": rs}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--models", default="all")
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=0.0, help="0 = auto (1e-3 custom CNN, 3e-4 pretrained)")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--limit", type=int, default=0,
                    help="max images per class (quick test runs)")
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = collect(a.data, a.limit); y = [l for _, l in items]
    tr, tmp = train_test_split(items, test_size=.3, stratify=y, random_state=a.seed)
    va, te = train_test_split(tmp, test_size=.5, stratify=[l for _, l in tmp], random_state=a.seed)
    print(f"device {dev} | train {len(tr)} val {len(va)} test {len(te)}")
    mk = lambda it, t, sh: DataLoader(DS(it, a.img_size, t), batch_size=a.batch, shuffle=sh, num_workers=a.workers)
    loaders = (mk(tr, True, True), mk(va, False, False), mk(te, False, False))
    for name in (MODEL_NAMES if a.models == "all" else a.models.split(",")):
        train_model(name, a, loaders, dev); summarize()
    summarize(); print("Done. Start the app: uvicorn backend.app:app --port 8000")
