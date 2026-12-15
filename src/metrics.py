"""Classification + calibration metrics and post-hoc temperature scaling (CPU, numpy/torch)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, recall_score


def softmax_np(logits: np.ndarray, T: float = 1.0, b: np.ndarray | None = None) -> np.ndarray:
    z = logits / T
    if b is not None:
        z = z + np.asarray(b, dtype=np.float64)[None, :]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece_score(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(acc[sel].mean() - conf[sel].mean())
    return float(ece)


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    accs, confs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        counts.append(int(sel.sum()))
        accs.append(float((pred[sel] == y[sel]).mean()) if sel.any() else 0.0)
        confs.append(float(conf[sel].mean()) if sel.any() else 0.0)
    return {"edges": edges.tolist(), "acc": accs, "conf": confs, "count": counts}


def classification_metrics(logits: np.ndarray, y: np.ndarray, k: int, T: float = 1.0,
                           b: np.ndarray | None = None) -> dict:
    p = softmax_np(logits, T, b)
    pred = p.argmax(1)
    onehot = np.eye(k)[y]
    return {
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)),
        "per_class_recall": recall_score(y, pred, average=None, labels=list(range(k)), zero_division=0).tolist(),
        "ece": ece_score(p, y),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "brier": float(((p - onehot) ** 2).sum(1).mean()),
        "confusion": confusion_matrix(y, pred, labels=list(range(k))).tolist(),
    }


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    """Scalar T > 0 minimising validation NLL (L-BFGS on log T)."""
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(log_t), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item())


def fit_temperature_and_bias(logits: np.ndarray, y: np.ndarray, l2: float = 1e-3,
                             max_iter: int = 200) -> tuple[float, np.ndarray]:
    """Temperature T > 0 + class bias b (8 params for 7 classes) minimising val NLL + l2*||b||_2^2."""
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.long)
    k = int(logits.shape[1])
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t, bias], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(log_t) + bias.unsqueeze(0), t) + l2 * (bias ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item()), bias.detach().cpu().numpy().astype(np.float64)
