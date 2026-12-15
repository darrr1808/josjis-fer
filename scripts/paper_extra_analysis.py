"""Step 2: Zero-training extra analyses for the UG-DSF experiments.

Outputs:
  reports/extra_analysis.json
  reports/extra_analysis.md
  reports/figures/fig_confusion_matrix.{png,pdf}
  reports/figures/fig_geo_importance.{png,pdf}
  reports/figures/fig_gradcam_grid.{png,pdf}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, recall_score  # noqa: E402

from src import checkpoint as ck  # noqa: E402
from src.config import load_config, repo_path  # noqa: E402
from src.data import GeoScaler, RafDataset, attach_features, load_features, make_loader, make_splits  # noqa: E402
from src.models import build_model  # noqa: E402
from src.mp_features import BLENDSHAPE_NAMES, GEO_NAMES  # noqa: E402
from src.stress import apply_condition  # noqa: E402

CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
FIVE_CLASS_IDXS = [0, 3, 4, 5, 6]
FIVE_CLASS_NAMES = [CLASSES[i] for i in FIVE_CLASS_IDXS]
ALL_FEAT_NAMES = BLENDSHAPE_NAMES + GEO_NAMES
SEEDS = [42, 43, 44]
FIG = ROOT / "reports" / "figures"


def _save_pub(fig, stem: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _mean_std_str(vals: list[float], scale: float = 100.0) -> str:
    a = np.asarray(vals, dtype=float) * scale
    return f"{a.mean():.2f}" if len(a) == 1 else f"{a.mean():.2f} ± {a.std(ddof=1):.2f}"


# ------------------------------------------------------------------ 1. 7-class recall, confusion & 5-class subset
def run_5class_and_confusion() -> dict:
    exps = [
        "e1_resnet18_rgb",
        "e1_resnet18_darkaug",
        "e3_mod_resnet18_rgb",
        "e4_concat_balanced",
        "e5_ug_dsf",
        "e5_ug_dsf_v2",
    ]
    out = {}
    cm_store = {}
    for exp in exps:
        accs5, f1s5, accs7, f1s7 = [], [], [], []
        recalls_7 = []
        cms_norm = []
        for s in SEEDS:
            d = np.load(ROOT / "runs" / f"{exp}_s{s}" / "preds_clean.npz")
            logits, y = d["logits"], d["y"]
            pred7 = logits.argmax(1)
            accs7.append(float((pred7 == y).mean()))
            f1s7.append(float(f1_score(y, pred7, average="macro", labels=list(range(7)), zero_division=0)))
            recalls_7.append(recall_score(y, pred7, average=None, labels=list(range(7)), zero_division=0))
            cm = confusion_matrix(y, pred7, labels=list(range(7))).astype(float)
            cms_norm.append(cm / np.maximum(cm.sum(1, keepdims=True), 1.0))

            # 5-class subset (exclude Fear=1 and Disgust=2; restrict argmax to remaining 5 logits)
            keep = np.isin(y, FIVE_CLASS_IDXS)
            y5 = y[keep]
            sub_logits = logits[keep][:, FIVE_CLASS_IDXS]
            pred5 = np.array(FIVE_CLASS_IDXS)[sub_logits.argmax(1)]
            accs5.append(float((pred5 == y5).mean()))
            f1s5.append(float(f1_score(y5, pred5, average="macro", labels=FIVE_CLASS_IDXS, zero_division=0)))

        mean_rec = np.mean(recalls_7, axis=0)
        std_rec = np.std(recalls_7, axis=0, ddof=1)
        out[exp] = {
            "n_7class": 3068,
            "n_5class": int(np.isin(y, FIVE_CLASS_IDXS).sum()),
            "acc7_mean": round(float(np.mean(accs7) * 100), 2),
            "acc7_std": round(float(np.std(accs7, ddof=1) * 100), 2),
            "f1_7_mean": round(float(np.mean(f1s7) * 100), 2),
            "f1_7_std": round(float(np.std(f1s7, ddof=1) * 100), 2),
            "acc5_mean": round(float(np.mean(accs5) * 100), 2),
            "acc5_std": round(float(np.std(accs5, ddof=1) * 100), 2),
            "f1_5_mean": round(float(np.mean(f1s5) * 100), 2),
            "f1_5_std": round(float(np.std(f1s5, ddof=1) * 100), 2),
            "per_class_recall_pct": {
                CLASSES[i]: f"{mean_rec[i]*100:.2f} ± {std_rec[i]*100:.2f}" for i in range(7)
            },
        }
        cm_store[exp] = np.mean(cms_norm, axis=0)

    # Side-by-side 3-seed mean normalized confusion matrix: E1 vs E5-v2
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.1), sharey=True, constrained_layout=True)
    for ax, (exp, title) in zip(axs, [
        ("e1_resnet18_rgb", f"E1: ResNet-18 (Acc {out['e1_resnet18_rgb']['acc7_mean']:.2f}%, F1 {out['e1_resnet18_rgb']['f1_7_mean']:.2f}%)"),
        ("e5_ug_dsf_v2", f"E5-v2: UG-DSF v2 (Acc {out['e5_ug_dsf_v2']['acc7_mean']:.2f}%, F1 {out['e5_ug_dsf_v2']['f1_7_mean']:.2f}%)"),
    ]):
        cmn = cm_store[exp]
        im = ax.imshow(cmn, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cmn[i, j]*100:.1f}", ha="center", va="center", fontsize=6.8,
                        color="white" if cmn[i, j] > 0.52 else "black")
        ax.set_xticks(range(7), CLASSES, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(7), CLASSES, fontsize=8)
        ax.set_xlabel("Predicted Class", fontsize=8.5)
        ax.set_title(title, fontsize=8.8)
    axs[0].set_ylabel("True Class", fontsize=8.5)
    fig.colorbar(im, ax=axs.ravel().tolist(), fraction=0.024, pad=0.02, label="Row-Normalized Recall (%)")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_confusion_matrix.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig_confusion_matrix.pdf", bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 2. Paired McNemar's Tests
def _mcnemar_stats(corr_a: np.ndarray, corr_b: np.ndarray) -> dict:
    # b = A correct & B wrong; c = A wrong & B correct
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "chi2_cc": 0.0, "p_exact": 1.0, "delta_acc_pp": 0.0}
    chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / n_disc
    # Exact two-sided binomial p-value for Bin(b+c, 0.5)
    k = min(b, c)
    if n_disc <= 1000:
        p_one = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_exact = min(1.0, 2.0 * p_one)
    else:
        # Normal approximation with continuity correction for huge N
        z = (abs(b - c) - 1.0) / math.sqrt(n_disc)
        p_exact = math.erfc(z / math.sqrt(2.0))
    return {
        "b": b,
        "c": c,
        "chi2_cc": round(float(chi2_cc), 3),
        "p_exact": float(p_exact),
        "delta_acc_pp": round(float((b - c) / len(corr_a) * 100.0), 2),
    }


def run_mcnemar_tests() -> list[dict]:
    pairs = [
        ("E5 v1 vs E1 (clean)", "e5_ug_dsf", "e1_resnet18_rgb", "clean"),
        ("E5 v2 vs E1 (clean)", "e5_ug_dsf_v2", "e1_resnet18_rgb", "clean"),
        ("E5 v2 vs E5 v1 (clean)", "e5_ug_dsf_v2", "e5_ug_dsf", "clean"),
        ("E5 v1 vs E1 (gamma3.5)", "e5_ug_dsf", "e1_resnet18_rgb", "gamma3.5"),
        ("E5 v2 vs E1 (gamma3.5)", "e5_ug_dsf_v2", "e1_resnet18_rgb", "gamma3.5"),
        ("E5 v1 vs E1-darkaug (clean)", "e5_ug_dsf", "e1_resnet18_darkaug", "clean"),
        ("E5 v2 vs E1-darkaug (clean)", "e5_ug_dsf_v2", "e1_resnet18_darkaug", "clean"),
        ("E5 v1 vs E1-darkaug (gamma3.5)", "e5_ug_dsf", "e1_resnet18_darkaug", "gamma3.5"),
        ("E5 v2 vs E1-darkaug (gamma3.5)", "e5_ug_dsf_v2", "e1_resnet18_darkaug", "gamma3.5"),
        ("E6-v1 vs E6-ResNet18 (20% noise)", "e6_ug_dsf_noise20", "e6_resnet18_noise20", "clean"),
        ("E6-v2 vs E6-ResNet18 (20% noise)", "e6_ug_dsf_v2_noise20", "e6_resnet18_noise20", "clean"),
        ("E6-v2 vs E6-v1 (20% noise)", "e6_ug_dsf_v2_noise20", "e6_ug_dsf_noise20", "clean"),
        ("E4-bal vs E4-naive (clean)", "e4_concat_balanced", "e4_concat_fusion", "clean"),
    ]
    rows = []
    for label, exp_a, exp_b, cond in pairs:
        per_seed = {}
        pooled_a, pooled_b = [], []
        votes_a, votes_b = [], []
        y_ref = None
        for s in SEEDS:
            da = np.load(ROOT / "runs" / f"{exp_a}_s{s}" / f"preds_{cond}.npz")
            db = np.load(ROOT / "runs" / f"{exp_b}_s{s}" / f"preds_{cond}.npz")
            assert np.array_equal(da["y"], db["y"])
            y_ref = da["y"]
            ca = (da["logits"].argmax(1) == da["y"])
            cb = (db["logits"].argmax(1) == db["y"])
            per_seed[f"s{s}"] = _mcnemar_stats(ca, cb)
            pooled_a.append(ca)
            pooled_b.append(cb)
            votes_a.append(da["logits"].argmax(1))
            votes_b.append(db["logits"].argmax(1))

        # Majority-correct across 3 seeds (>=2 seeds right) on the 3,068 test samples
        maj_a = (np.sum(pooled_a, axis=0) >= 2)
        maj_b = (np.sum(pooled_b, axis=0) >= 2)
        rows.append({
            "comparison": label,
            "condition": cond,
            "per_seed": per_seed,
            "pooled_3seeds_n9204": _mcnemar_stats(np.concatenate(pooled_a), np.concatenate(pooled_b)),
            "majority_vote_n3068": _mcnemar_stats(maj_a, maj_b),
        })
    return rows


# ------------------------------------------------------------------ 3. Permutation Importance
def run_geo_permutation_importance(n_repeats: int = 5) -> dict:
    base_cfg = load_config("configs/base.yaml")
    splits = make_splits(base_cfg)
    clean_feats = load_features(repo_path(base_cfg["paths"]["features"]))
    stress_g35_feats = load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_gamma3.5.parquet")

    rng = np.random.RandomState(42)

    def eval_geo_perm(exp: str, cond: str) -> tuple[np.ndarray, np.ndarray, float, float]:
        feats = clean_feats if cond == "clean" else stress_g35_feats
        ft = attach_features(splits["test"], feats)
        y_np = splits["test"]["y"].to_numpy()
        m_t = torch.tensor(ft["det"], dtype=torch.float32)
        c_t = torch.tensor(ft["conf"], dtype=torch.float32)

        all_drops_f1 = np.zeros((len(SEEDS), 66), dtype=np.float64)
        all_drops_acc = np.zeros((len(SEEDS), 66), dtype=np.float64)
        base_f1s, base_accs = [], []

        for si, seed in enumerate(SEEDS):
            rd = ROOT / "runs" / f"{exp}_s{seed}"
            s = ck.load(rd / "best.pt")
            cfg = s["cfg"]
            scaler = GeoScaler.from_state(s["scaler"])
            geo_full = np.concatenate([ft["bs"], scaler.transform(ft["geo"])], axis=1).astype(np.float32)
            geo_full[ft["det"] == 0] = 0.0
            geo_t = torch.tensor(geo_full, dtype=torch.float32)

            model = build_model(cfg)
            model.load_state_dict(s["model"])
            model.eval()

            if exp == "e2_mp_mlp":
                with torch.no_grad():
                    base_logits = model(None, geo_t, m_t, c_t)["logits"].numpy()
            else:
                # Precompute h_rgb once from clean/gamma3.5 test images (matches saved preds exactly)
                ds = RafDataset(splits["test"], ft, scaler, cfg, train=False, condition=cond)
                dl = make_loader(ds, 128)
                h_list = []
                with torch.no_grad():
                    for b in dl:
                        h_list.append(model.rgb(b["img"]))
                h_rgb = torch.cat(h_list, dim=0)
                u_rgb = model.ln_rgb(h_rgb)
                s_rgb = torch.clamp(model.logvar_rgb(u_rgb), -model.clamp, model.clamp)
                a_rgb = torch.exp(-s_rgb)
                m_col = m_t.view(-1, 1)
                c_sqrt = torch.sqrt(c_t.clamp(min=0.0)).view(-1, 1)

                def _forward_geo_only(g_in: torch.Tensor) -> np.ndarray:
                    with torch.no_grad():
                        u_geo = model.ln_geo(model.geo(g_in))
                        s_geo = torch.clamp(model.logvar_geo(u_geo), -model.clamp, model.clamp)
                        a_geo = m_col * c_sqrt * torch.exp(-s_geo + model.gate_bias)
                        w_geo = a_geo / (a_rgb + a_geo + 1e-6)
                        delta = model.refine_out(F.gelu(model.refine_in(torch.cat([u_rgb, u_geo], dim=1))))
                        return model.cls(u_rgb + w_geo * delta).numpy()

                base_logits = _forward_geo_only(geo_t)

            base_pred = base_logits.argmax(1)
            b_f1 = float(f1_score(y_np, base_pred, average="macro", labels=list(range(7)), zero_division=0))
            b_acc = float((base_pred == y_np).mean())
            base_f1s.append(b_f1)
            base_accs.append(b_acc)

            # Permute only detected rows? Wait: permuting across all 3,068 rows tests global feature contribution
            # (undetected rows have geo=0, so permuting across all rows properly measures feature value vs zero/other rows).
            for f_idx in range(66):
                f1_drops, acc_drops = [], []
                for _ in range(n_repeats):
                    g_perm = geo_t.clone()
                    perm = torch.from_numpy(rng.permutation(len(y_np)))
                    g_perm[:, f_idx] = geo_t[perm, f_idx]
                    if exp == "e2_mp_mlp":
                        with torch.no_grad():
                            pl = model(None, g_perm, m_t, c_t)["logits"].numpy()
                    else:
                        pl = _forward_geo_only(g_perm)
                    pp = pl.argmax(1)
                    f1_drops.append(b_f1 - float(f1_score(y_np, pp, average="macro", labels=list(range(7)), zero_division=0)))
                    acc_drops.append(b_acc - float((pp == y_np).mean()))
                all_drops_f1[si, f_idx] = np.mean(f1_drops)
                all_drops_acc[si, f_idx] = np.mean(acc_drops)

        return all_drops_f1, all_drops_acc, float(np.mean(base_f1s)), float(np.mean(base_accs))

    res = {}
    for exp in ("e2_mp_mlp", "e5_ug_dsf_v2"):
        for cond in ("clean", "gamma3.5"):
            df1, dacc, bf1, bacc = eval_geo_perm(exp, cond)
            mean_f1 = df1.mean(axis=0) * 100.0
            std_f1 = df1.std(axis=0, ddof=1) * 100.0
            order = np.argsort(-mean_f1)
            top12 = [
                {
                    "rank": r + 1,
                    "feature": ALL_FEAT_NAMES[idx],
                    "type": "ratio" if idx >= 52 else "blendshape",
                    "f1_drop_pp": round(float(mean_f1[idx]), 3),
                    "f1_drop_std_pp": round(float(std_f1[idx]), 3),
                    "acc_drop_pp": round(float(dacc[:, idx].mean() * 100.0), 3),
                }
                for r, idx in enumerate(order[:12])
            ]
            res[f"{exp}_{cond}"] = {
                "base_f1_pct": round(bf1 * 100, 2),
                "base_acc_pct": round(bacc * 100, 2),
                "top12": top12,
                "mean_all_f1_drop_pp": mean_f1.tolist(),
                "std_all_f1_drop_pp": std_f1.tolist(),
            }
            print(f"[perm] {exp} {cond}: top3 = {[(x['feature'], x['f1_drop_pp']) for x in top12[:3]]}", flush=True)

    # Plot Top 12 horizontal bar chart (E2 GeoMLP & E5-v2 UG-DSF v2, clean vs gamma=3.5)
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.0))
    for ax, (exp, title) in zip(axs, [
        ("e2_mp_mlp", "E2: MediaPipe GeoMLP (Geometry-Only)"),
        ("e5_ug_dsf_v2", "E5-v2: UG-DSF v2 (Fused Model)"),
    ]):
        c_mean = np.array(res[f"{exp}_clean"]["mean_all_f1_drop_pp"])
        g_mean = np.array(res[f"{exp}_gamma3.5"]["mean_all_f1_drop_pp"])
        c_std = np.array(res[f"{exp}_clean"]["std_all_f1_drop_pp"])
        g_std = np.array(res[f"{exp}_gamma3.5"]["std_all_f1_drop_pp"])
        top_idx = np.argsort(-c_mean)[:12][::-1]
        y_pos = np.arange(len(top_idx))
        h = 0.38
        ax.barh(y_pos + h / 2, c_mean[top_idx], height=h, xerr=c_std[top_idx], capsize=2, label="Clean")
        ax.barh(y_pos - h / 2, g_mean[top_idx], height=h, xerr=g_std[top_idx], capsize=2, label="Dark (γ=3.5)")
        ax.set_yticks(y_pos, [ALL_FEAT_NAMES[i] for i in top_idx], fontsize=7.5)
        ax.set_xlabel("Macro-F1 Drop on Permutation (pp)", fontsize=8.5)
        ax.set_title(title, fontsize=9)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5, loc="lower right")
    _save_pub(fig, "fig_geo_importance")
    return res


# ------------------------------------------------------------------ 4. Grad-CAM Qualitative Grid
def _gradcam_for_image(model, target_layer, img_t: torch.Tensor, geo_t: torch.Tensor,
                       m_t: torch.Tensor, c_t: torch.Tensor, target_class: int) -> tuple[np.ndarray, dict]:
    acts, grads = {}, {}

    def fwd_hook(_mod, _inp, out):
        acts["val"] = out

    def bwd_hook(_mod, _gin, gout):
        grads["val"] = gout[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        out = model(img_t, geo_t, m_t, c_t)
        score = out["logits"][0, target_class]
        score.backward()
        A = acts["val"].detach()[0]       # (C, H, W)
        G = grads["val"].detach()[0]      # (C, H, W)
        weights = G.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * A).sum(dim=0))
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        cam_np = cv2.resize(cam.cpu().numpy(), (100, 100), interpolation=cv2.INTER_CUBIC)
        probs = F.softmax(out["logits"].detach(), dim=1)[0].cpu().numpy()
        pred = int(probs.argmax())
        info = {
            "pred": pred,
            "conf": float(probs[pred]),
            "w_geo": float(out["w_geo"][0].cpu()) if "w_geo" in out else None,
        }
        return cam_np, info
    finally:
        h1.remove()
        h2.remove()


def run_gradcam_grid() -> list[dict]:
    base_cfg = load_config("configs/base.yaml")
    splits = make_splits(base_cfg)
    te = splits["test"].reset_index(drop=True)
    clean_feats = load_features(repo_path(base_cfg["paths"]["features"]))

    # Load s42 predictions for E1, E3, E5-v2 across clean, gamma3.5, occl_eyes, occl_mouth
    def load_preds(exp: str, cond: str):
        d = np.load(ROOT / "runs" / f"{exp}_s42" / f"preds_{cond}.npz")
        return d["logits"], d["y"], d["w_geo"], float(d["T"])

    e1_cl, y_te, _, e1_T = load_preds("e1_resnet18_rgb", "clean")
    e5_cl, _, e5_wg_cl, e5_T = load_preds("e5_ug_dsf_v2", "clean")
    e1_g35, _, _, _ = load_preds("e1_resnet18_rgb", "gamma3.5")
    e5_g35, _, e5_wg_g35, _ = load_preds("e5_ug_dsf_v2", "gamma3.5")
    e1_oe, _, _, _ = load_preds("e1_resnet18_rgb", "occl_eyes")
    e5_oe, _, e5_wg_oe, _ = load_preds("e5_ug_dsf_v2", "occl_eyes")
    e1_om, _, _, _ = load_preds("e1_resnet18_rgb", "occl_mouth")
    e5_om, _, e5_wg_om, _ = load_preds("e5_ug_dsf_v2", "occl_mouth")

    ft_clean = attach_features(te, clean_feats)
    ft_g35 = attach_features(te, load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_gamma3.5.parquet"))
    ft_oe = attach_features(te, load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_occl_eyes.parquet"))
    ft_om = attach_features(te, load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_occl_mouth.parquet"))

    # Deterministically select 6 representative examples:
    # 1. Clean rare class (Fear=1 or Disgust=2) where E5-v2 correct & E1 wrong (or both correct)
    cands_clean_rare = np.where((np.isin(y_te, [1, 2])) & (e5_cl.argmax(1) == y_te) & (e1_cl.argmax(1) != y_te))[0]
    if len(cands_clean_rare) == 0:
        cands_clean_rare = np.where((np.isin(y_te, [1, 2])) & (e5_cl.argmax(1) == y_te))[0]
    idx_clean1 = int(cands_clean_rare[0])

    # 2. Clean sample where E5-v2 correct & E1 wrong (non-rare)
    cands_clean2 = np.where((~np.isin(y_te, [1, 2])) & (e5_cl.argmax(1) == y_te) & (e1_cl.argmax(1) != y_te) & (ft_clean["det"] == 1))[0]
    idx_clean2 = int(cands_clean2[0])

    # 3 & 4. Very dark (gamma=3.5) where E5-v2 correct & E1 wrong (and MediaPipe detected)
    cands_g35 = np.where((e5_g35.argmax(1) == y_te) & (e1_g35.argmax(1) != y_te) & (ft_g35["det"] == 1))[0]
    # Pick two different true classes for diversity
    idx_g35_1 = int(cands_g35[0])
    diff_cls = [int(i) for i in cands_g35 if y_te[i] != y_te[idx_g35_1]]
    idx_g35_2 = diff_cls[0] if diff_cls else int(cands_g35[1])

    # 5. Occl eyes where E5-v2 correct
    cands_oe = np.where((e5_oe.argmax(1) == y_te) & (e1_oe.argmax(1) != y_te))[0]
    if len(cands_oe) == 0:
        cands_oe = np.where(e5_oe.argmax(1) == y_te)[0]
    idx_oe = int(cands_oe[0])

    # 6. Honest mouth-occlusion failure: MediaPipe still detects (det==1) yet E5-v2 fails under occl_mouth while succeeding on clean
    cands_om_fail = np.where((e5_cl.argmax(1) == y_te) & (e5_om.argmax(1) != y_te) & (ft_om["det"] == 1) & (ft_om["conf"] > 0.5))[0]
    if len(cands_om_fail) == 0:
        cands_om_fail = np.where((e5_om.argmax(1) != y_te) & (ft_om["det"] == 1))[0]
    idx_om = int(cands_om_fail[0])

    selections = [
        ("Clean (Rare Class)", "clean", idx_clean1, ft_clean),
        ("Clean (E5-v2 Win)", "clean", idx_clean2, ft_clean),
        ("Dark γ=3.5 #1", "gamma3.5", idx_g35_1, ft_g35),
        ("Dark γ=3.5 #2", "gamma3.5", idx_g35_2, ft_g35),
        ("Occl. Eyes", "occl_eyes", idx_oe, ft_oe),
        ("Occl. Mouth (Failure)", "occl_mouth", idx_om, ft_om),
    ]

    # Load models (seed 42) on CPU for clean Grad-CAM hooks
    models_info = []
    for exp, label, layer_fn in [
        ("e1_resnet18_rgb", "E1: ResNet-18", lambda m: m.backbone.net.layer4),
        ("e3_mod_resnet18_rgb", "E3: ModResNet-18", lambda m: m.rgb.msdf4),
        ("e5_ug_dsf_v2", "E5-v2: UG-DSF v2", lambda m: m.rgb.msdf4),
    ]:
        s = ck.load(ROOT / "runs" / f"{exp}_s42" / "best.pt")
        m = build_model(s["cfg"])
        m.load_state_dict(s["model"])
        m.eval()
        scaler = GeoScaler.from_state(s["scaler"])
        ev = json.loads((ROOT / "runs" / f"{exp}_s42" / "eval.json").read_text(encoding="utf-8"))
        models_info.append((exp, label, m, layer_fn(m), scaler, s["cfg"], float(ev["temperature"])))

    fig, axs = plt.subplots(len(selections), 4, figsize=(9.6, 2.15 * len(selections)))
    meta_records = []

    for r_idx, (case_title, cond, idx, ft) in enumerate(selections):
        row_df = te.iloc[[idx]].reset_index(drop=True)
        sub_ft = {k: v[[idx]] for k, v in ft.items()}
        true_y = int(row_df["y"].iloc[0])
        img_bgr = cv2.imread(row_df["path"].iloc[0], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_cond = apply_condition(img_rgb, cond)

        ax0 = axs[r_idx, 0]
        ax0.imshow(img_cond)
        ax0.set_title(f"{case_title}\nTrue: {CLASSES[true_y]} (m={int(sub_ft['det'][0])}, c={sub_ft['conf'][0]:.2f})",
                      fontsize=7.5)
        ax0.axis("off")

        case_rec = {
            "case": case_title,
            "condition": cond,
            "image": str(row_df["image"].iloc[0]),
            "true_class": CLASSES[true_y],
            "mp_detected": int(sub_ft["det"][0]),
            "mp_conf": round(float(sub_ft["conf"][0]), 3),
            "models": {},
        }

        for c_idx, (exp, mlabel, model, tlayer, scaler, mcfg, T_cal) in enumerate(models_info, start=1):
            ds_one = RafDataset(row_df, sub_ft, scaler, mcfg, train=False, condition=cond)
            sample = ds_one[0]
            cam, info = _gradcam_for_image(
                model, tlayer,
                sample["img"].unsqueeze(0), sample["geo"].unsqueeze(0),
                sample["m"].unsqueeze(0), sample["c"].unsqueeze(0),
                target_class=true_y,
            )
            # Compute temperature-scaled confidence for predicted class cleanly
            with torch.no_grad():
                out = model(sample["img"].unsqueeze(0), sample["geo"].unsqueeze(0),
                            sample["m"].unsqueeze(0), sample["c"].unsqueeze(0))
                p_cal = F.softmax(out["logits"] / T_cal, dim=1)[0].numpy()
            pred_cls = int(p_cal.argmax())
            conf_cal = float(p_cal[pred_cls])

            heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            overlay = np.clip(0.58 * img_cond + 0.42 * heat, 0, 255).astype(np.uint8)

            ax = axs[r_idx, c_idx]
            ax.imshow(overlay)
            ok_mark = "✓" if pred_cls == true_y else "✗"
            wg_str = f" w={info['w_geo']:.2f}" if info["w_geo"] is not None else ""
            ax.set_title(f"{mlabel}\n{ok_mark} {CLASSES[pred_cls]} ({conf_cal*100:.0f}%){wg_str}",
                         fontsize=7.3, color=("darkgreen" if pred_cls == true_y else "crimson"))
            ax.axis("off")

            case_rec["models"][exp] = {
                "pred": CLASSES[pred_cls],
                "correct": pred_cls == true_y,
                "conf_cal": round(conf_cal, 3),
                "w_geo": round(info["w_geo"], 4) if info["w_geo"] is not None else None,
            }
        meta_records.append(case_rec)

    _save_pub(fig, "fig_gradcam_grid")
    return meta_records


def format_md(c5: dict, mcn: list[dict], perm: dict, gcam: list[dict]) -> str:
    lines = [
        "# Extra Zero-Training Paper Analyses",
        "",
        "## 1. 7-Class Per-Class Recall & 5-Class Supplementary Subset (No Fear/Disgust)",
        "",
        "| Model | 7-Class Acc (%) | 7-Class Macro-F1 (%) | 5-Class Acc (%) | 5-Class Macro-F1 (%) | Fear Recall (%) | Disgust Recall (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for exp, r in c5.items():
        lines.append(
            f"| `{exp}` | {r['acc7_mean']:.2f} ± {r['acc7_std']:.2f} | {r['f1_7_mean']:.2f} ± {r['f1_7_std']:.2f} | "
            f"{r['acc5_mean']:.2f} ± {r['acc5_std']:.2f} | {r['f1_5_mean']:.2f} ± {r['f1_5_std']:.2f} | "
            f"{r['per_class_recall_pct']['Fear']} | {r['per_class_recall_pct']['Disgust']} |"
        )

    lines += [
        "",
        "## 2. Paired McNemar's Significance Tests (3,068 Test Images)",
        "",
        "| Comparison | Condition | Pooled 3-Seed `(b, c)` | Pooled ΔAcc (pp) | Pooled χ² | Pooled `p` | Majority-Vote `(b, c)` | Maj `p` | Per-Seed `p` (s42 / s43 / s44) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in mcn:
        pl = row["pooled_3seeds_n9204"]
        mj = row["majority_vote_n3068"]
        ps = row["per_seed"]
        ps_str = " / ".join(f"{ps[f's{s}']['p_exact']:.2e}" for s in SEEDS)
        lines.append(
            f"| {row['comparison']} | `{row['condition']}` | ({pl['b']}, {pl['c']}) | "
            f"{pl['delta_acc_pp']:+.2f} | {pl['chi2_cc']:.2f} | {pl['p_exact']:.2e} | "
            f"({mj['b']}, {mj['c']}) | {mj['p_exact']:.2e} | {ps_str} |"
        )

    lines += [
        "",
        "## 3. Geometric Stream Permutation Importance (Top 12, 3-Seed Mean ± Std, 5 Repeats)",
        "",
    ]
    for key in ("e2_mp_mlp_clean", "e2_mp_mlp_gamma3.5", "e5_ug_dsf_v2_clean", "e5_ug_dsf_v2_gamma3.5"):
        blk = perm[key]
        lines += [
            f"### `{key}` (Base Macro-F1: {blk['base_f1_pct']:.2f}%, Base Acc: {blk['base_acc_pct']:.2f}%)",
            "",
            "| Rank | Feature | Type | Macro-F1 Drop (pp) | Acc Drop (pp) |",
            "| :---: | :--- | :---: | :---: | :---: |",
        ]
        for r in blk["top12"]:
            lines.append(
                f"| {r['rank']} | `{r['feature']}` | {r['type']} | {r['f1_drop_pp']:.3f} ± {r['f1_drop_std_pp']:.3f} | {r['acc_drop_pp']:.3f} |"
            )
        lines.append("")

    lines += [
        "## 4. Grad-CAM Selected Test Cases (`seed=42`)",
        "",
        "| Case | Condition | Image | True | MP `(m, c)` | E1 Pred | E3 Pred | E5-v2 Pred (`w_geo`) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in gcam:
        m1 = g["models"]["e1_resnet18_rgb"]
        m3 = g["models"]["e3_mod_resnet18_rgb"]
        m5 = g["models"]["e5_ug_dsf_v2"]
        lines.append(
            f"| {g['case']} | `{g['condition']}` | `{g['image']}` | {g['true_class']} | "
            f"({g['mp_detected']}, {g['mp_conf']:.2f}) | "
            f"{'✓' if m1['correct'] else '✗'} {m1['pred']} ({m1['conf_cal']*100:.0f}%) | "
            f"{'✓' if m3['correct'] else '✗'} {m3['pred']} ({m3['conf_cal']*100:.0f}%) | "
            f"{'✓' if m5['correct'] else '✗'} {m5['pred']} ({m5['conf_cal']*100:.0f}%, w={m5['w_geo']:.2f}) |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    t0 = __import__("time").perf_counter()
    print("[extra] 1/4 Running 5-class subset & 7x7 confusion analysis...", flush=True)
    c5 = run_5class_and_confusion()

    print("[extra] 2/4 Running paired McNemar's significance tests...", flush=True)
    mcn = run_mcnemar_tests()

    print("[extra] 3/4 Running geometric feature permutation importance (5 repeats x 3 seeds)...", flush=True)
    perm = run_geo_permutation_importance(n_repeats=5)

    print("[extra] 4/4 Generating Grad-CAM qualitative grid...", flush=True)
    gcam = run_gradcam_grid()

    payload = {
        "elapsed_sec": round(__import__("time").perf_counter() - t0, 2),
        "five_class_and_recall": c5,
        "mcnemar": mcn,
        "geo_permutation_importance": perm,
        "gradcam_cases": gcam,
    }
    (ROOT / "reports" / "extra_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = format_md(c5, mcn, perm, gcam)
    (ROOT / "reports" / "extra_analysis.md").write_text(md_text, encoding="utf-8")
    print(f"[extra] Done in {payload['elapsed_sec']}s -> reports/extra_analysis.md", flush=True)


if __name__ == "__main__":
    main()
