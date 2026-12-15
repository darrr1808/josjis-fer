"""Task 1 & Task 3 supplementary: Rare-Class Precision/Recall/F1 Audit, Confusion & Difference
Matrices (E5_v2 vs E1), Paired Rare-Class McNemar + Welch t-tests, and 7-Class vs 5-Class Chart.

Zero training — reads only saved runs/*/preds_clean.npz across seeds 42, 43, 44.

Outputs:
  reports/rare_class_audit.json
  reports/rare_class_audit.md
  reports/figures/fig_confusion_e1_vs_e5v2.{png,pdf}
  reports/figures/fig_7vs5_class_comparison.{png,pdf}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402

CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
FIVE_IDXS = [0, 3, 4, 5, 6]
SEEDS = [42, 43, 44]
AUDIT_EXPS = [
    ("e1_resnet18_rgb", "E1"),
    ("e1_resnet18_darkaug", "E1_darkaug"),
    ("e5_ug_dsf", "E5 v1"),
    ("e5_ug_dsf_v2", "E5 v2"),
]
FIG = ROOT / "reports" / "figures"


def _mcnemar(corr_a: np.ndarray, corr_b: np.ndarray) -> dict:
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "chi2_cc": 0.0, "p_exact": 1.0, "delta_acc_pp": 0.0}
    chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / n_disc
    k = min(b, c)
    if n_disc <= 1000:
        p_one = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_exact = min(1.0, 2.0 * p_one)
    else:
        z = (abs(b - c) - 1.0) / math.sqrt(n_disc)
        p_exact = math.erfc(z / math.sqrt(2.0))
    return {
        "b": b,
        "c": c,
        "chi2_cc": round(float(chi2_cc), 3),
        "p_exact": float(p_exact),
        "delta_acc_pp": round(float((b - c) / len(corr_a) * 100.0), 2),
    }


def _welch_t(vals_a: list[float], vals_b: list[float]) -> dict:
    a = np.asarray(vals_a, dtype=float) * 100.0
    b = np.asarray(vals_b, dtype=float) * 100.0
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return {
        "mean_a": round(float(a.mean()), 2),
        "std_a": round(float(a.std(ddof=1)), 2),
        "mean_b": round(float(b.mean()), 2),
        "std_b": round(float(b.std(ddof=1)), 2),
        "delta_pp": round(float(a.mean() - b.mean()), 2),
        "t_stat": round(float(t_stat), 3),
        "p_value": round(float(p_val), 4),
    }


def load_clean_preds(exp: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for s in SEEDS:
        d = np.load(ROOT / "runs" / f"{exp}_s{s}" / "preds_clean.npz")
        out[s] = (d["logits"], d["y"])
    return out


def compute_per_class_audit():
    preds = {exp: load_clean_preds(exp) for exp, _ in AUDIT_EXPS}
    per_exp = {}
    cms_norm = {}
    cms_raw = {}

    for exp, label in AUDIT_EXPS:
        P_list, R_list, F_list = [], [], []
        fp_counts = {1: [], 2: []}   # false positives predicted as Fear (1) / Disgust (2)
        pred_counts = {1: [], 2: []}
        tp_counts = {1: [], 2: []}
        cm_n_list, cm_r_list = [], []
        for s in SEEDS:
            logits, y = preds[exp][s]
            pred = logits.argmax(1)
            p, r, f, sup = precision_recall_fscore_support(
                y, pred, labels=list(range(7)), zero_division=0
            )
            P_list.append(p)
            R_list.append(r)
            F_list.append(f)
            cm = confusion_matrix(y, pred, labels=list(range(7))).astype(float)
            cm_r_list.append(cm)
            cm_n_list.append(cm / np.maximum(cm.sum(1, keepdims=True), 1.0))
            for cid in (1, 2):
                pred_c = (pred == cid)
                true_c = (y == cid)
                tp_counts[cid].append(int(np.sum(pred_c & true_c)))
                fp_counts[cid].append(int(np.sum(pred_c & (~true_c))))
                pred_counts[cid].append(int(np.sum(pred_c)))

        P_arr, R_arr, F_arr = np.array(P_list), np.array(R_list), np.array(F_list)
        cls_summary = {}
        for i, cname in enumerate(CLASSES):
            cls_summary[cname] = {
                "support": int(sup[i]),
                "precision_mean": round(float(P_arr[:, i].mean() * 100), 2),
                "precision_std": round(float(P_arr[:, i].std(ddof=1) * 100), 2),
                "recall_mean": round(float(R_arr[:, i].mean() * 100), 2),
                "recall_std": round(float(R_arr[:, i].std(ddof=1) * 100), 2),
                "f1_mean": round(float(F_arr[:, i].mean() * 100), 2),
                "f1_std": round(float(F_arr[:, i].std(ddof=1) * 100), 2),
                "f1_seeds": [round(float(x * 100), 3) for x in F_arr[:, i]],
                "precision_seeds": [round(float(x * 100), 3) for x in P_arr[:, i]],
                "recall_seeds": [round(float(x * 100), 3) for x in R_arr[:, i]],
            }
        per_exp[exp] = {
            "label": label,
            "classes": cls_summary,
            "rare_fp_tp": {
                "Fear": {
                    "tp_mean": round(float(np.mean(tp_counts[1])), 1),
                    "fp_mean": round(float(np.mean(fp_counts[1])), 1),
                    "fp_std": round(float(np.std(fp_counts[1], ddof=1)), 1),
                    "pred_total_mean": round(float(np.mean(pred_counts[1])), 1),
                    "fp_per_seed": fp_counts[1],
                },
                "Disgust": {
                    "tp_mean": round(float(np.mean(tp_counts[2])), 1),
                    "fp_mean": round(float(np.mean(fp_counts[2])), 1),
                    "fp_std": round(float(np.std(fp_counts[2], ddof=1)), 1),
                    "pred_total_mean": round(float(np.mean(pred_counts[2])), 1),
                    "fp_per_seed": fp_counts[2],
                },
            },
        }
        cms_norm[exp] = np.mean(cm_n_list, axis=0)
        cms_raw[exp] = np.mean(cm_r_list, axis=0)

    # Deltas: E5_v2 - E1 and E5_v2 - E1_darkaug on Fear & Disgust
    deltas = {}
    for ref_exp, ref_name in [("e1_resnet18_rgb", "E1"), ("e1_resnet18_darkaug", "E1_darkaug")]:
        deltas[f"E5_v2_minus_{ref_name}"] = {}
        for cname in ("Fear", "Disgust"):
            a = per_exp["e5_ug_dsf_v2"]["classes"][cname]
            b = per_exp[ref_exp]["classes"][cname]
            deltas[f"E5_v2_minus_{ref_name}"][cname] = {
                "delta_precision_pp": round(a["precision_mean"] - b["precision_mean"], 2),
                "delta_recall_pp": round(a["recall_mean"] - b["recall_mean"], 2),
                "delta_f1_pp": round(a["f1_mean"] - b["f1_mean"], 2),
                "delta_fp_mean": round(
                    per_exp["e5_ug_dsf_v2"]["rare_fp_tp"][cname]["fp_mean"]
                    - per_exp[ref_exp]["rare_fp_tp"][cname]["fp_mean"], 1
                ),
            }

    # Rare-class paired McNemar (234 samples: Fear=1 or Disgust=2, plus Fear-only and Disgust-only)
    rare_mcnemar = {}
    for ref_exp, ref_name in [("e1_resnet18_rgb", "E1"), ("e1_resnet18_darkaug", "E1_darkaug")]:
        for subset_name, cls_ids in [("Rare_234_Fear+Disgust", [1, 2]), ("Fear_74", [1]), ("Disgust_160", [2])]:
            per_seed = {}
            pa, pb = [], []
            for s in SEEDS:
                la, ya = preds["e5_ug_dsf_v2"][s]
                lb, yb = preds[ref_exp][s]
                mask = np.isin(ya, cls_ids)
                ca = (la[mask].argmax(1) == ya[mask])
                cb = (lb[mask].argmax(1) == yb[mask])
                per_seed[f"s{s}"] = _mcnemar(ca, cb)
                pa.append(ca)
                pb.append(cb)
            maj_a = np.sum(pa, axis=0) >= 2
            maj_b = np.sum(pb, axis=0) >= 2
            rare_mcnemar[f"E5_v2_vs_{ref_name}__{subset_name}"] = {
                "per_seed": per_seed,
                "pooled_3seeds": _mcnemar(np.concatenate(pa), np.concatenate(pb)),
                "majority_vote": _mcnemar(maj_a, maj_b),
            }

    # Welch t-tests across 3 seeds on Fear F1 & Disgust F1 (plus Precision & Recall)
    welch = {}
    for ref_exp, ref_name in [("e1_resnet18_rgb", "E1"), ("e1_resnet18_darkaug", "E1_darkaug")]:
        welch[f"E5_v2_vs_{ref_name}"] = {}
        for cname in ("Fear", "Disgust"):
            welch[f"E5_v2_vs_{ref_name}"][cname] = {
                "f1": _welch_t(
                    [x / 100.0 for x in per_exp["e5_ug_dsf_v2"]["classes"][cname]["f1_seeds"]],
                    [x / 100.0 for x in per_exp[ref_exp]["classes"][cname]["f1_seeds"]],
                ),
                "precision": _welch_t(
                    [x / 100.0 for x in per_exp["e5_ug_dsf_v2"]["classes"][cname]["precision_seeds"]],
                    [x / 100.0 for x in per_exp[ref_exp]["classes"][cname]["precision_seeds"]],
                ),
                "recall": _welch_t(
                    [x / 100.0 for x in per_exp["e5_ug_dsf_v2"]["classes"][cname]["recall_seeds"]],
                    [x / 100.0 for x in per_exp[ref_exp]["classes"][cname]["recall_seeds"]],
                ),
            }

    # Difference matrix (CM_E5_v2 - CM_E1) in percentage points
    cm_diff_pp = (cms_norm["e5_ug_dsf_v2"] - cms_norm["e1_resnet18_rgb"]) * 100.0
    cm_diff_raw = cms_raw["e5_ug_dsf_v2"] - cms_raw["e1_resnet18_rgb"]

    # Extract top confusion shifts for Fear & Disgust
    confusion_shifts = {}
    for cid, cname in [(1, "Fear"), (2, "Disgust")]:
        row_e1 = cms_norm["e1_resnet18_rgb"][cid] * 100.0
        row_v2 = cms_norm["e5_ug_dsf_v2"][cid] * 100.0
        row_diff = cm_diff_pp[cid]
        row_raw_e1 = cms_raw["e1_resnet18_rgb"][cid]
        row_raw_v2 = cms_raw["e5_ug_dsf_v2"][cid]
        confusion_shifts[cname] = [
            {
                "predicted": CLASSES[j],
                "e1_pct": round(float(row_e1[j]), 2),
                "e5_v2_pct": round(float(row_v2[j]), 2),
                "diff_pp": round(float(row_diff[j]), 2),
                "e1_cnt": round(float(row_raw_e1[j]), 1),
                "e5_v2_cnt": round(float(row_raw_v2[j]), 1),
            }
            for j in range(7)
        ]

    # Plot 3-panel 300-DPI figure: E1, UG-DSF, and Diff (UG-DSF - E1)
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.85), sharey=True, constrained_layout=True)
    for ax, cm_mat, title in [
        (axs[0], cms_norm["e1_resnet18_rgb"] * 100.0, "E1: ResNet-18\n(Acc 86.00%, F1 78.67%)"),
        (axs[1], cms_norm["e5_ug_dsf_v2"] * 100.0, "E5 v2: UG-DSF v2\n(Acc 85.51%, F1 78.41%)"),
    ]:
        im = ax.imshow(cm_mat, cmap="Blues", vmin=0.0, vmax=100.0)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm_mat[i, j]:.1f}", ha="center", va="center", fontsize=6.4,
                        color="white" if cm_mat[i, j] > 52.0 else "black")
        ax.set_xticks(range(7), CLASSES, rotation=40, ha="right", fontsize=7.8)
        ax.set_yticks(range(7), CLASSES, fontsize=7.8)
        ax.set_xlabel("Predicted Class", fontsize=8.2)
        ax.set_title(title, fontsize=8.6)
    axs[0].set_ylabel("True Class", fontsize=8.2)
    cbar1 = fig.colorbar(im, ax=[axs[0], axs[1]], fraction=0.024, pad=0.02)
    cbar1.set_label("Row-Normalized Recall (%)", fontsize=7.8)

    # Panel 3: Difference matrix (E5_v2 - E1)
    vmax_d = max(7.0, float(np.ceil(np.abs(cm_diff_pp).max())))
    im_d = axs[2].imshow(cm_diff_pp, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d)
    for i in range(7):
        for j in range(7):
            val = cm_diff_pp[i, j]
            txt = f"{val:+.1f}" if abs(val) >= 0.05 else "0.0"
            axs[2].text(j, i, txt, ha="center", va="center", fontsize=6.3,
                        color="white" if abs(val) > 0.58 * vmax_d else "black",
                        fontweight="bold" if i == j else "normal")
    axs[2].set_xticks(range(7), CLASSES, rotation=40, ha="right", fontsize=7.8)
    axs[2].set_xlabel("Predicted Class", fontsize=8.2)
    axs[2].set_title("Difference (E5 v2 − E1)\n(Percentage Points)", fontsize=8.6)
    cbar2 = fig.colorbar(im_d, ax=[axs[2]], fraction=0.046, pad=0.03)
    cbar2.set_label("Δ Recall (pp)", fontsize=7.8)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_confusion_e1_vs_e5v2.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig_confusion_e1_vs_e5v2.pdf", bbox_inches="tight")
    plt.close(fig)

    # Also build Task 3's single supplementary chart: 7-class vs 5-class Acc & Macro-F1
    make_7vs5_chart()

    # Formulate honest verdict programmatically from verified numbers
    f_d = deltas["E5_v2_minus_E1"]["Fear"]
    d_d = deltas["E5_v2_minus_E1"]["Disgust"]
    w_f = welch["E5_v2_vs_E1"]["Fear"]["f1"]
    w_d = welch["E5_v2_vs_E1"]["Disgust"]["f1"]
    mc_234 = rare_mcnemar["E5_v2_vs_E1__Rare_234_Fear+Disgust"]["pooled_3seeds"]

    verdict = {
        "fear_summary": (
            f"Fear (n=74): Recall rises {f_d['delta_recall_pp']:+.2f} pp "
            f"({per_exp['e1_resnet18_rgb']['classes']['Fear']['recall_mean']:.2f}% -> "
            f"{per_exp['e5_ug_dsf_v2']['classes']['Fear']['recall_mean']:.2f}%), "
            f"while Precision shifts {f_d['delta_precision_pp']:+.2f} pp "
            f"({per_exp['e1_resnet18_rgb']['classes']['Fear']['precision_mean']:.2f}% -> "
            f"{per_exp['e5_ug_dsf_v2']['classes']['Fear']['precision_mean']:.2f}%), "
            f"yielding F1 {f_d['delta_f1_pp']:+.2f} pp "
            f"({per_exp['e1_resnet18_rgb']['classes']['Fear']['f1_mean']:.2f}% -> "
            f"{per_exp['e5_ug_dsf_v2']['classes']['Fear']['f1_mean']:.2f}%, Welch p={w_f['p_value']:.4f}); "
            f"mean FPs predicted as Fear change by {f_d['delta_fp_mean']:+.1f} "
            f"({per_exp['e1_resnet18_rgb']['rare_fp_tp']['Fear']['fp_mean']:.1f} -> "
            f"{per_exp['e5_ug_dsf_v2']['rare_fp_tp']['Fear']['fp_mean']:.1f})."
        ),
        "disgust_summary": (
            f"Disgust (n=160): Recall rises {d_d['delta_recall_pp']:+.2f} pp "
            f"({per_exp['e1_resnet18_rgb']['classes']['Disgust']['recall_mean']:.2f}% -> "
            f"{per_exp['e5_ug_dsf_v2']['classes']['Disgust']['recall_mean']:.2f}%), "
            f"while Precision shifts {d_d['delta_precision_pp']:+.2f} pp "
            f"({per_exp['e1_resnet18_rgb']['classes']['Disgust']['precision_mean']:.2f}% -> "
            f"{per_exp['e5_ug_dsf_v2']['classes']['Disgust']['precision_mean']:.2f}%), "
            f"yielding F1 {d_d['delta_f1_pp']:+.2f} pp "
            f"({per_exp['e1_resnet18_rgb']['classes']['Disgust']['f1_mean']:.2f}% -> "
            f"{per_exp['e5_ug_dsf_v2']['classes']['Disgust']['f1_mean']:.2f}%, Welch p={w_d['p_value']:.4f}); "
            f"mean FPs predicted as Disgust change by {d_d['delta_fp_mean']:+.1f} "
            f"({per_exp['e1_resnet18_rgb']['rare_fp_tp']['Disgust']['fp_mean']:.1f} -> "
            f"{per_exp['e5_ug_dsf_v2']['rare_fp_tp']['Disgust']['fp_mean']:.1f})."
        ),
        "rare_234_mcnemar_pooled": mc_234,
    }

    payload = {
        "per_exp": per_exp,
        "deltas": deltas,
        "rare_mcnemar": rare_mcnemar,
        "welch_t": welch,
        "confusion_shifts_e5v2_minus_e1": confusion_shifts,
        "cm_e1_norm_pct": np.round(cms_norm["e1_resnet18_rgb"] * 100.0, 2).tolist(),
        "cm_e5v2_norm_pct": np.round(cms_norm["e5_ug_dsf_v2"] * 100.0, 2).tolist(),
        "cm_diff_pp": np.round(cm_diff_pp, 2).tolist(),
        "cm_e1_raw_mean": np.round(cms_raw["e1_resnet18_rgb"], 1).tolist(),
        "cm_e5v2_raw_mean": np.round(cms_raw["e5_ug_dsf_v2"], 1).tolist(),
        "cm_diff_raw": np.round(cm_diff_raw, 1).tolist(),
        "verdict": verdict,
    }
    return payload


def make_7vs5_chart():
    extra = json.loads((ROOT / "reports" / "extra_analysis.json").read_text(encoding="utf-8"))
    c5 = extra["five_class_and_recall"]
    order = [
        ("e1_resnet18_rgb", "E1"),
        ("e1_resnet18_darkaug", "E1_darkaug"),
        ("e3_mod_resnet18_rgb", "E3"),
        ("e4_concat_balanced", "E4_balanced"),
        ("e5_ug_dsf", "E5 v1"),
        ("e5_ug_dsf_v2", "E5 v2"),
    ]
    labels = [lbl for _, lbl in order]
    x = np.arange(len(order))
    w = 0.36

    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=False)
    for ax, metric_title, k7m, k7s, k5m, k5s, ylim in [
        (axs[0], "(a) Test Accuracy: 7-Class vs. 5-Class", "acc7_mean", "acc7_std", "acc5_mean", "acc5_std", (80, 93.5)),
        (axs[1], "(b) Macro-F1: 7-Class vs. 5-Class", "f1_7_mean", "f1_7_std", "f1_5_mean", "f1_5_std", (72, 93.5)),
    ]:
        m7 = [c5[e][k7m] for e, _ in order]
        s7 = [c5[e][k7s] for e, _ in order]
        m5 = [c5[e][k5m] for e, _ in order]
        s5 = [c5[e][k5s] for e, _ in order]
        b7 = ax.bar(x - w / 2, m7, width=w, yerr=s7, capsize=2.5, label="7-Class (n=3,068)")
        b5 = ax.bar(x + w / 2, m5, width=w, yerr=s5, capsize=2.5, label="5-Class excl. Fear/Disgust (n=2,834)")
        for bar, val, sd in zip(b7, m7, s7):
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=6.2)
        for bar, val, sd in zip(b5, m5, s5):
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=6.2)
        ax.set_xticks(x, labels, rotation=22, ha="right", fontsize=7.8)
        ax.set_ylabel("Percentage (%)", fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_title(metric_title, fontsize=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    handles, leg_labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, fontsize=8.0,
               frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig_7vs5_class_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig_7vs5_class_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def format_md(data: dict) -> str:
    pe = data["per_exp"]
    d1 = data["deltas"]["E5_v2_minus_E1"]
    d2 = data["deltas"]["E5_v2_minus_E1_darkaug"]
    wt1 = data["welch_t"]["E5_v2_vs_E1"]
    wt2 = data["welch_t"]["E5_v2_vs_E1_darkaug"]

    # Determine honest verdict explicitly from the metrics
    fear_prec_drop = d1["Fear"]["delta_precision_pp"] < -1.0
    fear_f1_gain = d1["Fear"]["delta_f1_pp"]
    disg_prec_drop = d1["Disgust"]["delta_precision_pp"] < -1.0
    disg_f1_gain = d1["Disgust"]["delta_f1_pp"]
    mc_all = data["rare_mcnemar"]["E5_v2_vs_E1__Rare_234_Fear+Disgust"]["pooled_3seeds"]
    mc_maj = data["rare_mcnemar"]["E5_v2_vs_E1__Rare_234_Fear+Disgust"]["majority_vote"]

    lines = [
        "# Rare-Class Precision, Recall, F1 & Confusion Matrix Audit (`E5 v2` vs. `E1`)",
        "",
        "Zero-training audit on clean RAF-DB test predictions (`preds_clean.npz`, $N=3,068$, 3 seeds: 42, 43, 44; `ddof=1`).",
        "",
        "---",
        "",
        "## 1. Complete 7-Class Precision / Recall / F1 Table (3-Seed `mean ± std`, %)",
        "",
        "| Class (n) | Metric | `E1` (ResNet-18) | `E1_darkaug` | `E5 v1` (UG-DSF v1) | `E5 v2` (UG-DSF v2) | Δ (`E5 v2 − E1`) | Δ (`E5 v2 − E1_darkaug`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in CLASSES:
        sup = pe["e1_resnet18_rgb"]["classes"][cname]["support"]
        for mkey, mlbl in [("precision", "Prec"), ("recall", "Rec"), ("f1", "F1")]:
            vals = []
            for exp, _ in AUDIT_EXPS:
                c = pe[exp]["classes"][cname]
                vals.append(f"{c[f'{mkey}_mean']:.2f} ± {c[f'{mkey}_std']:.2f}")
            de1 = pe["e5_ug_dsf_v2"]["classes"][cname][f"{mkey}_mean"] - pe["e1_resnet18_rgb"]["classes"][cname][f"{mkey}_mean"]
            ddk = pe["e5_ug_dsf_v2"]["classes"][cname][f"{mkey}_mean"] - pe["e1_resnet18_darkaug"]["classes"][cname][f"{mkey}_mean"]
            tag = f"**{cname} ({sup})**" if cname in ("Fear", "Disgust") else f"{cname} ({sup})"
            lines.append(
                f"| {tag if mlbl == 'Prec' else ''} | {mlbl} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | "
                f"{de1:+.2f} | {ddk:+.2f} |"
            )

    lines += [
        "",
        "## 2. False-Positive & Prediction-Volume Audit on Rare Classes (*Fear* & *Disgust*)",
        "",
        "| Model | Fear TP (of 74) | Fear FP (mean ± std) | Total Pred Fear | Disgust TP (of 160) | Disgust FP (mean ± std) | Total Pred Disgust |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for exp, lbl in AUDIT_EXPS:
        rf = pe[exp]["rare_fp_tp"]["Fear"]
        rd = pe[exp]["rare_fp_tp"]["Disgust"]
        lines.append(
            f"| `{lbl}` | {rf['tp_mean']:.1f} | {rf['fp_mean']:.1f} ± {rf['fp_std']:.1f} | {rf['pred_total_mean']:.1f} | "
            f"{rd['tp_mean']:.1f} | {rd['fp_mean']:.1f} ± {rd['fp_std']:.1f} | {rd['pred_total_mean']:.1f} |"
        )

    lines += [
        "",
        "## 3. Confusion Matrix Shifts (`E5 v2 − E1`) for *Fear* and *Disgust*",
        "",
        "### Fear (True n = 74)",
        "| Predicted Class | `E1` (%) [cnt] | `E5 v2` (%) [cnt] | Shift Δ (pp) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for row in data["confusion_shifts_e5v2_minus_e1"]["Fear"]:
        lines.append(
            f"| {row['predicted']} | {row['e1_pct']:.2f}% [{row['e1_cnt']:.1f}] | "
            f"{row['e5_v2_pct']:.2f}% [{row['e5_v2_cnt']:.1f}] | {row['diff_pp']:+.2f} |"
        )

    lines += [
        "",
        "### Disgust (True n = 160)",
        "| Predicted Class | `E1` (%) [cnt] | `E5 v2` (%) [cnt] | Shift Δ (pp) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for row in data["confusion_shifts_e5v2_minus_e1"]["Disgust"]:
        lines.append(
            f"| {row['predicted']} | {row['e1_pct']:.2f}% [{row['e1_cnt']:.1f}] | "
            f"{row['e5_v2_pct']:.2f}% [{row['e5_v2_cnt']:.1f}] | {row['diff_pp']:+.2f} |"
        )

    lines += [
        "",
        "## 4. Statistical Significance on Rare Classes",
        "",
        "### 4.1 Paired McNemar Tests (Restricted to Rare Samples)",
        "| Comparison | Subset | Pooled `(b, c)` | Pooled ΔAcc (pp) | Pooled χ² | Pooled `p` | Majority-Vote `(b, c)` | Maj `p` | Per-Seed `p` (s42 / s43 / s44) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, val in data["rare_mcnemar"].items():
        comp, sub = key.split("__")
        pl = val["pooled_3seeds"]
        mj = val["majority_vote"]
        ps = " / ".join(f"{val['per_seed'][f's{s}']['p_exact']:.4f}" for s in SEEDS)
        lines.append(
            f"| `{comp}` | `{sub}` | ({pl['b']}, {pl['c']}) | {pl['delta_acc_pp']:+.2f} | "
            f"{pl['chi2_cc']:.2f} | {pl['p_exact']:.4f} | ({mj['b']}, {mj['c']}) | {mj['p_exact']:.4f} | {ps} |"
        )

    lines += [
        "",
        "### 4.2 Welch's Two-Sample t-Test Across 3 Seeds (Fear & Disgust F1 / Precision / Recall)",
        "| Comparison | Class | Metric | `E5 v2` (%) | Ref (%) | Δ (pp) | Welch `t` | `p`-value |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for comp, cdict in data["welch_t"].items():
        for cname in ("Fear", "Disgust"):
            for mkey in ("f1", "precision", "recall"):
                r = cdict[cname][mkey]
                lines.append(
                    f"| `{comp}` | {cname} | {mkey.upper()} | {r['mean_a']:.2f} ± {r['std_a']:.2f} | "
                    f"{r['mean_b']:.2f} ± {r['std_b']:.2f} | {r['delta_pp']:+.2f} | {r['t_stat']:+.3f} | {r['p_value']:.4f} |"
                )

    lines += [
        "",
        "## 5. Honest Verdict",
        "",
        f"- {data['verdict']['fear_summary']}",
        f"- {data['verdict']['disgust_summary']}",
        f"- Pooled paired McNemar across the 234 rare samples (702 paired predictions across 3 seeds): "
        f"`(b={mc_all['b']}, c={mc_all['c']})`, ΔAcc `{mc_all['delta_acc_pp']:+.2f} pp`, "
        f"χ²=`{mc_all['chi2_cc']:.2f}`, `p={mc_all['p_exact']:.4f}` (majority vote: `(b={mc_maj['b']}, c={mc_maj['c']})`, `p={mc_maj['p_exact']:.4f}`).",
        "",
    ]
    if (fear_prec_drop or disg_prec_drop) and (fear_f1_gain < 1.5 and disg_f1_gain < 1.5):
        verdict_line = (
            "**Bottom-line verdict:** `E5 v2` **primarily trades precision for recall** on *Fear* and *Disgust* rather than "
            "cleanly separating them with higher F1. It predicts more samples as Fear/Disgust (higher Recall, but more false positives "
            "and lower Precision), leaving class-level F1 statistically flat vs. `E1` (and slightly behind `E1_darkaug`). "
            "Do NOT claim `E5 v2` solves or decisively improves rare-class differentiation — frame it honestly as a recall/precision operating-point shift."
        )
    elif fear_f1_gain >= 1.5 and disg_f1_gain >= 1.5 and not fear_prec_drop and not disg_prec_drop:
        verdict_line = (
            "**Bottom-line verdict:** `E5 v2` **genuinely improves differentiation** on *Fear* and *Disgust* (both Recall and F1 rise without a precision collapse)."
        )
    else:
        verdict_line = (
            "**Bottom-line verdict (Mixed / Nuanced):** `E5 v2` raises Recall on both *Fear* and *Disgust* "
            f"(Fear {d1['Fear']['delta_recall_pp']:+.2f} pp, Disgust {d1['Disgust']['delta_recall_pp']:+.2f} pp), "
            f"but Precision shifts by Fear {d1['Fear']['delta_precision_pp']:+.2f} pp / Disgust {d1['Disgust']['delta_precision_pp']:+.2f} pp, "
            f"leaving F1 deltas of Fear {fear_f1_gain:+.2f} pp (Welch p={wt1['Fear']['f1']['p_value']:.4f}) and "
            f"Disgust {disg_f1_gain:+.2f} pp (Welch p={wt1['Disgust']['f1']['p_value']:.4f}). "
            "Report this transparently as a recall-biased trade-off (amplified by inverse-sqrt class weights + deeper projection head) rather than an unqualified rare-class breakthrough."
        )
    lines.append(verdict_line)
    lines.append("")
    return "\n".join(lines)


def main():
    data = compute_per_class_audit()
    out_json = ROOT / "reports" / "rare_class_audit.json"
    out_md = ROOT / "reports" / "rare_class_audit.md"
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    md_text = format_md(data)
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
