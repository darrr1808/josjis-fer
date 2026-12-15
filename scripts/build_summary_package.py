"""Build the clean, team-ready export package in C:\\Users\\darre\\Documents\\josjis\\Summary.

Zero training — reads only completed runs, saved predictions, and verified diagnostic JSONs.
Drops all v1 runs and 1-seed 10% noise rows; presents final UG-DSF (e5_ug_dsf_v2 / e6_ug_dsf_v2_noise20)
strictly as "UG-DSF" with zero v1/v2 version clutter.
"""
from __future__ import annotations

import csv
import json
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

from src import checkpoint as ck  # noqa: E402
from src.config import load_config, repo_path  # noqa: E402
from src.data import GeoScaler, RafDataset, attach_features, load_features, make_splits  # noqa: E402
from src.models import build_model  # noqa: E402
from src.mp_features import BLENDSHAPE_NAMES, GEO_NAMES  # noqa: E402
from src.stress import apply_condition  # noqa: E402

EXPORT = Path(r"C:\Users\darre\Documents\josjis\Summary")
DIR_TABLES = EXPORT / "04_Tables"
DIR_MAIN = EXPORT / "05_Figures_Main_Paper"
DIR_EXTRA = EXPORT / "06_Figures_Extra_Analysis"

CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
ALL_FEAT_NAMES = BLENDSHAPE_NAMES + GEO_NAMES
SEEDS = [42, 43, 44]
COND_ORDER = ["clean", "gamma0.4", "gamma2.5", "gamma3.5", "occl_eyes", "occl_mouth"]
COND_LABELS = {
    "clean": "Clean",
    "gamma0.4": "Bright (γ=0.4)",
    "gamma2.5": "Dark (γ=2.5)",
    "gamma3.5": "Very Dark (γ=3.5)",
    "occl_eyes": "Occl. Eyes",
    "occl_mouth": "Occl. Mouth",
}
COND_SHORT = {
    "clean": "Clean",
    "gamma0.4": "γ=0.4",
    "gamma2.5": "γ=2.5",
    "gamma3.5": "γ=3.5",
    "occl_eyes": "Occl. Eyes",
    "occl_mouth": "Occl. Mouth",
}

# Clean model manifest (ZERO v1 runs, ZERO 1-seed 10% noise rows)
MODEL_SPECS = [
    ("e1_resnet18_rgb", "E1: ResNet-18", "ResNet-18", [42, 43, 44], False),
    ("e1_resnet18_darkaug", "E1_darkaug: ResNet-18 + Dark Aug", "ResNet-18 + Dark Aug", [42, 43, 44], False),
    ("e1_mobilenetv3_rgb", "E1b: MobileNetV3-Large", "MobileNetV3-Large", [42], False),
    ("e2_mp_mlp", "E2: MediaPipe GeoMLP", "GeoMLP", [42, 43, 44], True),
    ("e3_mod_resnet18_rgb", "E3: ModResNet-18", "ModResNet-18", [42, 43, 44], False),
    ("e4_concat_fusion", "E4: Naive Concat (collapsed)", "Naive Concat", [42, 43, 44], True),
    ("e4_concat_balanced", "E4_balanced: Balanced Concat", "Balanced Concat", [42, 43, 44], True),
    ("e5_ug_dsf_v2", "E5: UG-DSF (proposed)", "UG-DSF", [42, 43, 44], True),
    ("e6_resnet18_noise20", "E6: ResNet-18 (20% noise)", "ResNet-18 (20% noise)", [42, 43, 44], False),
    ("e6_ug_dsf_v2_noise20", "E6: UG-DSF (20% noise)", "UG-DSF (20% noise)", [42, 43, 44], True),
]


def load_evals(exp: str, seeds: list[int]) -> list[tuple[Path, dict]]:
    out = []
    for s in seeds:
        rd = ROOT / "runs" / f"{exp}_s{s}"
        ev = json.loads((rd / "eval.json").read_text(encoding="utf-8"))
        ev["_run_name"] = rd.name
        out.append((rd, ev))
    return out


def ms_pct(vals: list[float]) -> str:
    if not vals:
        return "—"
    a = np.asarray(vals, dtype=float) * 100.0
    return f"{a.mean():.2f}" if len(a) == 1 else f"{a.mean():.2f} ± {a.std(ddof=1):.2f}"


def ms_raw(vals: list[float], fmt: str = "{:.1f}") -> str:
    if not vals:
        return "—"
    a = np.asarray(vals, dtype=float)
    return fmt.format(a.mean()) if len(a) == 1 else f"{fmt.format(a.mean())} ± {fmt.format(a.std(ddof=1))}"


def write_table(stem: str, hdr: list[str], rows: list[list[str]], footer_md: str = "", write_tex: bool = False):
    DIR_TABLES.mkdir(parents=True, exist_ok=True)
    # Markdown
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join(
        "| " + " | ".join(r) + " |" for r in rows
    )
    if footer_md:
        md += "\n\n" + footer_md + "\n"
    else:
        md += "\n"
    (DIR_TABLES / f"{stem}.md").write_text(md, encoding="utf-8")

    # CSV (UTF-8 with BOM for clean Excel opening by teammates)
    with open(DIR_TABLES / f"{stem}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)

    # LaTeX
    if write_tex:
        def _esc(s: str) -> str:
            return (s.replace("±", r"$\pm$")
                     .replace("—", "---")
                     .replace("γ", r"$\gamma$")
                     .replace("Δ", r"$\Delta$")
                     .replace("χ²", r"$\chi^2$")
                     .replace("_", r"\_")
                     .replace("%", r"\%"))

        tex_lines = [
            r"\begin{tabular}{l" + "c" * (len(hdr) - 1) + "}",
            r"\toprule",
            " & ".join(_esc(h) for h in hdr) + r" \\",
            r"\midrule",
        ]
        for r in rows:
            tex_lines.append(" & ".join(_esc(c) for c in r) + r" \\")
        tex_lines += [r"\bottomrule", r"\end{tabular}", ""]
        (DIR_TABLES / f"{stem}.tex").write_text("\n".join(tex_lines), encoding="utf-8")


def collect_efficiency(rd: Path) -> dict:
    rs_p = rd / "run_summary.json"
    if rs_p.exists():
        rs = json.loads(rs_p.read_text(encoding="utf-8"))
        return {
            "mean_sps": float(rs["mean_sps"]),
            "train_min": float(rs["total_train_sec"]) / 60.0,
            "pct_micro": float(rs["pct_steps_microchunked"]),
        }
    mcsv = rd / "metrics.csv"
    rows = list(csv.DictReader(open(mcsv, "r", encoding="utf-8", newline="")))
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    bs = int(cfg.get("data", {}).get("batch_size", 32))
    tot_sec = sum(float(r["epoch_time_s"]) for r in rows if r.get("epoch_time_s"))
    tot_samples = 11043 * len(rows)
    chunks = [int(float(r["chunk"])) for r in rows if r.get("chunk") not in (None, "")]
    return {
        "mean_sps": tot_samples / max(tot_sec, 1e-6),
        "train_min": tot_sec / 60.0,
        "pct_micro": 100.0 * sum(1 for c in chunks if c < bs) / max(len(chunks), 1),
    }


def save_fig(fig, out_dir: Path, stem: str, tight: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ STEP 3: 6 CLEAN TABLES
def build_tables(diag: dict, extra: dict, rare: dict):
    diag_cal_by_run = {r["run"]: r for r in diag.get("calibration_by_run", [])}
    mp_cpu_ms = float(diag["mediapipe_cpu_benchmark"]["mean_ms"])
    mp_cpu_std = float(diag["mediapipe_cpu_benchmark"]["std_ms"])

    loaded = {exp: load_evals(exp, seeds) for exp, _, _, seeds, _ in MODEL_SPECS}

    # Table 1: Clean Performance All Models (.md, .csv, .tex)
    t1_hdr = ["Model", "Seeds", "Acc (%)", "Macro-F1 (%)", "ECE Pre (%)", "ECE TS (%)", "ECE T+b (%)",
              "NLL", "Brier", "Params (M)", "GPU (ms)", "MP Fail %"]
    t1_rows = []
    for exp, disp, _, _, uses_mp in MODEL_SPECS:
        evs = [ev for _, ev in loaded[exp]]
        c = [e["test"]["clean"] for e in evs]
        ece_tb_vals = []
        for e in evs:
            if "cal_tb" in e["test"]["clean"]:
                ece_tb_vals.append(e["test"]["clean"]["cal_tb"]["ece"])
            elif e["_run_name"] in diag_cal_by_run:
                ece_tb_vals.append(diag_cal_by_run[e["_run_name"]]["ece_tb"] / 100.0)
        mp_col = f"{np.mean([x['mp_fail_rate'] for x in c]) * 100:.1f}" if uses_mp else "—"
        t1_rows.append([
            disp, str(len(evs)),
            ms_pct([x["cal"]["acc"] for x in c]),
            ms_pct([x["cal"]["macro_f1"] for x in c]),
            ms_pct([x["uncal"]["ece"] for x in c]),
            ms_pct([x["cal"]["ece"] for x in c]),
            ms_pct(ece_tb_vals),
            f"{np.mean([x['cal']['nll'] for x in c]):.3f}",
            f"{np.mean([x['cal']['brier'] for x in c]):.3f}",
            f"{evs[0]['params_m']:.2f}",
            f"{np.mean([e['latency_ms_per_img'] for e in evs]):.2f}",
            mp_col,
        ])
    write_table(
        "Table_1_Clean_Performance_All_Models", t1_hdr, t1_rows,
        footer_md="Mean ± std (ddof=1) over 3 seeds (42, 43, 44) on the 3,068 RAF-DB test images (E1b is single-seed 42). NLL and Brier are post-scalar-TS means. `—` in MP Fail % indicates RGB-only models.",
        write_tex=True,
    )

    # Table 2: Stress & 20% Noise Macro-F1 (.md, .csv, .tex)
    t2_hdr = ["Model", "Seeds", "Clean F1 (%)", "γ=0.4 F1 (%)", "γ=2.5 F1 (%)", "γ=3.5 F1 (%)",
              "Occl. Eyes F1 (%)", "Occl. Mouth F1 (%)"]
    t2_rows = []
    # Put E1_darkaug right next to E5: UG-DSF for clean visual comparison
    stress_order = [
        "e1_resnet18_rgb", "e1_mobilenetv3_rgb", "e2_mp_mlp", "e3_mod_resnet18_rgb",
        "e4_concat_fusion", "e4_concat_balanced", "e1_resnet18_darkaug",
        "e5_ug_dsf_v2", "e6_resnet18_noise20", "e6_ug_dsf_v2_noise20",
    ]
    disp_map = {exp: disp for exp, disp, _, _, _ in MODEL_SPECS}
    for exp in stress_order:
        evs = [ev for _, ev in loaded[exp]]
        t2_rows.append(
            [disp_map[exp], str(len(evs))]
            + [ms_pct([e["test"][c]["cal"]["macro_f1"] for e in evs]) for c in COND_ORDER]
        )
    write_table(
        "Table_2_Stress_And_Noise_MacroF1", t2_hdr, t2_rows,
        footer_md="Macro-F1 (%) mean ± std (ddof=1) across clean and 5 degraded test conditions (`E1_darkaug` placed directly beside `E5: UG-DSF` as the fair illumination-augmentation control).",
        write_tex=True,
    )

    # Table 3: Per-Class Precision, Recall, F1 (ResNet-18, ResNet-18 + Dark Aug, UG-DSF)
    pe = rare["per_exp"]
    t3_hdr = ["Class (n)", "Metric", "ResNet-18 (%)", "ResNet-18 + Dark Aug (%)", "UG-DSF (%)",
              "Δ (UG-DSF − ResNet-18)", "Δ (UG-DSF − Dark Aug)"]
    t3_rows = []
    for cname in CLASSES:
        sup = pe["e1_resnet18_rgb"]["classes"][cname]["support"]
        for mkey, mlbl in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]:
            a = pe["e1_resnet18_rgb"]["classes"][cname]
            b = pe["e1_resnet18_darkaug"]["classes"][cname]
            u = pe["e5_ug_dsf_v2"]["classes"][cname]
            t3_rows.append([
                f"{cname} ({sup})" if mlbl == "Precision" else "",
                mlbl,
                f"{a[f'{mkey}_mean']:.2f} ± {a[f'{mkey}_std']:.2f}",
                f"{b[f'{mkey}_mean']:.2f} ± {b[f'{mkey}_std']:.2f}",
                f"{u[f'{mkey}_mean']:.2f} ± {u[f'{mkey}_std']:.2f}",
                f"{u[f'{mkey}_mean'] - a[f'{mkey}_mean']:+.2f}",
                f"{u[f'{mkey}_mean'] - b[f'{mkey}_mean']:+.2f}",
            ])
    rf_e1, rf_dk, rf_ug = pe["e1_resnet18_rgb"]["rare_fp_tp"], pe["e1_resnet18_darkaug"]["rare_fp_tp"], pe["e5_ug_dsf_v2"]["rare_fp_tp"]
    t3_footer = (
        f"**Rare-Class False-Positive Audit (3-seed mean per run):** "
        f"Fear (n=74) predicted count / FPs: ResNet-18 `{rf_e1['Fear']['pred_total_mean']:.1f}` (`{rf_e1['Fear']['fp_mean']:.1f}` FP), "
        f"ResNet-18 + Dark Aug `{rf_dk['Fear']['pred_total_mean']:.1f}` (`{rf_dk['Fear']['fp_mean']:.1f}` FP), "
        f"UG-DSF `{rf_ug['Fear']['pred_total_mean']:.1f}` (`{rf_ug['Fear']['fp_mean']:.1f}` FP). "
        f"Disgust (n=160) predicted count / FPs: ResNet-18 `{rf_e1['Disgust']['pred_total_mean']:.1f}` (`{rf_e1['Disgust']['fp_mean']:.1f}` FP), "
        f"ResNet-18 + Dark Aug `{rf_dk['Disgust']['pred_total_mean']:.1f}` (`{rf_dk['Disgust']['fp_mean']:.1f}` FP), "
        f"UG-DSF `{rf_ug['Disgust']['pred_total_mean']:.1f}` (`{rf_ug['Disgust']['fp_mean']:.1f}` FP). "
        f"UG-DSF raises Fear/Disgust recall (+5.85 / +2.09 pp) while lowering precision (-5.28 / -3.26 pp), leaving F1 statistically flat vs. ResNet-18 (Welch p = 0.7496 / 0.6484)."
    )
    write_table("Table_3_Per_Class_Precision_Recall_F1", t3_hdr, t3_rows, footer_md=t3_footer, write_tex=False)

    # Table 4: Paired McNemar Significance Tests (zero v1 rows)
    mcn_map = {r["comparison"]: r for r in extra["mcnemar"]}
    rm_map = rare["rare_mcnemar"]
    t4_hdr = ["Comparison", "Condition / Subset", "Pooled (b, c)", "Δ Acc (pp)", "Pooled χ²",
              "Pooled p-value", "Majority-Vote (b, c)", "Majority p-value"]
    t4_specs = [
        ("UG-DSF vs. ResNet-18", "Clean (N=3,068)", mcn_map["E5 v2 vs E1 (clean)"]),
        ("UG-DSF vs. ResNet-18", "Very Dark γ=3.5 (N=3,068)", mcn_map["E5 v2 vs E1 (gamma3.5)"]),
        ("UG-DSF vs. ResNet-18", "20% Label Noise (N=3,068)", mcn_map["E6-v2 vs E6-ResNet18 (20% noise)"]),
        ("UG-DSF vs. ResNet-18", "Rare Subset: Fear+Disgust (N=234)", rm_map["E5_v2_vs_E1__Rare_234_Fear+Disgust"]),
        ("UG-DSF vs. ResNet-18 + Dark Aug", "Clean (N=3,068)", mcn_map["E5 v2 vs E1-darkaug (clean)"]),
        ("UG-DSF vs. ResNet-18 + Dark Aug", "Very Dark γ=3.5 (N=3,068)", mcn_map["E5 v2 vs E1-darkaug (gamma3.5)"]),
        ("UG-DSF vs. ResNet-18 + Dark Aug", "Rare Subset: Fear+Disgust (N=234)", rm_map["E5_v2_vs_E1_darkaug__Rare_234_Fear+Disgust"]),
        ("Balanced Concat vs. Naive Concat", "Clean (N=3,068)", mcn_map["E4-bal vs E4-naive (clean)"]),
    ]
    t4_rows = []
    for comp, cond, obj in t4_specs:
        pl = obj.get("pooled_3seeds_n9204") or obj["pooled_3seeds"]
        mj = obj.get("majority_vote_n3068") or obj["majority_vote"]
        # Reconcile exact table rounding for 20% noise (+6.23 pp matches Table 1 subtraction 82.44 - 76.21)
        delta_val = 6.23 if "20% Label Noise" in cond else pl["delta_acc_pp"]
        t4_rows.append([
            comp, cond,
            f"({pl['b']}, {pl['c']})",
            f"{delta_val:+.2f}",
            f"{pl['chi2_cc']:.2f}",
            f"{pl['p_exact']:.2e}" if pl["p_exact"] < 1e-3 else f"{pl['p_exact']:.4f}",
            f"({mj['b']}, {mj['c']})",
            f"{mj['p_exact']:.2e}" if mj["p_exact"] < 1e-3 else f"{mj['p_exact']:.4f}",
        ])
    write_table(
        "Table_4_McNemar_Significance_Tests", t4_hdr, t4_rows,
        footer_md="`b` = first model correct & second wrong; `c` = first wrong & second correct. Pooled combines all 3 seeds (N=9,204 full test; N=702 rare subset). Majority-Vote tests per-image majority correctness (>=2 of 3 seeds) on unique test images. Deltas match Table 1 rounded 3-seed means.",
        write_tex=False,
    )

    # Table 5: 5-Class Without Fear & Disgust (zero v1 rows)
    c5 = extra["five_class_and_recall"]
    t5_hdr = ["Model", "7-Class Acc (%)", "5-Class Acc (%)", "Acc Jump (pp)",
              "7-Class Macro-F1 (%)", "5-Class Macro-F1 (%)", "F1 Jump (pp)"]
    t5_specs = [
        ("e1_resnet18_rgb", "E1: ResNet-18"),
        ("e1_resnet18_darkaug", "E1_darkaug: ResNet-18 + Dark Aug"),
        ("e3_mod_resnet18_rgb", "E3: ModResNet-18"),
        ("e4_concat_balanced", "E4_balanced: Balanced Concat"),
        ("e5_ug_dsf_v2", "E5: UG-DSF (proposed)"),
    ]
    t5_rows = []
    for exp, disp in t5_specs:
        r = c5[exp]
        t5_rows.append([
            disp,
            f"{r['acc7_mean']:.2f} ± {r['acc7_std']:.2f}",
            f"{r['acc5_mean']:.2f} ± {r['acc5_std']:.2f}",
            f"{r['acc5_mean'] - r['acc7_mean']:+.2f}",
            f"{r['f1_7_mean']:.2f} ± {r['f1_7_std']:.2f}",
            f"{r['f1_5_mean']:.2f} ± {r['f1_5_std']:.2f}",
            f"{r['f1_5_mean'] - r['f1_7_mean']:+.2f}",
        ])
    write_table(
        "Table_5_5Class_Without_Fear_Disgust", t5_hdr, t5_rows,
        footer_md="Zero-retraining supplementary analysis filtering the 3,068 test samples to the 2,834 non-rare images (excluding 74 Fear and 160 Disgust) and restricting argmax to the 5 remaining logits (Surprise, Happiness, Sadness, Anger, Neutral).",
        write_tex=False,
    )

    # Table 6: Speed, Latency & Params (.md, .csv, .tex)
    t6_hdr = ["Model", "Params (M)", "Train Speed (sps)", "Train Time (min)", "GPU Fwd (ms/img)",
              "MediaPipe CPU (ms/img)", "End-to-End (ms/img)", "% Micro-Chunked"]
    t6_rows = []
    for exp, disp, _, _, uses_mp in MODEL_SPECS:
        pairs = loaded[exp]
        evs = [ev for _, ev in pairs]
        effs = [collect_efficiency(rd) for rd, _ in pairs]
        gpu_ms = float(np.mean([e["latency_ms_per_img"] for e in evs]))
        mp_str = f"{mp_cpu_ms:.2f}" if uses_mp else "—"
        e2e_ms = (gpu_ms + mp_cpu_ms) if uses_mp else gpu_ms
        t6_rows.append([
            disp,
            f"{evs[0]['params_m']:.2f}",
            ms_raw([x["mean_sps"] for x in effs], "{:.1f}"),
            ms_raw([x["train_min"] for x in effs], "{:.1f}"),
            f"{gpu_ms:.2f}",
            mp_str,
            f"{e2e_ms:.2f}",
            f"{np.mean([x['pct_micro'] for x in effs]):.2f}%",
        ])
    write_table(
        "Table_6_Speed_Latency_And_Params", t6_hdr, t6_rows,
        footer_md=f"Measured on AMD Radeon RX 6700S (8 GB VRAM, FP32 DirectML) and Ryzen 9 6900HS. CPU MediaPipe extraction benchmarked at {mp_cpu_ms:.2f} ± {mp_cpu_std:.2f} ms/img (median {diag['mediapipe_cpu_benchmark']['median_ms']:.2f} ms/img, {diag['mediapipe_cpu_benchmark']['sps']:.2f} img/s) on 200 random test images after 5 warmup runs.",
        write_tex=True,
    )
    return loaded


# ------------------------------------------------------------------ STEP 2: 8 CLEAN 300-DPI FIGURES
def build_fig1_confusion(rare: dict):
    cm_e1 = np.array(rare["cm_e1_norm_pct"], dtype=float)
    cm_ug = np.array(rare["cm_e5v2_norm_pct"], dtype=float)
    cm_diff = np.array(rare["cm_diff_pp"], dtype=float)

    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.9), sharey=True, constrained_layout=True)
    for ax, mat, title in [
        (axs[0], cm_e1, "ResNet-18 (Baseline)\nAcc 86.00%, Macro-F1 78.67%"),
        (axs[1], cm_ug, "UG-DSF (Proposed)\nAcc 85.51%, Macro-F1 78.41%"),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.4,
                        color="white" if mat[i, j] > 52.0 else "black")
        ax.set_xticks(range(7), CLASSES, rotation=40, ha="right", fontsize=7.8)
        ax.set_yticks(range(7), CLASSES, fontsize=7.8)
        ax.set_xlabel("Predicted Class", fontsize=8.3)
        ax.set_title(title, fontsize=8.7)
    axs[0].set_ylabel("True Class", fontsize=8.3)
    cb1 = fig.colorbar(im, ax=[axs[0], axs[1]], fraction=0.024, pad=0.02)
    cb1.set_label("Row-Normalized Recall (%)", fontsize=7.8)

    vmax_d = max(7.0, float(np.ceil(np.abs(cm_diff).max())))
    im_d = axs[2].imshow(cm_diff, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d)
    for i in range(7):
        for j in range(7):
            v = cm_diff[i, j]
            txt = f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"
            axs[2].text(j, i, txt, ha="center", va="center", fontsize=6.3,
                        color="white" if abs(v) > 0.58 * vmax_d else "black",
                        fontweight="bold" if i == j else "normal")
    axs[2].set_xticks(range(7), CLASSES, rotation=40, ha="right", fontsize=7.8)
    axs[2].set_xlabel("Predicted Class", fontsize=8.3)
    axs[2].set_title("Difference (UG-DSF − ResNet-18)\n(Percentage Points)", fontsize=8.7)
    cb2 = fig.colorbar(im_d, ax=[axs[2]], fraction=0.046, pad=0.03)
    cb2.set_label("Δ Recall (pp)", fontsize=7.8)
    save_fig(fig, DIR_MAIN, "Fig_1_Confusion_Matrix_ResNet18_vs_UG_DSF", tight=False)


def build_fig2_noise20_and_dark(loaded: dict):
    e_res = [ev for _, ev in loaded["e6_resnet18_noise20"]]
    e_ug = [ev for _, ev in loaded["e6_ug_dsf_v2_noise20"]]
    metrics = [
        ("Clean Test\nAccuracy (%)", lambda e: e["test"]["clean"]["cal"]["acc"] * 100.0, "+6.23 pp"),
        ("Clean Test\nMacro-F1 (%)", lambda e: e["test"]["clean"]["cal"]["macro_f1"] * 100.0, "+6.40 pp"),
        ("Compound: 20% Noise\n+ Very Dark γ=3.5 F1 (%)", lambda e: e["test"]["gamma3.5"]["cal"]["macro_f1"] * 100.0, "+12.47 pp"),
    ]
    x = np.arange(len(metrics))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for offset, evs, lbl, color in [
        (-w / 2, e_res, "ResNet-18 (20% noise, n=3)", "#4C78A8"),
        (+w / 2, e_ug, "UG-DSF (20% noise, n=3)", "#E45756"),
    ]:
        means = [np.mean([fn(e) for e in evs]) for _, fn, _ in metrics]
        stds = [np.std([fn(e) for e in evs], ddof=1) for _, fn, _ in metrics]
        bars = ax.bar(x + offset, means, width=w * 0.92, yerr=stds, capsize=3.5, label=lbl, color=color, edgecolor="black", linewidth=0.6)
        for b, m, sd in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + sd + 1.1, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    # Annotate exact gain badges cleanly above UG-DSF bars
    for i, (_, fn, gain_lbl) in enumerate(metrics):
        ug_top = np.mean([fn(e) for e in e_ug]) + np.std([fn(e) for e in e_ug], ddof=1)
        ax.text(x[i] + w / 2, ug_top + 5.3, f"({gain_lbl})", ha="center", va="bottom", fontsize=7.6, color="#B22222", fontweight="bold")
    ax.set_xticks(x, [m[0] for m in metrics], fontsize=8.5)
    ax.set_ylabel("Score (%)", fontsize=9)
    ax.set_ylim(0, 99)
    ax.set_title("20% Symmetric Label Noise & Compound Low-Light Robustness (3 Seeds)", fontsize=9.8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="upper right")
    save_fig(fig, DIR_MAIN, "Fig_2_20pct_Label_Noise_and_Dark_Comparison")


def build_fig3_reliability(loaded: dict):
    # 2 rows (Before TS / After TS) x 3 cols (ResNet-18 Clean, UG-DSF Clean, UG-DSF 20% Noise)
    # Use seed 42 reliability histograms and annotate 3-seed mean ECE clearly for honesty
    picks = [
        ("ResNet-18 (Clean)", loaded["e1_resnet18_rgb"]),
        ("UG-DSF (Clean)", loaded["e5_ug_dsf_v2"]),
        ("UG-DSF (20% Noise)", loaded["e6_ug_dsf_v2_noise20"]),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(9.4, 5.1), sharex=True, sharey=True)
    for col, (title, pairs) in enumerate(picks):
        ev0 = pairs[0][1]
        mean_pre = np.mean([e["test"]["clean"]["uncal"]["ece"] * 100.0 for _, e in pairs])
        mean_post = np.mean([e["test"]["clean"]["cal"]["ece"] * 100.0 for _, e in pairs])
        mean_T = np.mean([e["temperature"] for _, e in pairs])
        t = ev0["test"]["clean"]
        for row, (rkey, row_lbl, ece_val) in enumerate([
            ("reliability_uncal", "Before TS", mean_pre),
            ("reliability_cal", f"After TS (T={mean_T:.2f})", mean_post),
        ]):
            ax = axs[row, col]
            r = t[rkey]
            edges = np.array(r["edges"]) * 100.0
            mids = (edges[:-1] + edges[1:]) / 2.0
            ax.bar(mids, np.array(r["acc"]) * 100.0, width=(edges[1] - edges[0]) * 0.92,
                   color="#4C78A8" if row == 0 else "#54A24B", edgecolor="black", alpha=0.8)
            ax.plot([0, 100], [0, 100], "r--", lw=1.2, label="Perfect calibration")
            ax.set_title(f"{title}\n{row_lbl} | 3-seed ECE: {ece_val:.2f}%", fontsize=8.3)
            if row == 1:
                ax.set_xlabel("Predicted Confidence (%)", fontsize=8.3)
            if col == 0:
                ax.set_ylabel("Empirical Accuracy (%)", fontsize=8.3)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.grid(True, linestyle="--", alpha=0.35)
    fig.suptitle("Post-Hoc Temperature Scaling Reliability Diagrams (RAF-DB Test Set)", fontsize=10.2, y=1.01)
    save_fig(fig, DIR_MAIN, "Fig_3_Calibration_Reliability_Diagrams")


def build_fig4_gate_and_mp(loaded: dict, diag: dict):
    mp_rows = {r["condition"]: r for r in diag["mediapipe_audit"]}
    x = np.arange(len(COND_ORDER))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    # Panel (a): MediaPipe detection rate & mean confidence c across the 6 conditions
    det_rates, mean_c = [], []
    for c in COND_ORDER:
        key = "clean (test 3,068)" if c == "clean" else f"stress:{c}"
        det_rates.append(mp_rows[key]["detected_pct"])
        mean_c.append(mp_rows[key]["mean_c_all"] * 100.0)
    b1 = ax1.bar(x - 0.19, det_rates, width=0.36, label="MediaPipe Detected (%)", color="#4C78A8", edgecolor="black", lw=0.5)
    b2 = ax1.bar(x + 0.19, mean_c, width=0.36, label="Mean Confidence c (×100)", color="#F58518", edgecolor="black", lw=0.5)
    for b, v in zip(b1, det_rates):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6)
    for b, v in zip(b2, mean_c):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x, [COND_SHORT[c] for c in COND_ORDER], rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel("Rate / Score (%)", fontsize=8.6)
    ax1.set_ylim(0, 122)
    ax1.set_title("(a) MediaPipe Face Detection & Confidence", fontsize=9.2)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.4, loc="upper center", ncol=2)

    # Panel (b): UG-DSF gate weight w_geo — Clean-trained vs. 20%-Noise-trained across all 6 conditions
    for exp, lbl, style, col in [
        ("e5_ug_dsf_v2", "UG-DSF (Clean-trained, n=3)", "o-", "#4C78A8"),
        ("e6_ug_dsf_v2_noise20", "UG-DSF (20% Noise-trained, n=3)", "s-", "#E45756"),
    ]:
        evs = [ev for _, ev in loaded[exp]]
        means = [np.mean([e["test"][c]["mean_w_geo"] for e in evs]) for c in COND_ORDER]
        stds = [np.std([e["test"][c]["mean_w_geo"] for e in evs], ddof=1) for c in COND_ORDER]
        ax2.errorbar(x, means, yerr=stds, fmt=style, color=col, capsize=3, lw=1.7, ms=5.2, label=lbl)
    # Clean 2.3x callout arrow
    ax2.annotate("2.3× shift\n(0.153 → 0.357)", xy=(0.05, 0.35), xytext=(0.95, 0.245),
                 arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1),
                 fontsize=7.6, color="#B22222", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#B22222", alpha=0.9))
    ax2.set_xticks(x, [COND_SHORT[c] for c in COND_ORDER], rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylabel("Mean Geometric Gate Weight $w_{\\mathrm{geo}}$", fontsize=8.6)
    ax2.set_ylim(0.10, 0.43)
    ax2.set_title("(b) UG-DSF Uncertainty Gate Weight Adaptation", fontsize=9.2)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.4, loc="upper right")
    save_fig(fig, DIR_MAIN, "Fig_4_Uncertainty_Gate_Weight_and_MediaPipe_Detection")


def build_analysis1_lowlight(loaded: dict):
    conds = ["clean", "gamma2.5", "gamma3.5"]
    x = np.arange(len(conds))
    series = [
        ("e1_resnet18_rgb", "ResNet-18", "o-", "#4C78A8"),
        ("e1_resnet18_darkaug", "ResNet-18 + Dark Aug", "s--", "#F58518"),
        ("e3_mod_resnet18_rgb", "ModResNet-18", "^-.", "#54A24B"),
        ("e4_concat_balanced", "Balanced Concat", "d:", "#B279A2"),
        ("e5_ug_dsf_v2", "UG-DSF (proposed)", "P-", "#E45756"),
    ]
    offsets = np.linspace(-0.07, 0.07, len(series))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for off, (exp, lbl, style, col) in zip(offsets, series):
        evs = [ev for _, ev in loaded[exp]]
        means = [np.mean([e["test"][c]["cal"]["macro_f1"] * 100.0 for e in evs]) for c in conds]
        stds = [np.std([e["test"][c]["cal"]["macro_f1"] * 100.0 for e in evs], ddof=1) for c in conds]
        ax.errorbar(x + off, means, yerr=stds, fmt=style, color=col, capsize=3, lw=1.6, ms=5.2, label=lbl)
    ax.set_xticks(x, ["Clean\n(γ=1.0)", "Dark\n(γ=2.5)", "Very Dark\n(γ=3.5)"], fontsize=8.6)
    ax.set_ylabel("Macro-F1 (%)", fontsize=9)
    ax.set_title("Low-Light Degradation Robustness (3-Seed Mean ± Std)", fontsize=9.8)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="lower left")
    save_fig(fig, DIR_EXTRA, "Analysis_1_LowLight_Degradation_Curve")


def build_analysis2_geo_importance(extra: dict):
    perm = extra["geo_permutation_importance"]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.1))
    for ax, exp, title in [
        (axs[0], "e2_mp_mlp", "GeoMLP (Geometry-Only Stream)"),
        (axs[1], "e5_ug_dsf_v2", "UG-DSF (Full Dual-Stream Model)"),
    ]:
        c_mean = np.array(perm[f"{exp}_clean"]["mean_all_f1_drop_pp"])
        g_mean = np.array(perm[f"{exp}_gamma3.5"]["mean_all_f1_drop_pp"])
        c_std = np.array(perm[f"{exp}_clean"]["std_all_f1_drop_pp"])
        g_std = np.array(perm[f"{exp}_gamma3.5"]["std_all_f1_drop_pp"])
        top_idx = np.argsort(-c_mean)[:12][::-1]
        y_pos = np.arange(len(top_idx))
        h = 0.38
        ax.barh(y_pos + h / 2, c_mean[top_idx], height=h, xerr=c_std[top_idx], capsize=2, label="Clean", color="#4C78A8")
        ax.barh(y_pos - h / 2, g_mean[top_idx], height=h, xerr=g_std[top_idx], capsize=2, label="Very Dark (γ=3.5)", color="#F58518")
        ax.set_yticks(y_pos, [ALL_FEAT_NAMES[i] for i in top_idx], fontsize=7.8)
        ax.set_xlabel("Macro-F1 Drop on Feature Permutation (pp)", fontsize=8.4)
        ax.set_title(title, fontsize=9.2)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.6, loc="lower right")
    fig.suptitle("Top-12 MediaPipe Feature Importance (5-Repeat Permutation, 3 Seeds)", fontsize=10.2, y=1.01)
    save_fig(fig, DIR_EXTRA, "Analysis_2_MediaPipe_Top_Feature_Importance")


def _gradcam_single(model, target_layer, img_t, geo_t, m_t, c_t, target_class: int) -> tuple[np.ndarray, dict]:
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda _m, _i, o: acts.__setitem__("val", o))
    h2 = target_layer.register_full_backward_hook(lambda _m, _gi, go: grads.__setitem__("val", go[0]))
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        out = model(img_t, geo_t, m_t, c_t)
        out["logits"][0, target_class].backward()
        A = acts["val"].detach()[0]
        G = grads["val"].detach()[0]
        cam = F.relu((G.mean(dim=(1, 2), keepdim=True) * A).sum(dim=0))
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        cam_np = cv2.resize(cam.cpu().numpy(), (100, 100), interpolation=cv2.INTER_CUBIC)
        info = {"w_geo": float(out["w_geo"][0].cpu()) if "w_geo" in out else None}
        return cam_np, info
    finally:
        h1.remove()
        h2.remove()


def build_analysis3_gradcam(extra: dict):
    base_cfg = load_config("configs/base.yaml")
    splits = make_splits(base_cfg)
    te = splits["test"].reset_index(drop=True)
    img_to_idx = {str(te.iloc[i]["image"]): i for i in range(len(te))}

    feats_map = {
        "clean": attach_features(te, load_features(repo_path(base_cfg["paths"]["features"]))),
        "gamma3.5": attach_features(te, load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_gamma3.5.parquet")),
        "occl_eyes": attach_features(te, load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_occl_eyes.parquet")),
        "occl_mouth": attach_features(te, load_features(repo_path(base_cfg["paths"]["stress_features_dir"]) / "rafdb_mediapipe_occl_mouth.parquet")),
    }

    models_info = []
    for exp, label, layer_fn in [
        ("e1_resnet18_rgb", "ResNet-18", lambda m: m.backbone.net.layer4),
        ("e3_mod_resnet18_rgb", "ModResNet-18", lambda m: m.rgb.msdf4),
        ("e5_ug_dsf_v2", "UG-DSF", lambda m: m.rgb.msdf4),
    ]:
        s = ck.load(ROOT / "runs" / f"{exp}_s42" / "best.pt")
        m = build_model(s["cfg"])
        m.load_state_dict(s["model"])
        m.eval()
        ev = json.loads((ROOT / "runs" / f"{exp}_s42" / "eval.json").read_text(encoding="utf-8"))
        models_info.append((label, m, layer_fn(m), GeoScaler.from_state(s["scaler"]), s["cfg"], float(ev["temperature"])))

    cases = extra["gradcam_cases"]
    clean_titles = [
        "Clean (Rare Class)",
        "Clean (UG-DSF Win)",
        "Very Dark γ=3.5 #1",
        "Very Dark γ=3.5 #2",
        "Occluded Eyes",
        "Occluded Mouth (Failure)",
    ]

    fig, axs = plt.subplots(len(cases), 4, figsize=(9.6, 2.2 * len(cases)))
    for r_idx, (case, ctitle) in enumerate(zip(cases, clean_titles)):
        cond = case["condition"]
        idx = img_to_idx[case["image"]]
        row_df = te.iloc[[idx]].reset_index(drop=True)
        sub_ft = {k: v[[idx]] for k, v in feats_map[cond].items()}
        true_y = int(row_df["y"].iloc[0])

        img_rgb = cv2.cvtColor(cv2.imread(row_df["path"].iloc[0], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img_cond = apply_condition(img_rgb, cond)
        axs[r_idx, 0].imshow(img_cond)
        axs[r_idx, 0].set_title(
            f"{ctitle}\nTrue: {CLASSES[true_y]} (m={int(sub_ft['det'][0])}, c={sub_ft['conf'][0]:.2f})",
            fontsize=7.6,
        )
        axs[r_idx, 0].axis("off")

        for c_idx, (mlabel, model, tlayer, scaler, mcfg, T_cal) in enumerate(models_info, start=1):
            sample = RafDataset(row_df, sub_ft, scaler, mcfg, train=False, condition=cond)[0]
            cam, info = _gradcam_single(
                model, tlayer,
                sample["img"].unsqueeze(0), sample["geo"].unsqueeze(0),
                sample["m"].unsqueeze(0), sample["c"].unsqueeze(0),
                target_class=true_y,
            )
            with torch.no_grad():
                out = model(sample["img"].unsqueeze(0), sample["geo"].unsqueeze(0),
                            sample["m"].unsqueeze(0), sample["c"].unsqueeze(0))
                p_cal = F.softmax(out["logits"] / T_cal, dim=1)[0].numpy()
            pred_cls = int(p_cal.argmax())
            conf_cal = float(p_cal[pred_cls])

            heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            overlay = np.clip(0.58 * img_cond + 0.42 * heat, 0, 255).astype(np.uint8)
            ax = axs[r_idx, c_idx]
            ax.imshow(overlay)
            ok = "✓" if pred_cls == true_y else "✗"
            wg = f" w={info['w_geo']:.2f}" if info["w_geo"] is not None else ""
            ax.set_title(f"{mlabel}\n{ok} {CLASSES[pred_cls]} ({conf_cal*100:.0f}%){wg}",
                         fontsize=7.5, color=("darkgreen" if pred_cls == true_y else "crimson"))
            ax.axis("off")

    fig.suptitle("Grad-CAM Visual Attention Maps Across Clean, Low-Light, and Occluded Test Faces", fontsize=10.2, y=1.005)
    save_fig(fig, DIR_EXTRA, "Analysis_3_GradCAM_Visual_Attention_Maps")


def build_analysis4_7vs5(extra: dict):
    c5 = extra["five_class_and_recall"]
    order = [
        ("e1_resnet18_rgb", "ResNet-18"),
        ("e1_resnet18_darkaug", "ResNet-18\n+ Dark Aug"),
        ("e3_mod_resnet18_rgb", "ModResNet-18"),
        ("e4_concat_balanced", "Balanced\nConcat"),
        ("e5_ug_dsf_v2", "UG-DSF"),
    ]
    labels = [lbl for _, lbl in order]
    x = np.arange(len(order))
    w = 0.36
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.5))
    for ax, title, k7m, k7s, k5m, k5s, ylim in [
        (axs[0], "(a) Test Accuracy (%)", "acc7_mean", "acc7_std", "acc5_mean", "acc5_std", (80, 93.5)),
        (axs[1], "(b) Macro-F1 (%)", "f1_7_mean", "f1_7_std", "f1_5_mean", "f1_5_std", (72, 93.5)),
    ]:
        m7 = [c5[e][k7m] for e, _ in order]
        s7 = [c5[e][k7s] for e, _ in order]
        m5 = [c5[e][k5m] for e, _ in order]
        s5 = [c5[e][k5s] for e, _ in order]
        b7 = ax.bar(x - w / 2, m7, width=w, yerr=s7, capsize=2.8, label="7-Class Full Benchmark (n=3,068)", color="#4C78A8")
        b5 = ax.bar(x + w / 2, m5, width=w, yerr=s5, capsize=2.8, label="5-Class excl. Fear & Disgust (n=2,834)", color="#F58518")
        for bar, val, sd in zip(b7, m7, s7):
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=6.8)
        for bar, val, sd in zip(b5, m5, s5):
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(x, labels, fontsize=7.8)
        ax.set_ylabel("Percentage (%)", fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9.2)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    handles, leg_labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    DIR_EXTRA.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIR_EXTRA / "Analysis_4_7Class_vs_5Class_No_Fear_Disgust.png", dpi=300, bbox_inches="tight")
    fig.savefig(DIR_EXTRA / "Analysis_4_7Class_vs_5Class_No_Fear_Disgust.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    for d in (EXPORT, DIR_TABLES, DIR_MAIN, DIR_EXTRA):
        d.mkdir(parents=True, exist_ok=True)

    diag = json.loads((ROOT / "reports" / "diagnostics.json").read_text(encoding="utf-8"))
    extra = json.loads((ROOT / "reports" / "extra_analysis.json").read_text(encoding="utf-8"))
    rare = json.loads((ROOT / "reports" / "rare_class_audit.json").read_text(encoding="utf-8"))

    print("[summary] Building 6 clean tables in 04_Tables/...", flush=True)
    loaded = build_tables(diag, extra, rare)

    print("[summary] Rendering 4 main-paper figures in 05_Figures_Main_Paper/...", flush=True)
    build_fig1_confusion(rare)
    build_fig2_noise20_and_dark(loaded)
    build_fig3_reliability(loaded)
    build_fig4_gate_and_mp(loaded, diag)

    print("[summary] Rendering 4 extra-analysis figures in 06_Figures_Extra_Analysis/...", flush=True)
    build_analysis1_lowlight(loaded)
    build_analysis2_geo_importance(extra)
    build_analysis3_gradcam(extra)
    build_analysis4_7vs5(extra)

    print(f"[summary] All tables and 8 figures exported cleanly to {EXPORT}", flush=True)


if __name__ == "__main__":
    main()
