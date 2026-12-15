"""Paper figures (300 DPI PNG + PDF) and master tables (Markdown + LaTeX) from runs/*/eval.json.

  python scripts/make_figures.py

Outputs in reports/:
  results_table.md / .tex
  stress_table.md / .tex
  efficiency_table.md / .tex
  figures/fig_lowlight_curve.{png,pdf}
  figures/fig_noise20_comparison.{png,pdf}
  figures/fig_gate_and_mp.{png,pdf}
  figures/fig_reliability_diagrams.{png,pdf}
  plus per-run reliability/confusion/gate plots.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import REPO_ROOT  # noqa: E402

CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
FIG = REPO_ROOT / "reports" / "figures"
EXCLUDED_PREFIXES = ("smoke_", "e1_convnext_tiny_rgb")

RGB_ONLY_EXPS = {
    "e1_resnet18_rgb",
    "e1_resnet18_darkaug",
    "e1_mobilenetv3_rgb",
    "e3_mod_resnet18_rgb",
    "e6_resnet18_noise10",
    "e6_resnet18_noise20",
}

DISPLAY_ORDER = [
    "e1_resnet18_rgb",
    "e1_resnet18_darkaug",
    "e1_mobilenetv3_rgb",
    "e2_mp_mlp",
    "e3_mod_resnet18_rgb",
    "e4_concat_fusion",
    "e4_concat_balanced",
    "e5_ug_dsf",
    "e5_ug_dsf_v2",
    "e6_resnet18_noise10",
    "e6_ug_dsf_noise10",
    "e6_resnet18_noise20",
    "e6_ug_dsf_noise20",
    "e6_ug_dsf_v2_noise20",
]

STRESS_ORDER = [
    "e1_resnet18_rgb",
    "e1_mobilenetv3_rgb",
    "e2_mp_mlp",
    "e3_mod_resnet18_rgb",
    "e4_concat_fusion",
    "e4_concat_balanced",
    "e1_resnet18_darkaug",
    "e5_ug_dsf",
    "e5_ug_dsf_v2",
    "e6_resnet18_noise10",
    "e6_ug_dsf_noise10",
    "e6_resnet18_noise20",
    "e6_ug_dsf_noise20",
    "e6_ug_dsf_v2_noise20",
]

LABELS = {
    "e1_resnet18_rgb": "E1: ResNet-18 (RGB)",
    "e1_resnet18_darkaug": "E1-darkaug: ResNet-18 (+15% dark/blur)",
    "e1_mobilenetv3_rgb": "E1b: MobileNetV3-L (RGB)",
    "e2_mp_mlp": "E2: MediaPipe GeoMLP",
    "e3_mod_resnet18_rgb": "E3: ModResNet-18 (RGB)",
    "e4_concat_fusion": "E4: Concat (naive, collapsed)",
    "e4_concat_balanced": "E4-bal: Concat (aux-supervised)",
    "e5_ug_dsf": "E5: UG-DSF v1",
    "e5_ug_dsf_v2": "E5-v2: UG-DSF v2",
    "e6_resnet18_noise10": "E6: ResNet-18 (10% noise)",
    "e6_ug_dsf_noise10": "E6: UG-DSF v1 (10% noise)",
    "e6_resnet18_noise20": "E6: ResNet-18 (20% noise)",
    "e6_ug_dsf_noise20": "E6: UG-DSF v1 (20% noise)",
    "e6_ug_dsf_v2_noise20": "E6: UG-DSF v2 (20% noise)",
}

COND_ORDER = ["clean", "gamma0.4", "gamma2.5", "gamma3.5", "occl_eyes", "occl_mouth"]
COND_LABELS = {
    "clean": "Clean",
    "gamma0.4": "γ=0.4",
    "gamma2.5": "γ=2.5",
    "gamma3.5": "γ=3.5",
    "occl_eyes": "Occl. Eyes",
    "occl_mouth": "Occl. Mouth",
}


def is_excluded(run_name: str, exp: str) -> bool:
    return any(run_name.startswith(p) or exp.startswith(p) for p in EXCLUDED_PREFIXES)


def ms_pct(vals: list[float]) -> str:
    if not vals:
        return "—"
    v = np.array(vals, dtype=float) * 100.0
    return f"{v.mean():.2f}" if len(v) == 1 else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def ms_raw(vals: list[float], fmt: str = "{:.2f}") -> str:
    if not vals:
        return "—"
    v = np.array(vals, dtype=float)
    if len(v) == 1:
        return fmt.format(v.mean())
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}"


def write_md_and_tex(stem: str, hdr: list[str], rows: list[list[str]], footer_md: str = "") -> str:
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join(
        "| " + " | ".join(r) + " |" for r in rows
    )
    if footer_md:
        md += "\n\n" + footer_md + "\n"
    else:
        md += "\n"
    (REPO_ROOT / "reports" / f"{stem}.md").write_text(md, encoding="utf-8")

    def _esc(s: str) -> str:
        return (s.replace("±", r"$\pm$")
                 .replace("—", "---")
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
    (REPO_ROOT / "reports" / f"{stem}.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    return md


def load_diagnostics() -> dict:
    p = REPO_ROOT / "reports" / "diagnostics.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def sort_exps(exps: list[str], order: list[str]) -> list[str]:
    rank = {e: i for i, e in enumerate(order)}
    return sorted(exps, key=lambda e: (rank.get(e, 999), e))


# ------------------------------------------------------------------ per-run figures
def reliability_run(ev, name):
    t = ev["test"]["clean"]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for ax, key, title in zip(
        axs, ("reliability_uncal", "reliability_cal"),
        (f"Before TS (ECE {t['uncal']['ece']:.3f})", f"After TS, T={ev['temperature']:.2f} (ECE {t['cal']['ece']:.3f})"),
    ):
        r = t[key]
        e = np.array(r["edges"])
        mids = (e[:-1] + e[1:]) / 2
        ax.bar(mids, r["acc"], width=e[1] - e[0], edgecolor="k", alpha=0.8, label="accuracy")
        ax.plot([0, 1], [0, 1], "r--", label="perfect")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("confidence")
    axs[0].set_ylabel("accuracy")
    axs[0].legend(fontsize=8)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(FIG / f"reliability_{name}.png", dpi=300)
    plt.close(fig)


def gate_plot_run(rd: Path, name):
    pts = []
    for p in sorted(rd.glob("preds_*.npz")):
        d = np.load(p)
        if np.isfinite(d["w_geo"]).any():
            pts.append((p.stem[6:], d["brightness"], d["w_geo"]))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for cond, b, w in pts:
        ax.scatter(b, w, s=3, alpha=0.3, label=f"{cond} (mean w_geo {np.nanmean(w):.2f})")
    allb = np.concatenate([b for _, b, _ in pts])
    allw = np.concatenate([w for _, _, w in pts])
    bins = np.linspace(allb.min(), allb.max(), 12)
    idx = np.digitize(allb, bins)
    xs = [allb[idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 10]
    ys = [np.nanmean(allw[idx == i]) for i in range(1, len(bins)) if (idx == i).sum() > 10]
    ax.plot(xs, ys, "k-o", lw=2, label="binned mean")
    ax.set_xlabel("mean image brightness")
    ax.set_ylabel("geometry gate weight w_geo")
    ax.legend(fontsize=6, markerscale=3)
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(FIG / f"gate_vs_brightness_{name}.png", dpi=300)
    plt.close(fig)


def confusion_run(ev, name):
    cm = np.array(ev["test"]["clean"]["cal"]["confusion"], dtype=float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(7), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(7), CLASSES, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im, fraction=0.046)
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(FIG / f"confusion_{name}.png", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ publication figures (300 DPI PNG + PDF)
def _save_pub(fig, stem: str):
    fig.tight_layout()
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_lowlight_curve(groups: dict):
    conds = ["clean", "gamma2.5", "gamma3.5"]
    x = np.arange(len(conds))
    candidates = [
        ("e1_resnet18_rgb", "E1", "o-"),
        ("e1_resnet18_darkaug", "E1_darkaug", "s--"),
        ("e3_mod_resnet18_rgb", "E3", "^-."),
        ("e4_concat_balanced", "E4_balanced", "d:"),
        ("e5_ug_dsf", "E5 v1", "v-"),
        ("e5_ug_dsf_v2", "E5 v2", "P-"),
    ]
    fig, ax = plt.subplots(figsize=(5.1, 3.4))
    plotted = False
    offsets = np.linspace(-0.08, 0.08, len(candidates))
    for off, (exp, lbl, style) in zip(offsets, candidates):
        if exp not in groups:
            continue
        evs = groups[exp]
        means, stds = [], []
        for c in conds:
            vals = [e["test"][c]["cal"]["macro_f1"] * 100.0 for e in evs if c in e["test"]]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        ax.errorbar(x + off, means, yerr=stds, fmt=style, capsize=2.8, lw=1.5, ms=4.8, label=lbl)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xticks(x, ["Clean\n(γ=1.0)", "Dark\n(γ=2.5)", "Very Dark\n(γ=3.5)"], fontsize=8.5)
    ax.set_ylabel("Macro-F1 (%)", fontsize=9)
    ax.set_title("Low-Light Degradation Robustness", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, frameon=True, loc="lower left")
    _save_pub(fig, "fig_lowlight_curve")


def fig_noise20_comparison(groups: dict):
    exps = [e for e in ["e6_resnet18_noise20", "e6_ug_dsf_noise20", "e6_ug_dsf_v2_noise20"] if e in groups]
    if not exps:
        return
    metrics = [
        ("Acc (%)", lambda e: e["test"]["clean"]["cal"]["acc"] * 100.0),
        ("Macro-F1 (%)", lambda e: e["test"]["clean"]["cal"]["macro_f1"] * 100.0),
        ("ECE Pre (%)", lambda e: e["test"]["clean"]["uncal"]["ece"] * 100.0),
        ("ECE Post TS (%)", lambda e: e["test"]["clean"]["cal"]["ece"] * 100.0),
    ]
    short_names = {
        "e6_resnet18_noise20": "E1 (20% noise)",
        "e6_ug_dsf_noise20": "E5 v1 (20% noise)",
        "e6_ug_dsf_v2_noise20": "E5 v2 (20% noise)",
    }
    x = np.arange(len(metrics))
    w = 0.8 / max(len(exps), 1)
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for i, exp in enumerate(exps):
        evs = groups[exp]
        means, stds = [], []
        for _, fn in metrics:
            vals = [fn(e) for e in evs]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        offset = (i - (len(exps) - 1) / 2.0) * w
        bars = ax.bar(x + offset, means, width=w * 0.92, yerr=stds, capsize=3,
                      label=f"{short_names[exp]} (n={len(evs)})")
        for b, m, sd in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + sd + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, [m[0] for m in metrics], fontsize=8.5)
    ax.set_ylabel("Percentage (%)", fontsize=9)
    ax.set_ylim(0, 94)
    ax.set_title("20% Symmetric Label Noise Comparison", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    _save_pub(fig, "fig_noise20_comparison")


def fig_gate_and_mp(groups: dict, diag: dict):
    gate_exps = [e for e in ["e5_ug_dsf", "e5_ug_dsf_v2"] if e in groups]
    mp_rows = {r["condition"]: r for r in diag.get("mediapipe_audit", [])}
    if not gate_exps:
        return
    conds = COND_ORDER
    x = np.arange(len(conds))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    for exp, lbl, style in [("e5_ug_dsf", "E5 v1", "o-"), ("e5_ug_dsf_v2", "E5 v2", "s-")]:
        if exp not in groups:
            continue
        evs = groups[exp]
        means, stds = [], []
        for c in conds:
            vals = [e["test"][c]["mean_w_geo"] for e in evs if c in e["test"] and e["test"][c].get("mean_w_geo") is not None]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        ax1.errorbar(x, means, yerr=stds, fmt=style, capsize=3, lw=1.5, ms=5, label=lbl)
    ax1.set_xticks(x, [COND_LABELS[c] for c in conds], rotation=30, ha="right", fontsize=7.5)
    ax1.set_ylabel("Mean Gate Weight $w_{\\mathrm{geo}}$", fontsize=8.5)
    ax1.set_title("(a) Geometric Gate Weight", fontsize=9.5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.5)

    det_rates, mean_c = [], []
    for c in conds:
        key = "clean (test 3,068)" if c == "clean" else f"stress:{c}"
        if key in mp_rows:
            det_rates.append(mp_rows[key]["detected_pct"])
            mean_c.append(mp_rows[key]["mean_c_all"] * 100.0)
        else:
            ref = groups[gate_exps[0]][0]["test"].get(c, {})
            det_rates.append((1.0 - ref.get("mp_fail_rate", 0.0)) * 100.0)
            mean_c.append(np.nan)
    ax2.bar(x - 0.18, det_rates, width=0.35, label="MP Detected (%)")
    if any(np.isfinite(mean_c)):
        ax2.bar(x + 0.18, mean_c, width=0.35, label="Mean $c$ (×100)")
    ax2.set_xticks(x, [COND_LABELS[c] for c in conds], rotation=30, ha="right", fontsize=7.5)
    ax2.set_ylabel("Score / Rate (%)", fontsize=8.5)
    ax2.set_ylim(0, 122)
    ax2.set_title("(b) MediaPipe Detection & Confidence", fontsize=9.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.3, loc="upper right", ncol=2)
    _save_pub(fig, "fig_gate_and_mp")


def fig_reliability_diagrams(groups: dict):
    picks = []
    if "e1_resnet18_rgb" in groups:
        picks.append(("E1", groups["e1_resnet18_rgb"][0]))
    if "e5_ug_dsf_v2" in groups:
        picks.append(("E5 v2", groups["e5_ug_dsf_v2"][0]))
    elif "e5_ug_dsf" in groups:
        picks.append(("E5 v1", groups["e5_ug_dsf"][0]))
    if "e6_ug_dsf_v2_noise20" in groups:
        picks.append(("E5 v2 (20% Noise)", groups["e6_ug_dsf_v2_noise20"][0]))
    elif "e6_ug_dsf_noise20" in groups:
        picks.append(("E5 v1 (20% Noise)", groups["e6_ug_dsf_noise20"][0]))
    if not picks:
        return

    fig, axs = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 5.0), sharex=True, sharey=True)
    if len(picks) == 1:
        axs = np.array([[axs[0]], [axs[1]]])
    for col, (title, ev) in enumerate(picks):
        t = ev["test"]["clean"]
        for row, (rkey, mkey, row_lbl) in enumerate([
            ("reliability_uncal", "uncal", "Uncalibrated"),
            ("reliability_cal", "cal", f"Post-TS (T={ev['temperature']:.2f})"),
        ]):
            ax = axs[row, col]
            r = t[rkey]
            e = np.array(r["edges"])
            mids = (e[:-1] + e[1:]) / 2
            ax.bar(mids, r["acc"], width=e[1] - e[0], edgecolor="k", alpha=0.75)
            ax.plot([0, 1], [0, 1], "r--", lw=1.2)
            ax.set_title(f"{title}\n{row_lbl} (ECE {t[mkey]['ece']*100:.2f}%)", fontsize=8)
            if row == 1:
                ax.set_xlabel("Confidence", fontsize=8)
            if col == 0:
                ax.set_ylabel("Accuracy", fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.3)
    _save_pub(fig, "fig_reliability_diagrams")


# ------------------------------------------------------------------ efficiency table helper
def collect_efficiency_for_run(rd: Path, ev: dict) -> dict:
    rs_p = rd / "run_summary.json"
    if rs_p.exists():
        rs = json.loads(rs_p.read_text(encoding="utf-8"))
        return {
            "mean_sps": float(rs["mean_sps"]),
            "train_min": float(rs["total_train_sec"]) / 60.0,
            "pct_micro": float(rs["pct_steps_microchunked"]),
        }
    # Backfill from metrics.csv for existing Phase 2 runs
    mcsv = rd / "metrics.csv"
    if not mcsv.exists():
        return {"mean_sps": np.nan, "train_min": np.nan, "pct_micro": np.nan}
    rows = list(csv.DictReader(open(mcsv, "r", encoding="utf-8", newline="")))
    if not rows:
        return {"mean_sps": np.nan, "train_min": np.nan, "pct_micro": np.nan}
    cfg_p = rd / "config.json"
    bs = 32
    if cfg_p.exists():
        bs = int(json.loads(cfg_p.read_text(encoding="utf-8")).get("data", {}).get("batch_size", 32))
    tot_sec = sum(float(r["epoch_time_s"]) for r in rows if r.get("epoch_time_s"))
    tot_samples = 11043 * len(rows)
    chunks = [int(float(r["chunk"])) for r in rows if r.get("chunk") not in (None, "")]
    pct_micro = 100.0 * sum(1 for c in chunks if c < bs) / max(len(chunks), 1)
    return {
        "mean_sps": tot_samples / max(tot_sec, 1e-6),
        "train_min": tot_sec / 60.0,
        "pct_micro": pct_micro,
    }


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    diag = load_diagnostics()
    diag_cal_by_run = {r["run"]: r for r in diag.get("calibration_by_run", [])}
    mp_cpu_ms = float(diag.get("mediapipe_cpu_benchmark", {}).get("mean_ms", 12.45))

    groups = defaultdict(list)
    run_dirs = defaultdict(list)
    for p in sorted((REPO_ROOT / "runs").glob("*/eval.json")):
        ev = json.loads(p.read_text(encoding="utf-8"))
        name = p.parent.name
        exp = ev["exp"]
        if is_excluded(name, exp):
            continue
        ev["_run_name"] = name
        groups[exp].append(ev)
        run_dirs[exp].append(p.parent)
        reliability_run(ev, name)
        confusion_run(ev, name)
        gate_plot_run(p.parent, name)
        print(f"[figures] {name}")

    if not groups:
        print("[figures] no runs/*/eval.json found; run eval.py first")
        return

    # 1. Master Results Table (results_table.md & .tex)
    hdr = ["Model", "Seeds", "Acc (%)", "Macro-F1 (%)", "ECE Pre (%)", "ECE TS (%)", "ECE T+b (%)",
           "NLL", "Brier", "Params (M)", "GPU (ms)", "MP Fail %"]
    rows = []
    for exp in sort_exps(list(groups.keys()), DISPLAY_ORDER):
        evs = groups[exp]
        c = [e["test"]["clean"] for e in evs]
        # ECE (T+b): from eval.json cal_tb if present, else fallback to read-only diagnostics.json
        ece_tb_vals = []
        for e in evs:
            ctb = e["test"]["clean"].get("cal_tb")
            if ctb is not None:
                ece_tb_vals.append(ctb["ece"])
            elif e["_run_name"] in diag_cal_by_run:
                ece_tb_vals.append(diag_cal_by_run[e["_run_name"]]["ece_tb"] / 100.0)
        mp_col = "—" if exp in RGB_ONLY_EXPS else f"{np.mean([x['mp_fail_rate'] for x in c]) * 100:.1f}"
        rows.append([
            LABELS.get(exp, exp),
            str(len(evs)),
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
    md = write_md_and_tex(
        "results_table", hdr, rows,
        footer_md="Mean ± std (ddof=1) over seeds. Acc/Macro-F1/ECE in %; NLL and Brier are post-scalar-TS means. `—` in MP Fail % indicates RGB-only models that do not use MediaPipe features.",
    )

    # 2. Stress Table (stress_table.md & .tex)
    conds = [c for c in COND_ORDER if any(c in e["test"] for evs in groups.values() for e in evs)]
    sh = ["Model", "Seeds"] + [f"{COND_LABELS.get(c, c)} F1" for c in conds]
    srows = []
    for exp in sort_exps(list(groups.keys()), STRESS_ORDER):
        evs = groups[exp]
        srows.append(
            [LABELS.get(exp, exp), str(len(evs))]
            + [
                ms_pct([e["test"][c]["cal"]["macro_f1"] for e in evs if c in e["test"]])
                if any(c in e["test"] for e in evs) else "—"
                for c in conds
            ]
        )
    write_md_and_tex(
        "stress_table", sh, srows,
        footer_md="Macro-F1 (%) mean ± std (ddof=1) across clean and 5 degraded test conditions (`e1_resnet18_darkaug` placed directly beside `e5_ug_dsf` for fair low-light control).",
    )

    # 3. Efficiency Table (efficiency_table.md & .tex)
    eh = ["Model", "Params (M)", "Train Speed (sps)", "Train Time (min)", "GPU Fwd (ms/img)",
          "MP CPU (ms/img)", "End-to-End (ms/img)", "% Micro-Chunked"]
    erows = []
    for exp in sort_exps(list(groups.keys()), DISPLAY_ORDER):
        evs = groups[exp]
        rds = run_dirs[exp]
        effs = [collect_efficiency_for_run(rd, ev) for rd, ev in zip(rds, evs)]
        sps_vals = [x["mean_sps"] for x in effs if np.isfinite(x["mean_sps"])]
        min_vals = [x["train_min"] for x in effs if np.isfinite(x["train_min"])]
        mc_vals = [x["pct_micro"] for x in effs if np.isfinite(x["pct_micro"])]
        gpu_ms = float(np.mean([e["latency_ms_per_img"] for e in evs]))
        uses_mp = exp not in RGB_ONLY_EXPS
        mp_str = f"{mp_cpu_ms:.2f}" if uses_mp else "—"
        e2e_ms = (gpu_ms + mp_cpu_ms) if uses_mp else gpu_ms
        erows.append([
            LABELS.get(exp, exp),
            f"{evs[0]['params_m']:.2f}",
            ms_raw(sps_vals, "{:.1f}"),
            ms_raw(min_vals, "{:.1f}"),
            f"{gpu_ms:.2f}",
            mp_str,
            f"{e2e_ms:.2f}",
            f"{np.mean(mc_vals):.2f}%" if mc_vals else "—",
        ])
    write_md_and_tex(
        "efficiency_table", eh, erows,
        footer_md=f"Train speed/time from `run_summary.json` (new runs) or `metrics.csv` (existing runs). MediaPipe CPU latency ({mp_cpu_ms:.2f} ms/img) measured on 200 random RAF-DB test images.",
    )

    # 4. Publication figures (300 DPI PNG + PDF)
    fig_lowlight_curve(groups)
    fig_noise20_comparison(groups)
    fig_gate_and_mp(groups, diag)
    fig_reliability_diagrams(groups)
    print("\n" + md)


if __name__ == "__main__":
    main()
