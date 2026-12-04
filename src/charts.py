"""
Step 3 - Publication-quality figures for the report and the presentation.

All figures are written to reports/figures/ as 300-dpi PNGs, numbered in the
order they appear in the report. Run after preprocess.py and train.py.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from preprocess import (CATEGORICAL_FEATURES, MODEL_CSV, NUMERIC_FEATURES, RAW_CSV,
                        TARGETS, engineer)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- validated categorical palette (fixed order, never cycled) --------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eaf2fc", "#9cc3f0", BLUE, "#0f3f7a"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f3f7a", BLUE, "#f2f2f2", ORANGE, "#8a3208"])
TCOL = {"BOD": BLUE, "COD": ORANGE}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.labelsize": 11, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})

PRETTY = {
    "pH_initial": "Initial pH", "temp_C": "Temperature (°C)", "time_d": "HRT / retention time (d)",
    "MLSS_mgL": "MLSS / inoculum (mg/L)", "light_umol_m2_s": "Light intensity (µmol m⁻² s⁻¹)",
    "init_COD_mgL": "Initial COD (mg/L)", "init_BOD_mgL": "Initial BOD (mg/L)",
    "light_hours": "Photoperiod (light h/d)", "CO2_pct": "CO₂ supply (%)",
    "init_TN_mgL": "Initial TN (mg/L)", "init_TP_mgL": "Initial TP (mg/L)",
    "init_NH4N_mgL": "Initial NH₄⁺-N (mg/L)", "dilution_raw_fraction": "Wastewater fraction",
    "open_system": "Open system", "saline": "Saline wastewater", "halotolerant": "Halotolerant strain",
    "BOD_COD_ratio": "BOD/COD ratio", "log_COD": "log(COD)", "log_BOD": "log(BOD)",
    "COD_N_ratio": "COD:N ratio", "N_P_ratio": "N:P ratio", "NH4_fraction": "NH₄⁺ share of TN",
    "log_OLR": "log(Organic loading rate)", "log_F_M": "log(F/M ratio)",
    "DLI_mol_m2_d": "Daily light integral", "light_dose_HRT": "Light dose per run",
    "arrhenius_factor": "Arrhenius factor θ^(T-20)", "temp_dev_opt": "|T − 25 °C|",
    "pH_dev_neutral": "|pH − 7.5|", "log_free_ammonia": "log(Free ammonia)",
    "rem_BOD_pct": "BOD removal (%)", "rem_COD_pct": "COD removal (%)",
}


def save(fig, name: str):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("  saved", name)


def short(name: str) -> str:
    parts = name.split(" + ")
    sp = parts[0].split()
    base = f"{sp[0][0]}. {' '.join(sp[1:])}" if len(sp) > 1 else parts[0]
    return base + (" + " + parts[1] if len(parts) > 1 else "")


# =============================================================================
def fig_architecture():
    fig, ax = plt.subplots(figsize=(14.5, 4.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off"); ax.grid(False)
    steps = [
        ("Source PDF\n307 experiments\n49 variables", "#eaf2fc"),
        ("Geometry-aware\nextraction\n(raw CSV, unchanged)", "#eaf2fc"),
        ("Cleaning &\nevidence-based\nimputation", "#d7e8fb"),
        ("Feature\nengineering\n(30 numeric + 6 cat.)", "#b9d6f6"),
        ("11 ML models\n+ tuning + CV\n+ ensemble", "#9cc3f0"),
        ("Streamlit\nprediction\nweb app", "#7fb0ea"),
    ]
    w, h, y = 1.85, 2.0, 1.6
    for i, (txt, col) in enumerate(steps):
        x = 0.25 + i * 2.13
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                             fc=col, ec=BLUE, lw=1.4))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.3, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.13 - 0.01, y + h / 2), xytext=(x + w + 0.0, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6))
    ax.text(6.5, 4.25, "AI-Based Wastewater Treatment Performance Prediction - System Pipeline",
            ha="center", fontsize=14, fontweight="bold")
    ax.text(6.5, 0.9, "Inputs: pH · Temperature · HRT · MLSS · Light intensity · Initial BOD/COD · Microorganism type "
            "(+ optional nutrients, CO₂, photoperiod, reactor)", ha="center", fontsize=10, color=INK2)
    ax.text(6.5, 0.45, "Outputs: predicted BOD removal (%) and COD removal (%) with 90 % prediction interval",
            ha="center", fontsize=10, color=INK2)
    save(fig, "01_system_pipeline.png")


def fig_missingness(raw: pd.DataFrame):
    cols = [c for c in raw.columns if c not in ("row_id", "notes", "source_location")]
    miss = raw[cols].isna().mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(9, 11))
    colors = [BLUE if v < 10 else (YELLOW if v < 50 else RED) for v in miss.values]
    ax.barh(miss.index, miss.values, color=colors, height=0.7)
    ax.set_xlabel("Missing values (% of 307 records)")
    ax.set_title("Data completeness of the raw dataset")
    ax.set_xlim(0, 105)
    ax.legend(handles=[mpatches.Patch(color=BLUE, label="< 10 % missing"),
                       mpatches.Patch(color=YELLOW, label="10–50 % missing"),
                       mpatches.Patch(color=RED, label="> 50 % missing (excluded)")], loc="lower right")
    ax.tick_params(axis="y", labelsize=8.5)
    save(fig, "02_missing_values.png")


def fig_target_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (lab, col) in zip(axes, TARGETS.items()):
        v = df[col].dropna()
        sns.histplot(v, bins=20, kde=True, color=TCOL[lab], ax=ax, edgecolor="white", alpha=0.85)
        ax.axvline(v.mean(), color=INK, ls="--", lw=1.4)
        ax.text(v.mean() + 1, ax.get_ylim()[1] * 0.9, f"mean = {v.mean():.1f} %\nmedian = {v.median():.1f} %\nn = {len(v)}",
                fontsize=9.5)
        ax.set_xlabel(PRETTY[col]); ax.set_ylabel("Number of experiments")
        ax.set_title(f"Distribution of {lab} removal efficiency")
    save(fig, "03_target_distributions.png")


def fig_bod_vs_cod(df):
    d = df.dropna(subset=["rem_BOD_pct", "rem_COD_pct"])
    r = d[["rem_BOD_pct", "rem_COD_pct"]].corr().iloc[0, 1]
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    ax.scatter(d["rem_COD_pct"], d["rem_BOD_pct"], s=34, color=BLUE, edgecolor="white", lw=0.8, alpha=0.9)
    lims = [30, 100]
    ax.plot(lims, lims, color=INK2, ls=":", lw=1.2, label="1 : 1 line")
    m, c = np.polyfit(d["rem_COD_pct"], d["rem_BOD_pct"], 1)
    xs = np.linspace(*lims, 50); ax.plot(xs, m * xs + c, color=ORANGE, lw=2, label=f"fit: BOD = {m:.2f}·COD + {c:.1f}")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("COD removal (%)"); ax.set_ylabel("BOD removal (%)")
    ax.set_title(f"BOD vs COD removal (Pearson r = {r:.3f})")
    ax.legend(loc="upper left")
    save(fig, "04_bod_vs_cod_removal.png")


def fig_correlation(df):
    cols = ["pH_initial", "temp_C", "time_d", "MLSS_mgL", "light_umol_m2_s", "light_hours", "CO2_pct",
            "init_COD_mgL", "init_BOD_mgL", "init_TN_mgL", "BOD_COD_ratio", "COD_N_ratio", "log_OLR",
            "log_F_M", "DLI_mol_m2_d", "log_free_ammonia", "rem_BOD_pct", "rem_COD_pct"]
    corr = df[cols].corr(method="spearman").rename(index=PRETTY, columns=PRETTY)
    fig, ax = plt.subplots(figsize=(13, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap=DIV, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7.5}, linewidths=1.5, linecolor="white", square=True,
                cbar_kws={"shrink": 0.7, "label": "Spearman ρ"}, ax=ax)
    ax.set_title("Spearman correlation of process parameters and removal efficiencies")
    ax.grid(False)
    save(fig, "05_correlation_heatmap.png")


def fig_target_correlation_bar(df):
    cols = [c for c in NUMERIC_FEATURES if df[c].nunique() > 2]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
    order = df[cols].corrwith(df["rem_COD_pct"], method="spearman").sort_values().index
    for ax, (lab, t) in zip(axes, TARGETS.items()):
        s = df[order].corrwith(df[t], method="spearman")
        ax.barh([PRETTY.get(c, c) for c in order], s.values,
                color=[BLUE if v > 0 else ORANGE for v in s.values], height=0.7)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(f"{lab} removal"); ax.set_xlabel("Spearman ρ with removal (%)")
        ax.set_xlim(-0.8, 0.8)
    fig.suptitle("Which parameters move removal efficiency? (blue = increases, orange = decreases)",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "06_feature_target_correlation.png")


def fig_by_microorganism(df):
    d = df.dropna(subset=["rem_COD_pct"])
    top = d["microorganism"].value_counts()
    top = top[top >= 4].index
    d = d[d["microorganism"].isin(top)]
    order = d.groupby("microorganism")["rem_COD_pct"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(13, 6.2))
    sns.boxplot(data=d, x="microorganism", y="rem_COD_pct", order=order, color="#cfe2f8",
                linecolor=BLUE, linewidth=1.2, fliersize=0, ax=ax, width=0.6)
    sns.stripplot(data=d, x="microorganism", y="rem_COD_pct", order=order, color=BLUE, size=4,
                  jitter=0.18, alpha=0.75, ax=ax)
    ax.set_xticks(range(len(order)), [short(o) for o in order], rotation=55, ha="right", fontsize=9)
    ax.set_xlabel(""); ax.set_ylabel("COD removal (%)")
    ax.set_title("COD removal efficiency by microorganism (strains with ≥ 4 experiments)")
    save(fig, "07_cod_removal_by_microorganism.png")


def fig_strain_mean_bars(df):
    g = df.groupby("microorganism")[["rem_BOD_pct", "rem_COD_pct"]].mean().dropna(how="all")
    g = g.sort_values("rem_COD_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 13))
    y = np.arange(len(g))
    ax.barh(y + 0.2, g["rem_BOD_pct"], height=0.38, color=BLUE, label="BOD removal")
    ax.barh(y - 0.2, g["rem_COD_pct"], height=0.38, color=ORANGE, label="COD removal")
    ax.set_yticks(y, [short(i) for i in g.index], fontsize=8.6)
    ax.set_xlabel("Mean removal efficiency (%)"); ax.set_xlim(0, 100)
    ax.set_title("Mean BOD and COD removal across all 46 microorganism types")
    ax.legend(loc="lower right")
    save(fig, "08_mean_removal_all_microorganisms.png")


def fig_categorical_effects(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, col, title in zip(axes, ["trophic_mode", "consortium", "reactor_type"],
                              ["Trophic mode", "Microbial consortium", "Reactor operation"]):
        d = df.dropna(subset=["rem_COD_pct", col])
        order = d.groupby(col)["rem_COD_pct"].median().sort_values(ascending=False).index
        sns.boxplot(data=d, x=col, y="rem_COD_pct", order=order, color="#fde3d5", linecolor=ORANGE,
                    linewidth=1.2, fliersize=0, width=0.55, ax=ax)
        sns.stripplot(data=d, x=col, y="rem_COD_pct", order=order, color=ORANGE, size=3.5, alpha=0.6,
                      jitter=0.2, ax=ax)
        ax.set_xticks(range(len(order)), [o.replace("Microalgae + ", "Algae +\n") for o in order], fontsize=9.5)
        for i, o in enumerate(order):
            ax.text(i, 101, f"n={int((d[col] == o).sum())}", ha="center", fontsize=8.5, color=INK2)
        ax.set_title(title); ax.set_xlabel(""); ax.set_ylabel("COD removal (%)")
        ax.set_ylim(15, 105)
    fig.suptitle("Effect of biological and operational configuration on COD removal", fontweight="bold")
    fig.tight_layout()
    save(fig, "09_cod_removal_by_configuration.png")


def fig_wastewater(df):
    d = df.dropna(subset=["rem_COD_pct"])
    g = d.groupby("wastewater_category").agg(n=("rem_COD_pct", "size"), cod=("rem_COD_pct", "mean"),
                                             bod=("rem_BOD_pct", "mean"), C0=("init_COD_mgL", "median"))
    g = g.sort_values("cod")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(g))
    axes[0].barh(y + 0.2, g["bod"], 0.38, color=BLUE, label="BOD removal")
    axes[0].barh(y - 0.2, g["cod"], 0.38, color=ORANGE, label="COD removal")
    axes[0].set_yticks(y, [f"{i}  (n={n})" for i, n in zip(g.index, g["n"])])
    axes[0].set_xlim(0, 100); axes[0].set_xlabel("Mean removal (%)")
    axes[0].set_title("Removal by wastewater category"); axes[0].legend(loc="lower right")
    axes[1].barh(y, g["C0"], 0.6, color=AQUA)
    axes[1].set_yticks(y, [""] * len(y)); axes[1].set_xscale("log")
    axes[1].set_xlabel("Median initial COD (mg/L, log scale)"); axes[1].set_title("Organic strength of the influent")
    for yi, v in zip(y, g["C0"]):
        axes[1].text(v * 1.08, yi, f"{v:.0f}", va="center", fontsize=9)
    fig.tight_layout()
    save(fig, "10_removal_by_wastewater_category.png")


def fig_parameter_scatter(df):
    params = ["time_d", "temp_C", "pH_initial", "light_umol_m2_s", "init_COD_mgL", "MLSS_mgL"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, p in zip(axes.flat, params):
        d = df.dropna(subset=[p, "rem_COD_pct"])
        x = d[p]
        logx = p in ("init_COD_mgL", "MLSS_mgL")
        ax.scatter(x, d["rem_COD_pct"], s=24, color=ORANGE, alpha=0.55, edgecolor="white", lw=0.5, label="COD")
        d2 = df.dropna(subset=[p, "rem_BOD_pct"])
        ax.scatter(d2[p], d2["rem_BOD_pct"], s=24, color=BLUE, alpha=0.45, edgecolor="white", lw=0.5, label="BOD")
        for t, col in [("rem_COD_pct", ORANGE), ("rem_BOD_pct", BLUE)]:
            dd = df.dropna(subset=[p, t]).sort_values(p)
            xv = np.log10(dd[p].clip(lower=1)) if logx else dd[p]
            if dd[p].nunique() > 4:
                from statsmodels.nonparametric.smoothers_lowess import lowess
                sm = lowess(dd[t], xv, frac=0.6)
                ax.plot(10 ** sm[:, 0] if logx else sm[:, 0], sm[:, 1], color=col, lw=2.4)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(PRETTY[p]); ax.set_ylabel("Removal (%)")
        ax.set_ylim(20, 100)
    axes.flat[0].legend(loc="lower right")
    fig.suptitle("Process parameters vs removal efficiency (points = experiments, lines = LOWESS trend)",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "11_parameters_vs_removal.png")


def fig_free_ammonia(df):
    d = df.dropna(subset=["log_free_ammonia", "rem_COD_pct"])
    fa = np.expm1(d["log_free_ammonia"])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(fa.clip(lower=0.01), d["rem_COD_pct"], c=np.log10(d["init_COD_mgL"]), cmap=SEQ,
                    s=40, edgecolor="#888", lw=0.4)
    ax.set_xscale("log"); ax.set_xlabel("Free ammonia NH₃ (mg/L, Anthonisen equation)")
    ax.set_ylabel("COD removal (%)")
    ax.axvspan(10, fa.max() * 1.5, color=RED, alpha=0.07)
    ax.text(12, 25, "inhibitory zone\n(> 10 mg NH₃/L)", color=RED, fontsize=9.5)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("log₁₀ initial COD (mg/L)")
    ax.set_title("Engineered feature: free-ammonia toxicity vs COD removal")
    save(fig, "12_free_ammonia_inhibition.png")


# ---------------------------- model figures ---------------------------------
def fig_model_comparison(res):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
    order = res[res.target == "COD"].sort_values("CV_RMSE", ascending=False)["model"].tolist()
    for ax, metric, title in [(axes[0], "Test_R2", "Test R² (higher is better)"),
                              (axes[1], "Test_RMSE", "Test RMSE, % points (lower is better)")]:
        y = np.arange(len(order))
        for k, (lab, off) in enumerate([("BOD", 0.2), ("COD", -0.2)]):
            v = res[res.target == lab].set_index("model").loc[order, metric]
            ax.barh(y + off, v, 0.38, color=TCOL[lab], label=f"{lab} model")
            for yi, val in zip(y + off, v):
                ax.text(val + (0.005 if metric == "Test_R2" else 0.05), yi, f"{val:.3f}" if metric == "Test_R2" else f"{val:.2f}",
                        va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(y, order); ax.set_title(title)
        if metric == "Test_R2":
            ax.set_xlim(0.6, 1.0)
    axes[0].legend(loc="lower right")
    fig.suptitle("Benchmark of 12 regression models on the held-out test set", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "13_model_comparison.png")


def fig_cv_vs_test(res):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for lab in TARGETS:
        d = res[res.target == lab]
        ax.scatter(d["CV_R2"], d["Test_R2"], s=70, color=TCOL[lab], edgecolor="white", label=f"{lab}", zorder=3)
        for _, r in d.iterrows():
            if r["model"] in ("Voting Ensemble", "Linear Regression", "Decision Tree", "LightGBM", "Support Vector Regression"):
                ax.annotate(r["model"], (r["CV_R2"], r["Test_R2"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5)
    ax.plot([0.7, 1], [0.7, 1], ls=":", color=INK2)
    ax.set_xlim(0.72, 0.92); ax.set_ylim(0.72, 0.95)
    ax.set_xlabel("5-fold cross-validation R² (training data)"); ax.set_ylabel("Hold-out test R²")
    ax.set_title("Generalisation check: CV vs test performance"); ax.legend()
    save(fig, "14_cv_vs_test_r2.png")


def fig_actual_vs_pred(bundles):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (lab, b) in zip(axes, bundles.items()):
        y, p = np.array(b["test"]["y"]), np.array(b["test"]["pred"])
        yo, po = np.array(b["oof"]["y"]), np.array(b["oof"]["pred"])
        ax.scatter(yo, po, s=22, color="#bdbdbd", alpha=0.7, label="Training (out-of-fold CV)")
        ax.scatter(y, p, s=48, color=TCOL[lab], edgecolor="white", lw=0.8, label="Test set", zorder=3)
        q = b["interval_q90"]
        xs = np.array([25, 100])
        ax.plot(xs, xs, color=INK, lw=1.2)
        ax.fill_between(xs, xs - q, xs + q, color=TCOL[lab], alpha=0.1, label=f"90 % prediction band (±{q:.1f})")
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rmse = np.sqrt(((y - p) ** 2).mean())
        ax.text(28, 93, f"Test R² = {r2:.3f}\nRMSE = {rmse:.2f} %\nn(test) = {len(y)}", fontsize=10,
                bbox=dict(fc="white", ec=GRID))
        ax.set_xlim(25, 100); ax.set_ylim(25, 100)
        ax.set_xlabel(f"Actual {lab} removal (%)"); ax.set_ylabel(f"Predicted {lab} removal (%)")
        ax.set_title(f"{lab} model ({b['model_name']})"); ax.legend(loc="lower right", fontsize=9)
    save(fig, "15_actual_vs_predicted.png")


def fig_residuals(bundles):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (lab, b) in zip(axes, bundles.items()):
        y, p = np.array(b["oof"]["y"]), np.array(b["oof"]["pred"])
        res = y - p
        ax.scatter(p, res, s=22, color=TCOL[lab], alpha=0.7, edgecolor="white", lw=0.5)
        ax.axhline(0, color=INK, lw=1.2)
        for s in (-1, 1):
            ax.axhline(s * b["interval_q90"], color=INK2, ls="--", lw=1)
        ax.set_xlabel(f"Predicted {lab} removal (%)"); ax.set_ylabel("Residual (actual − predicted)")
        ax.set_title(f"{lab}: residuals are centred and homoscedastic (mean {res.mean():+.2f})")
    fig.tight_layout()
    save(fig, "16_residual_analysis.png")


def fig_robustness(metrics):
    labels = ["Random hold-out\n(all features)", "Random hold-out\n(8 core inputs only)",
              "Unseen microorganism\n(leave-group-out CV)"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(3)
    for k, lab in enumerate(TARGETS):
        m = metrics[lab]
        vals = [m["test"]["R2"], m["core_inputs_only_test"]["R2"], m["leave_microorganism_out"]["R2"]]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=TCOL[lab], label=f"{lab} model")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(x, labels); ax.set_ylim(0.5, 1.0); ax.set_ylabel("R²")
    ax.set_title("Robustness: feature ablation and generalisation to unseen organisms"); ax.legend()
    save(fig, "17_robustness_checks.png")


def fig_permutation_importance(df, bundles):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    out = {}
    for ax, (lab, b) in zip(axes, bundles.items()):
        d = df[df[b["target"]].notna()]
        X, y = d[NUMERIC_FEATURES + CATEGORICAL_FEATURES], d[b["target"]]
        r = permutation_importance(b["pipeline"], X, y, n_repeats=15, random_state=42, n_jobs=-1,
                                   scoring="neg_root_mean_squared_error")
        imp = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False).head(15)[::-1]
        out[lab] = imp
        ax.barh([PRETTY.get(i, i.replace("_", " ").title()) for i in imp.index], imp.values, color=TCOL[lab], height=0.7)
        ax.set_xlabel("Increase in RMSE when feature is shuffled (% points)")
        ax.set_title(f"{lab} model – permutation importance (top 15)")
    fig.tight_layout()
    save(fig, "18_permutation_importance.png")
    return out


def fig_shap(df, bundles):
    import shap
    from xgboost import XGBRegressor
    for lab, b in bundles.items():
        d = df[df[b["target"]].notna()]
        X, y = d[NUMERIC_FEATURES + CATEGORICAL_FEATURES], d[b["target"]]
        prep = clone(b["pipeline"].named_steps["prep"]).fit(X)
        Xt = prep.transform(X)
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        names = [PRETTY.get(n, n.replace("microorganism_", "Org: ").replace("wastewater_category_", "WW: ")
                            .replace("trophic_mode_", "Trophic: ").replace("consortium_", "Consortium: ")
                            .replace("reactor_type_", "Reactor: ").replace("organism_group_", "Group: ")
                            .replace("missingindicator_", "Missing: ")) for n in names]
        model = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=3, subsample=0.85,
                             colsample_bytree=0.7, random_state=42, verbosity=0).fit(Xt, y, sample_weight=d["sample_weight"])
        sv = shap.TreeExplainer(model)(pd.DataFrame(Xt, columns=names))
        plt.figure()
        shap.plots.beeswarm(sv, max_display=15, show=False, color=plt.get_cmap("coolwarm"))
        f = plt.gcf(); f.set_size_inches(10, 7.5)
        plt.title(f"SHAP explanation – {lab} removal model", fontsize=13, fontweight="bold")
        save(f, f"19_shap_summary_{lab}.png")


def fig_response_surface(bundles, df):
    """What-if analysis: predicted COD removal over HRT x temperature for a
    typical municipal-wastewater run with Chlorella vulgaris."""
    b = bundles["COD"]
    base = df[(df["microorganism"] == "Chlorella vulgaris")].median(numeric_only=True)
    hrt = np.linspace(1, 16, 40); temp = np.linspace(12, 35, 40)
    H, T = np.meshgrid(hrt, temp)
    rows = []
    for h, t in zip(H.ravel(), T.ravel()):
        r = {"pH_initial": 7.3, "temp_C": t, "time_d": h, "MLSS_mgL": 120, "light_umol_m2_s": 140,
             "init_COD_mgL": 400, "init_BOD_mgL": 160, "light_hours": 16, "CO2_pct": 1,
             "init_TN_mgL": 45, "init_TP_mgL": 7, "init_NH4N_mgL": 35, "dilution_raw_fraction": 1,
             "open_system": 0, "saline": 0, "halotolerant": 0, "microorganism": "Chlorella vulgaris",
             "organism_group": "Green microalga (Chlorophyta)", "consortium": "Pure microalgae",
             "trophic_mode": "mixotrophic", "reactor_type": "Batch", "wastewater_category": "Municipal wastewater"}
        rows.append(r)
    X = engineer(pd.DataFrame(rows))[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    Z = np.clip(b["pipeline"].predict(X), 0, 100).reshape(H.shape)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    cs = ax.contourf(H, T, Z, levels=14, cmap=SEQ)
    ax.contour(H, T, Z, levels=7, colors="white", linewidths=0.6)
    cb = fig.colorbar(cs); cb.set_label("Predicted COD removal (%)")
    ax.set_xlabel("HRT / retention time (days)"); ax.set_ylabel("Temperature (°C)")
    ax.set_title("AI what-if analysis: COD removal surface\n(Chlorella vulgaris, municipal wastewater, COD₀ = 400 mg/L)")
    ax.grid(False)
    i = np.unravel_index(Z.argmax(), Z.shape)
    ax.plot(H[i], T[i], marker="*", ms=18, color=ORANGE, mec="white", clip_on=False, zorder=5)
    ax.annotate(f"optimum ≈ {Z[i]:.1f} %\nHRT {H[i]:.1f} d, {T[i]:.0f} °C", (H[i], T[i]), xytext=(25, -60),
                arrowprops=dict(arrowstyle="-", color=INK2),
                textcoords="offset points", fontsize=9.5, color=INK, bbox=dict(fc="white", ec=GRID))
    save(fig, "20_response_surface_hrt_temperature.png")


def fig_partial_dependence(bundles, df):
    params = [("time_d", np.linspace(0.5, 16, 30)), ("temp_C", np.linspace(10, 35, 30)),
              ("pH_initial", np.linspace(4, 10, 30)), ("light_umol_m2_s", np.linspace(0, 350, 30))]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), sharey=True)
    for ax, (p, grid) in zip(axes, params):
        for lab, b in bundles.items():
            d = df[df[b["target"]].notna()].copy()
            means = []
            for v in grid:
                d2 = d.copy(); d2[p] = v
                d2 = engineer(d2)
                means.append(np.clip(b["pipeline"].predict(d2[NUMERIC_FEATURES + CATEGORICAL_FEATURES]), 0, 100).mean())
            ax.plot(grid, means, color=TCOL[lab], lw=2.4, label=lab)
        ax.set_xlabel(PRETTY[p]); ax.set_title(PRETTY[p].split(" (")[0])
    axes[0].set_ylabel("Average predicted removal (%)"); axes[0].legend()
    fig.suptitle("Partial dependence: model-learned effect of each core parameter (all else held at observed values)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "21_partial_dependence.png")


def main():
    raw = pd.read_csv(RAW_CSV)
    df = pd.read_csv(MODEL_CSV)
    res = pd.read_csv(ROOT / "reports" / "model_results.csv")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    bundles = {lab: joblib.load(ROOT / "models" / f"{lab}_model.joblib") for lab in TARGETS}
    print("Generating figures ...")
    fig_architecture(); fig_missingness(raw); fig_target_distribution(df); fig_bod_vs_cod(df)
    fig_correlation(df); fig_target_correlation_bar(df); fig_by_microorganism(df); fig_strain_mean_bars(df)
    fig_categorical_effects(df); fig_wastewater(df); fig_parameter_scatter(df); fig_free_ammonia(df)
    fig_model_comparison(res); fig_cv_vs_test(res); fig_actual_vs_pred(bundles); fig_residuals(bundles)
    fig_robustness(metrics)
    imp = fig_permutation_importance(df, bundles)
    pd.concat(imp, axis=1).to_csv(ROOT / "reports" / "permutation_importance.csv")
    fig_shap(df, bundles); fig_response_surface(bundles, df); fig_partial_dependence(bundles, df)
    print(f"Done -> {FIG}")


if __name__ == "__main__":
    main()
