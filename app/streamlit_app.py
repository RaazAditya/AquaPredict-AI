"""
AquaPredict AI - Microalgae-based wastewater treatment performance predictor.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import (CATEGORICAL_FEATURES, GENUS_GROUP, HALOTOLERANT,  # noqa: E402
                        NUMERIC_FEATURES, consortium_type, engineer)

BLUE, ORANGE, AQUA, YELLOW, GREEN, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#ec4647"
TCOL = {"BOD": BLUE, "COD": ORANGE}
FIG = ROOT / "reports" / "figures"
# Discharge limits for treated effluent into inland surface water (CPCB, India - general standards)
LIMITS = {"BOD": 30.0, "COD": 250.0}

st.set_page_config(page_title="AquaPredict AI | Wastewater Treatment Predictor", page_icon="💧",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(120deg,#0f3f7a 0%,#257de0 60%,#00b894 100%); color:white;
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0; font-size: 2.1rem;}
.hero p {color:#eaf2fc; margin:.35rem 0 0 0; font-size:1.05rem;}
.kpi {background:#f6f9fd; border:1px solid #dbe7f6; border-radius:14px; padding:1rem 1.1rem;}
.kpi .v {font-size:1.45rem; white-space:nowrap; font-weight:700; color:#0f3f7a;}
.kpi .l {font-size:.85rem; color:#555;}
.result {border-radius:16px; padding:1.1rem 1.3rem; border:1px solid #e2e8f0; background:#fff;}
.badge {display:inline-block; padding:.2rem .6rem; border-radius:999px; font-size:.8rem; font-weight:600;}
.ok {background:#e3f6ea; color:#006b12;} .bad {background:#fdeaea; color:#b42324;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
@st.cache_resource
def load_assets():
    bundles = {lab: joblib.load(ROOT / "models" / f"{lab}_model.joblib") for lab in ("BOD", "COD")}
    defaults = json.loads((ROOT / "models" / "app_defaults.json").read_text())
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    results = pd.read_csv(ROOT / "reports" / "model_results.csv")
    raw = pd.read_csv(ROOT / "data" / "raw" / "microalgae_wastewater_raw.csv")
    model_df = pd.read_csv(ROOT / "data" / "processed" / "model_dataset.csv")
    return bundles, defaults, metrics, results, raw, model_df


BUNDLES, DEFAULTS, METRICS, RESULTS, RAW, DATA = load_assets()
ORGS = DEFAULTS["categories"]["microorganism"]


def org_default(org: str, key: str, fallback=None):
    v = DEFAULTS["by_microorganism"].get(org, {}).get(key)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        v = DEFAULTS["global"].get(key, fallback)
    return v


def org_mode(org: str, key: str, fallback: str) -> str:
    return DEFAULTS["mode_by_microorganism"][key].get(org) or fallback


def build_row(inp: dict) -> dict:
    org = inp["microorganism"]
    genus = org.split()[0]
    row = {k: inp.get(k, org_default(org, k)) for k in NUMERIC_FEATURES}
    row.update({
        "microorganism": org,
        "organism_group": GENUS_GROUP.get(genus, "Green microalga (Chlorophyta)"),
        "consortium": consortium_type(org),
        "halotolerant": int(genus in HALOTOLERANT),
        "trophic_mode": inp.get("trophic_mode", org_mode(org, "trophic_mode", "mixotrophic")),
        "reactor_type": inp.get("reactor_type", org_mode(org, "reactor_type", "Batch")),
        "wastewater_category": inp.get("wastewater_category", org_mode(org, "wastewater_category", "Municipal wastewater")),
    })
    return row


def predict(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    X = engineer(pd.DataFrame(rows))[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    out = pd.DataFrame(index=X.index)
    for lab, b in BUNDLES.items():
        out[lab] = np.clip(b["pipeline"].predict(X), 0, 100)
        out[f"{lab}_lo"] = np.clip(out[lab] - b["interval_q90"], 0, 100)
        out[f"{lab}_hi"] = np.clip(out[lab] + b["interval_q90"], 0, 100)
    return out


def gauge(value: float, lo: float, hi: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": " %", "font": {"size": 44}},
        title={"text": f"{label} removal efficiency", "font": {"size": 17}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.32},
               "steps": [{"range": [lo, hi], "color": "#e8eef6"}],
               "threshold": {"line": {"color": "#191919", "width": 3}, "thickness": 0.8, "value": value}}))
    fig.update_layout(height=270, margin=dict(l=25, r=25, t=60, b=10))
    return fig


def domain_warnings(inp: dict) -> list[str]:
    w = []
    rng = DEFAULTS["ranges"]
    for k, nice in [("pH_initial", "pH"), ("temp_C", "Temperature"), ("time_d", "HRT"),
                    ("light_umol_m2_s", "Light intensity"), ("init_COD_mgL", "Initial COD"),
                    ("init_BOD_mgL", "Initial BOD"), ("MLSS_mgL", "MLSS")]:
        v = inp.get(k)
        if v is not None and k in rng and not (rng[k][0] <= v <= rng[k][1]):
            w.append(f"**{nice} = {v:g}** is outside the training range "
                     f"[{rng[k][0]:g} – {rng[k][1]:g}] — the prediction is an extrapolation.")
    if inp.get("init_BOD_mgL", 0) > inp.get("init_COD_mgL", 1e9):
        w.append("Initial **BOD exceeds COD**, which is chemically inconsistent (BOD ≤ COD).")
    if inp.get("light_umol_m2_s", 1) == 0 and inp.get("trophic_mode") != "heterotrophic":
        w.append("Light is 0 but the trophic mode is not heterotrophic.")
    return w


# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💧 AquaPredict AI")
    st.caption("Predicting BOD and COD removal in microalgae-based wastewater treatment")
    page = st.radio("Navigate", ["🏠 Overview", "🔮 Predict", "🧫 Compare microorganisms",
                                 "🎯 Process optimiser", "📂 Batch prediction", "📊 Data explorer",
                                 "🧠 Model performance", "📘 Methodology"], label_visibility="collapsed")
    st.divider()
    st.markdown(f"**Models in use**  \nBOD: {BUNDLES['BOD']['model_name']}  \nCOD: {BUNDLES['COD']['model_name']}")
    st.caption(f"Trained on {len(DATA)} literature experiments · {len(ORGS)} microorganism types")


# =============================== OVERVIEW ===================================
if page == "🏠 Overview":
    st.markdown("""<div class="hero"><h1>AI-based Wastewater Treatment Performance Prediction</h1>
    <p>Machine-learning prediction of BOD and COD removal efficiency in microalgae and algal–bacterial
    treatment systems from process parameters.</p></div>""", unsafe_allow_html=True)
    c = st.columns(5)
    kpis = [(f"{len(RAW)}", "experimental records"), (f"{len(ORGS)}", "microorganism types"),
            (f"{METRICS['BOD']['test']['R2']:.3f}", "BOD model test R²"),
            (f"{METRICS['COD']['test']['R2']:.3f}", "COD model test R²"),
            (f"±{METRICS['COD']['conformal_90_halfwidth']:.1f} %", "90 % prediction interval (COD)")]
    for col, (v, l) in zip(c, kpis):
        col.markdown(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.image(str(FIG / "01_system_pipeline.png"), width="stretch")
    a, b = st.columns(2)
    with a:
        st.subheader("Why this matters")
        st.markdown("""
- Biological treatment performance depends on many **interacting** parameters — pH, temperature,
  hydraulic retention time (HRT), biomass (MLSS), light and the organism itself.
- Lab trials take **5–16 days per condition**. A data-driven model screens thousands of
  conditions in seconds and points experiments to the most promising region.
- Microalgae remove organics *and* nutrients while capturing CO₂ and producing valuable biomass,
  which makes them a sustainable alternative to energy-intensive aeration.""")
    with b:
        st.subheader("What the system does")
        st.markdown("""
- **Predicts** BOD and COD removal (%) with a 90 % prediction interval.
- **Converts** removal into effluent concentration and checks it against **CPCB discharge limits**.
- **Ranks** 46 microorganisms for your wastewater, **optimises** operating conditions and
  explains every prediction with sensitivity curves.
- **Batch mode** scores whole CSV files of planned experiments.""")


# =============================== PREDICT ====================================
elif page == "🔮 Predict":
    st.title("🔮 Predict BOD & COD removal efficiency")
    st.caption("Enter the operating conditions. Advanced parameters are pre-filled with typical values "
               "for the chosen microorganism and can be overridden.")
    with st.form("predict"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### 🧫 Biology")
            org = st.selectbox("Microorganism type", ORGS, index=ORGS.index("Chlorella vulgaris"))
            mlss = st.number_input("MLSS / initial biomass (mg/L)", 5.0, 5000.0, float(org_default("Chlorella vulgaris", "MLSS_mgL", 120)), 10.0,
                                   help="Mixed-liquor suspended solids: algal inoculum, or algae + sludge for consortia.")
            trophic = st.selectbox("Trophic mode", DEFAULTS["categories"]["trophic_mode"],
                                   index=DEFAULTS["categories"]["trophic_mode"].index("mixotrophic"))
        with c2:
            st.markdown("##### 🌡️ Operating conditions")
            ph = st.slider("Initial pH", 3.0, 11.0, 7.2, 0.1)
            temp = st.slider("Temperature (°C)", 5.0, 40.0, 25.0, 0.5)
            hrt = st.slider("HRT / retention time (days)", 0.25, 20.0, 7.0, 0.25)
            light = st.slider("Light intensity (µmol photons m⁻² s⁻¹)", 0, 400, 120, 5)
        with c3:
            st.markdown("##### 🧪 Influent quality")
            cod0 = st.number_input("Initial COD (mg/L)", 5.0, 10000.0, 400.0, 10.0)
            bod0 = st.number_input("Initial BOD (mg/L)", 1.0, 5000.0, 160.0, 5.0)
            do = st.number_input("Dissolved oxygen, DO (mg/L) — optional", 0.0, 20.0, 0.0, 0.1,
                                 help="DO is not reported in any record of the training dataset, so it is "
                                      "recorded for reference but not used by the model.")
            wwcat = st.selectbox("Wastewater category", DEFAULTS["categories"]["wastewater_category"],
                                 index=DEFAULTS["categories"]["wastewater_category"].index("Municipal wastewater"))
        with st.expander("⚙️ Advanced parameters (optional)"):
            a1, a2, a3, a4 = st.columns(4)
            light_h = a1.slider("Photoperiod (light hours/day)", 0, 24, 16)
            co2 = a2.number_input("CO₂ supply (%)", 0.0, 15.0, 1.0, 0.5)
            reactor = a3.selectbox("Reactor operation", DEFAULTS["categories"]["reactor_type"])
            open_sys = a4.selectbox("System type", ["Closed (PBR / flask)", "Open (pond / HRAP)"])
            b1, b2, b3, b4 = st.columns(4)
            tn = b1.number_input("Initial TN (mg/L)", 0.0, 500.0, 45.0)
            tp = b2.number_input("Initial TP (mg/L)", 0.0, 100.0, 7.0)
            nh4 = b3.number_input("Initial NH₄⁺-N (mg/L)", 0.0, 400.0, 35.0)
            saline = b4.selectbox("Saline wastewater?", ["No", "Yes"])
        go_btn = st.form_submit_button("🚀 Predict removal efficiency", width="stretch", type="primary")

    if go_btn:
        inp = {"microorganism": org, "MLSS_mgL": mlss, "trophic_mode": trophic, "pH_initial": ph,
               "temp_C": temp, "time_d": hrt, "light_umol_m2_s": float(light), "init_COD_mgL": cod0,
               "init_BOD_mgL": bod0, "wastewater_category": wwcat, "light_hours": float(light_h),
               "CO2_pct": co2, "reactor_type": reactor, "open_system": int(open_sys.startswith("Open")),
               "init_TN_mgL": tn, "init_TP_mgL": tp, "init_NH4N_mgL": nh4, "saline": int(saline == "Yes"),
               "dilution_raw_fraction": 1.0}
        st.session_state["last_input"] = inp
        for w in domain_warnings(inp):
            st.warning(w, icon="⚠️")
        p = predict([build_row(inp)]).iloc[0]
        g1, g2 = st.columns(2)
        for col, lab, c0 in [(g1, "BOD", bod0), (g2, "COD", cod0)]:
            with col:
                st.plotly_chart(gauge(p[lab], p[f"{lab}_lo"], p[f"{lab}_hi"], lab, TCOL[lab]), width="stretch")
                eff = c0 * (1 - p[lab] / 100)
                ok = eff <= LIMITS[lab]
                st.markdown(f"""<div class="result">90 % prediction interval: <b>{p[f'{lab}_lo']:.1f} – {p[f'{lab}_hi']:.1f} %</b><br>
                Effluent {lab}: <b>{c0:.0f} → {eff:.1f} mg/L</b>
                &nbsp;<span class="badge {'ok' if ok else 'bad'}">{'✓ meets' if ok else '✗ exceeds'} CPCB limit ({LIMITS[lab]:.0f} mg/L)</span>
                </div>""", unsafe_allow_html=True)

        st.subheader("📈 Sensitivity analysis — how would changing one parameter affect removal?")
        sweeps = {"time_d": ("HRT (days)", np.linspace(0.5, 16, 32)), "temp_C": ("Temperature (°C)", np.linspace(10, 35, 26)),
                  "pH_initial": ("Initial pH", np.linspace(4, 10, 25)), "light_umol_m2_s": ("Light (µmol m⁻² s⁻¹)", np.linspace(0, 350, 29))}
        cols = st.columns(4)
        for col, (k, (name, grid)) in zip(cols, sweeps.items()):
            rows = [build_row({**inp, k: float(v)}) for v in grid]
            pr = predict(rows)
            fig = go.Figure()
            for lab in ("BOD", "COD"):
                fig.add_trace(go.Scatter(x=grid, y=pr[lab], name=lab, line=dict(color=TCOL[lab], width=3),
                                         hovertemplate=f"{name}: %{{x:.2f}}<br>{lab}: %{{y:.1f}} %<extra></extra>"))
            fig.add_vline(x=inp[k], line_dash="dot", line_color="#666")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10), title=name, title_font_size=14,
                              yaxis_title="Removal (%)", legend=dict(orientation="h", y=-0.25), hovermode="x unified")
            col.plotly_chart(fig, width="stretch")
        st.caption("Dotted line = your current value. Curves are model predictions with every other input held fixed.")
        if do > 0:
            st.info(f"DO = {do:g} mg/L recorded. It is not used in the prediction because no training record reports DO.")


# ========================= COMPARE MICROORGANISMS ===========================
elif page == "🧫 Compare microorganisms":
    st.title("🧫 Which microorganism suits this wastewater best?")
    c = st.columns(6)
    ph = c[0].number_input("pH", 3.0, 11.0, 7.2, 0.1)
    temp = c[1].number_input("Temperature (°C)", 5.0, 40.0, 25.0, 0.5)
    hrt = c[2].number_input("HRT (d)", 0.25, 20.0, 7.0, 0.25)
    light = c[3].number_input("Light (µmol m⁻² s⁻¹)", 0.0, 400.0, 120.0, 5.0)
    cod0 = c[4].number_input("Initial COD (mg/L)", 5.0, 10000.0, 400.0, 10.0)
    bod0 = c[5].number_input("Initial BOD (mg/L)", 1.0, 5000.0, 160.0, 5.0)
    keep_mlss = st.checkbox("Use each organism's typical MLSS / inoculum (recommended)", True)
    mlss = None if keep_mlss else st.number_input("MLSS (mg/L)", 5.0, 5000.0, 120.0)
    rows = []
    for o in ORGS:
        inp = {"microorganism": o, "pH_initial": ph, "temp_C": temp, "time_d": hrt, "light_umol_m2_s": light,
               "init_COD_mgL": cod0, "init_BOD_mgL": bod0, "wastewater_category": "Municipal wastewater"}
        if mlss:
            inp["MLSS_mgL"] = mlss
        rows.append(build_row(inp))
    pr = predict(rows)
    pr["Microorganism"] = ORGS
    pr = pr.sort_values("COD", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=pr["Microorganism"], x=pr["BOD"], name="BOD removal", orientation="h", marker_color=BLUE,
                         hovertemplate="%{y}<br>BOD: %{x:.1f} %<extra></extra>"))
    fig.add_trace(go.Bar(y=pr["Microorganism"], x=pr["COD"], name="COD removal", orientation="h", marker_color=ORANGE,
                         hovertemplate="%{y}<br>COD: %{x:.1f} %<extra></extra>"))
    fig.update_layout(barmode="group", height=1250, xaxis_title="Predicted removal (%)", xaxis_range=[0, 100],
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.02))
    a, b = st.columns([2, 1])
    a.plotly_chart(fig, width="stretch")
    top = pr.sort_values("COD", ascending=False).head(5)
    b.subheader("🏆 Top 5 for COD removal")
    for i, r in enumerate(top.itertuples(), 1):
        b.markdown(f"**{i}. {r.Microorganism}** — COD {r.COD:.1f} %, BOD {r.BOD:.1f} %")
    b.download_button("⬇️ Download ranking (CSV)", pr.sort_values("COD", ascending=False)
                      [["Microorganism", "BOD", "COD", "BOD_lo", "BOD_hi", "COD_lo", "COD_hi"]].round(2).to_csv(index=False),
                      "microorganism_ranking.csv")


# ============================= OPTIMISER =====================================
elif page == "🎯 Process optimiser":
    st.title("🎯 Process optimiser")
    st.caption("Grid search over controllable parameters to find conditions that maximise predicted removal.")
    c = st.columns(4)
    org = c[0].selectbox("Microorganism", ORGS, index=ORGS.index("Chlorella vulgaris"))
    target = c[1].selectbox("Optimise for", ["COD", "BOD", "Average of both"])
    cod0 = c[2].number_input("Initial COD (mg/L)", 5.0, 10000.0, 400.0, 10.0)
    bod0 = c[3].number_input("Initial BOD (mg/L)", 1.0, 5000.0, 160.0, 5.0)
    r = st.columns(4)
    hr = r[0].slider("HRT range (d)", 0.5, 16.0, (2.0, 12.0))
    tr = r[1].slider("Temperature range (°C)", 10.0, 35.0, (18.0, 32.0))
    pr_ = r[2].slider("pH range", 4.0, 10.0, (6.5, 8.5))
    lr = r[3].slider("Light range (µmol m⁻² s⁻¹)", 0, 350, (60, 250))
    if st.button("🔍 Find optimal conditions", type="primary"):
        H, T, P, L = np.meshgrid(np.linspace(*hr, 12), np.linspace(*tr, 8), np.linspace(*pr_, 7), np.linspace(*lr, 6))
        grid = pd.DataFrame({"time_d": H.ravel(), "temp_C": T.ravel(), "pH_initial": P.ravel(), "light_umol_m2_s": L.ravel()})
        rows = [build_row({"microorganism": org, "init_COD_mgL": cod0, "init_BOD_mgL": bod0, **g}) for g in grid.to_dict("records")]
        with st.spinner(f"Evaluating {len(rows):,} operating conditions ..."):
            out = predict(rows)
        grid = pd.concat([grid, out[["BOD", "COD"]]], axis=1)
        grid["score"] = grid[["BOD", "COD"]].mean(axis=1) if target.startswith("Average") else grid[target]
        best = grid.sort_values("score", ascending=False).head(10).round(2)
        b = best.iloc[0]
        k = st.columns(6)
        for col, (l, v) in zip(k, [("HRT (d)", b.time_d), ("Temp (°C)", b.temp_C), ("pH", b.pH_initial),
                                   ("Light", b.light_umol_m2_s), ("BOD removal", f"{b.BOD:.1f} %"), ("COD removal", f"{b.COD:.1f} %")]):
            col.metric(l, v)
        st.subheader("Top 10 operating points")
        st.dataframe(best.rename(columns={"time_d": "HRT (d)", "temp_C": "Temp (°C)", "pH_initial": "pH",
                                          "light_umol_m2_s": "Light", "BOD": "BOD %", "COD": "COD %"}).drop(columns="score"),
                     width="stretch", hide_index=True)
        piv = grid.groupby(["temp_C", "time_d"])["score"].max().unstack()
        fig = px.imshow(piv.values, x=np.round(piv.columns, 1), y=np.round(piv.index, 1), origin="lower",
                        color_continuous_scale=["#eaf2fc", "#9cc3f0", BLUE, "#0f3f7a"], aspect="auto",
                        labels=dict(x="HRT (d)", y="Temperature (°C)", color="Best removal (%)"))
        fig.update_layout(title="Best achievable removal for each HRT × temperature (over pH and light)", height=430)
        st.plotly_chart(fig, width="stretch")
        st.caption("Optimisation runs on model predictions; confirm the recommended point experimentally.")


# =========================== BATCH PREDICTION =================================
elif page == "📂 Batch prediction":
    st.title("📂 Batch prediction from a CSV file")
    req = ["microorganism", "pH_initial", "temp_C", "time_d", "MLSS_mgL", "light_umol_m2_s", "init_COD_mgL", "init_BOD_mgL"]
    st.markdown("Required columns: " + ", ".join(f"`{c}`" for c in req) +
                ". Optional: any advanced parameter (e.g. `init_TN_mgL`, `CO2_pct`, `trophic_mode`, `wastewater_category`).")
    template = pd.DataFrame([{"microorganism": "Chlorella vulgaris", "pH_initial": 7.2, "temp_C": 25, "time_d": 7,
                              "MLSS_mgL": 120, "light_umol_m2_s": 120, "init_COD_mgL": 400, "init_BOD_mgL": 160},
                             {"microorganism": "Scenedesmus obliquus", "pH_initial": 7.0, "temp_C": 28, "time_d": 5,
                              "MLSS_mgL": 100, "light_umol_m2_s": 150, "init_COD_mgL": 900, "init_BOD_mgL": 380}])
    st.download_button("⬇️ Download template CSV", template.to_csv(index=False), "batch_template.csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up:
        df = pd.read_csv(up)
        miss = [c for c in req if c not in df.columns]
        if miss:
            st.error(f"Missing columns: {miss}")
        else:
            unknown = sorted(set(df["microorganism"]) - set(ORGS))
            if unknown:
                st.warning(f"Unknown microorganisms (treated as unseen category): {unknown}")
            rows = [build_row({k: v for k, v in r.items() if pd.notna(v)}) for r in df.to_dict("records")]
            out = pd.concat([df, predict(rows).round(2).add_prefix("pred_")], axis=1)
            st.success(f"Scored {len(out)} rows.")
            st.dataframe(out, width="stretch")
            st.download_button("⬇️ Download predictions", out.to_csv(index=False), "predictions.csv", type="primary")


# ============================== DATA EXPLORER =================================
elif page == "📊 Data explorer":
    st.title("📊 Data explorer")
    t1, t2, t3 = st.tabs(["Interactive charts", "Raw dataset (unchanged)", "Model-ready dataset"])
    with t1:
        num = ["time_d", "temp_C", "pH_initial", "light_umol_m2_s", "MLSS_mgL", "init_COD_mgL", "init_BOD_mgL",
               "BOD_COD_ratio", "log_OLR", "log_F_M", "DLI_mol_m2_d", "log_free_ammonia"]
        c = st.columns(3)
        x = c[0].selectbox("X axis", num, 0)
        y = c[1].selectbox("Y axis (target)", ["rem_COD_pct", "rem_BOD_pct"])
        color = c[2].selectbox("Colour by", ["wastewater_category", "trophic_mode", "consortium", "reactor_type", "organism_group"])
        fig = px.scatter(DATA, x=x, y=y, color=color, hover_data=["microorganism", "wastewater_type"],
                         log_x=x in ("MLSS_mgL", "init_COD_mgL", "init_BOD_mgL"), height=520,
                         color_discrete_sequence=[BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", GREEN, "#6a4ce2", RED])
        st.plotly_chart(fig, width="stretch")
        g = DATA.groupby("microorganism")[["rem_BOD_pct", "rem_COD_pct"]].mean().round(1).sort_values("rem_COD_pct", ascending=False)
        st.markdown("**Mean removal by microorganism**")
        st.dataframe(g, width="stretch")
    with t2:
        st.caption(f"{RAW.shape[0]} rows × {RAW.shape[1]} columns, transcribed exactly from the source PDF.")
        st.dataframe(RAW, width="stretch", height=520)
    with t3:
        st.caption(f"{DATA.shape[0]} rows × {DATA.shape[1]} columns after cleaning and feature engineering.")
        st.dataframe(DATA, width="stretch", height=520)


# ============================ MODEL PERFORMANCE ===============================
elif page == "🧠 Model performance":
    st.title("🧠 Model performance & explainability")
    for lab in ("BOD", "COD"):
        m = METRICS[lab]
        c = st.columns(5)
        c[0].metric(f"{lab} — best model", m["best_model"])
        c[1].metric("Test R²", f"{m['test']['R2']:.3f}")
        c[2].metric("Test RMSE", f"{m['test']['RMSE']:.2f} %")
        c[3].metric("Test MAE", f"{m['test']['MAE']:.2f} %")
        c[4].metric("Unseen-organism R²", f"{m['leave_microorganism_out']['R2']:.3f}")
    st.subheader("All 12 models")
    show = RESULTS.drop(columns="params").round(3)
    st.dataframe(show, width="stretch", hide_index=True)
    figs = [("13_model_comparison.png", "Model benchmark"), ("15_actual_vs_predicted.png", "Actual vs predicted"),
            ("16_residual_analysis.png", "Residual analysis"), ("17_robustness_checks.png", "Robustness checks"),
            ("18_permutation_importance.png", "Permutation feature importance"),
            ("19_shap_summary_COD.png", "SHAP explanation (COD)"), ("21_partial_dependence.png", "Partial dependence"),
            ("20_response_surface_hrt_temperature.png", "Response surface")]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, figs[i:i + 2]):
            col.image(str(FIG / f), caption=cap, width="stretch")


# ============================== METHODOLOGY ===================================
else:
    st.title("📘 Methodology")
    st.markdown(f"""
### 1. Data
* **Source:** consolidated literature dataset of microalgae wastewater-treatment experiments
  ({len(RAW)} runs, 49 variables, {RAW['strain'].nunique()} strains).
* The raw table was transcribed from the PDF using the geometry of every character, so no value shifts into a neighbouring column.
  The raw file is **never modified**; all cleaning writes a separate model-ready dataset.

### 2. Preprocessing
* Photoperiod values stored as Excel time fractions (e.g. `0.5902777778` = 14:10) were decoded into light hours.
* Values stated in the source notes are used for imputation (pH range midpoint, lux → PPFD conversion);
  the remaining gaps use median imputation with missing-value indicators, fitted on training folds only.
* Strain names harmonised into **{len(ORGS)} microorganism types**, plus taxonomic group and consortium type.
* Records are weighted by data quality (A = 1.0, B = 0.8, C = 0.5).

### 3. Feature engineering (process engineering knowledge)
| Feature | Meaning |
|---|---|
| BOD/COD ratio | biodegradability of the influent |
| F/M ratio = COD / MLSS | food-to-microorganism loading |
| OLR = COD / HRT | organic loading rate |
| DLI = I × photoperiod × 3600 / 10⁶ | daily light integral (mol m⁻² d⁻¹) |
| θ^(T−20), θ = 1.047 | Arrhenius temperature correction |
| Free NH₃ (Anthonisen) | ammonia toxicity from NH₄⁺, pH and T |
| C:N, N:P, NH₄⁺/TN | nutrient stoichiometry |

### 4. Modelling
* 11 algorithms (Linear, Ridge, Lasso, KNN, SVR, Decision Tree, Random Forest, Extra Trees, Gradient Boosting,
  XGBoost, LightGBM) plus a **voting ensemble** of the three best.
* Stratified 80/20 split, RandomizedSearchCV with 5-fold CV, **model selection on CV RMSE** (test set used once).
* Split-conformal 90 % prediction intervals from out-of-fold residuals.
* **Leakage guard:** end-of-run measurements (final biomass, nutrient removal rates, other removal %) are never inputs.

### 5. Limitations
* DO is not reported in the dataset, so it cannot be learned; it is accepted as an optional field for record keeping.
* Literature data mixes laboratory set-ups. Predictions outside the training ranges are flagged as extrapolations.
""")
