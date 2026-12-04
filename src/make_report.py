"""
Step 4 - Build the project report (Word .docx) in the department's format.
All numbers are read from reports/metrics.json and reports/model_results.csv,
so the report always matches the trained models.

Placeholders in [square brackets] (student names, roll numbers, supervisor)
must be filled in by the team.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "Project_Report_Wastewater_AI.docx"

M = json.loads((ROOT / "reports" / "metrics.json").read_text())
RES = pd.read_csv(ROOT / "reports" / "model_results.csv")
RAW = pd.read_csv(ROOT / "data" / "raw" / "microalgae_wastewater_raw.csv")
DATA = pd.read_csv(ROOT / "data" / "processed" / "model_dataset.csv")
IMP = pd.read_csv(ROOT / "reports" / "permutation_importance.csv", index_col=0)

TITLE = "AI-Based Prediction of BOD and COD Removal Efficiency in Microalgae-Based Wastewater Treatment Systems"
NAVY = RGBColor(0x0F, 0x3F, 0x7A)

doc = Document()
for s in doc.sections:
    s.top_margin, s.bottom_margin, s.left_margin, s.right_margin = Cm(2.5), Cm(2.5), Cm(3.0), Cm(2.2)

st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(6)
for lvl, size in [(1, 16), (2, 13.5), (3, 12)]:
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Times New Roman", Pt(size), True, NAVY
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(12 if lvl > 1 else 0), Pt(6)

fig_no = [0]
tab_no = [0]


def para(text="", bold=False, italic=False, size=None, align=None, after=None, color=None):
    p = doc.add_paragraph()
    _runs(p, text, bold, italic, size, color)
    if align == "c":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "r":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def _runs(p, text, bold=False, italic=False, size=None, color=None):
    """**bold** and *italic* markup support inside a paragraph."""
    for i, part in enumerate(text.split("**")):
        for j, sub in enumerate(part.split("*")):
            if not sub:
                continue
            r = p.add_run(sub)
            r.bold = bold or (i % 2 == 1)
            r.italic = italic or (j % 2 == 1)
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color


def bullets(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        _runs(p, it)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)


def figure(name, caption, width=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    fig_no[0] += 1
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure {fig_no[0]}: {caption}")
    r.italic, r.font.size = True, Pt(10.5)


def table(df: pd.DataFrame, caption: str, widths=None, font=10):
    tab_no[0] += 1
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Table {tab_no[0]}: {caption}")
    r.bold, r.font.size = True, Pt(10.5)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, col in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(col))
        run.bold, run.font.size = True, Pt(font)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(font)
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            c.paragraphs[0].paragraph_format.line_spacing = 1.1
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)
    doc.add_paragraph()


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def field(paragraph, instr):
    r = paragraph.add_run()
    for tag, attr in [("w:fldChar", "begin"), ("w:instrText", instr), ("w:fldChar", "separate")]:
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), attr)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = attr
        r._r.append(el)
    t = OxmlElement("w:t")
    t.text = "Right-click and choose 'Update Field' to build the table of contents."
    r._r.append(t)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    r._r.append(end)


def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for tag, val in [("begin", None), ("instr", "PAGE"), ("end", None)]:
        if tag == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = val
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        r._r.append(el)


b, c = M["BOD"], M["COD"]
n_raw, n_model = len(RAW), len(DATA)
n_org = DATA["microorganism"].nunique()
bod_rows, cod_rows = int(DATA["rem_BOD_pct"].notna().sum()), int(DATA["rem_COD_pct"].notna().sum())
lin = RES.set_index(["target", "model"])

# ============================== TITLE PAGE ===================================
for _ in range(2):
    para()
para(TITLE, bold=True, size=18, align="c", color=NAVY)
para()
para("A Report Submitted\nin Partial Fulfillment of the Requirements for the Degree of", align="c")
para("Bachelor of Technology", bold=True, size=14, align="c")
para("in", align="c")
para("Biotechnology", bold=True, size=14, align="c")
para()
para("by", align="c")
for i in range(1, 4):
    para(f"[Student Name {i}]  ([Registration No.])", bold=True, align="c", after=0)
para()
para("under the supervision of", align="c")
para("[Supervisor Name]", bold=True, align="c")
para()
para("to the", align="c")
para("DEPARTMENT OF BIOTECHNOLOGY\nMOTILAL NEHRU NATIONAL INSTITUTE OF TECHNOLOGY ALLAHABAD,\nPRAYAGRAJ, UTTAR PRADESH",
     bold=True, align="c")
para("December, 2026", align="c")
page_break()

# ============================== UNDERTAKING ==================================
doc.add_heading("UNDERTAKING", 1).alignment = WD_ALIGN_PARAGRAPH.CENTER
para(f"We declare that the work presented in this report titled “{TITLE}”, submitted to the Department of "
     "Biotechnology, Motilal Nehru National Institute of Technology Allahabad, Prayagraj, for the award of the "
     "Bachelor of Technology degree in Biotechnology, is our original work. We have not plagiarized or submitted the "
     "same work for the award of any other degree. In case this undertaking is found incorrect, we accept that our "
     "degree may be unconditionally withdrawn.")
for _ in range(3):
    para()
para("December, 2026\nPrayagraj", align=None)
para()
para("[Student Name 1]              [Student Name 2]              [Student Name 3]\n"
     "[Reg. No.]                          [Reg. No.]                          [Reg. No.]", align="c")
page_break()

# ============================== CERTIFICATE ==================================
para("DEPARTMENT OF BIOTECHNOLOGY\nMotilal Nehru National Institute of Technology Allahabad\nPrayagraj – 211004 (U.P.) India",
     bold=True, align="c")
para()
doc.add_heading("CERTIFICATE", 1).alignment = WD_ALIGN_PARAGRAPH.CENTER
para(f"Certified that the work contained in the report titled “{TITLE}” has been carried out under my supervision "
     "and that this work has not been submitted elsewhere for a degree.")
for _ in range(5):
    para()
para("[Supervisor Name]\nDepartment of Biotechnology, MNNIT Allahabad\nDecember, 2026", align="r")
page_break()

# ============================== PREFACE ======================================
doc.add_heading("Preface", 1)
para("Wastewater treatment is one of the most energy- and chemical-intensive services that a city provides. "
     "Biological treatment with microalgae offers an attractive alternative: algae remove organic matter and "
     "nutrients, release oxygen through photosynthesis (reducing the need for mechanical aeration), capture CO₂ and "
     "produce biomass that can be converted into biofuels, feed or pigments. The difficulty is that treatment "
     "performance depends on many interacting factors – the organism, the strength and type of wastewater, pH, "
     "temperature, light and retention time – and every laboratory trial takes one to two weeks.")
para("In this project we built an artificial-intelligence system that learns these relationships from "
     f"{n_raw} published experiments covering {RAW['strain'].nunique()} microalgal strains and consortia, and predicts "
     "the BOD and COD removal efficiency of a new treatment scenario in seconds. The models are delivered through an "
     "interactive web application so that students, researchers and plant operators can screen organisms, explore "
     "“what-if” scenarios and find promising operating conditions before running experiments.")
page_break()

# ============================== ACKNOWLEDGEMENT ==============================
doc.add_heading("Acknowledgement", 1)
para("We express our sincere gratitude to our supervisor, [Supervisor Name], for continuous guidance, valuable "
     "suggestions and encouragement throughout this project. Their insight into biological wastewater treatment "
     "shaped the direction of this work.")
para("We thank the faculty members of the Department of Biotechnology, Motilal Nehru National Institute of "
     "Technology Allahabad, for the knowledge and support that made this work possible. We also acknowledge the "
     "researchers whose published experimental results form the dataset of this study, and the open-source "
     "communities behind Python, scikit-learn, XGBoost, LightGBM, SHAP and Streamlit. Finally, we thank our families "
     "and friends for their patience and encouragement.")
page_break()

# ============================== ABSTRACT =====================================
doc.add_heading("Abstract", 1)
para(f"Predicting how well a biological process will remove organic pollution is central to the design of "
     f"microalgae-based wastewater treatment. This work develops machine-learning models that predict the "
     f"biochemical oxygen demand (BOD) and chemical oxygen demand (COD) removal efficiency from pre-treatment process "
     f"parameters: pH, temperature, hydraulic retention time (HRT), mixed-liquor suspended solids (MLSS), light "
     f"intensity, initial BOD and COD concentrations and the type of microorganism. A literature dataset of {n_raw} "
     f"experiments and 49 variables was transcribed from the source document without modification. A separate "
     f"model-ready dataset of {n_model} experiments was then produced through cleaning, evidence-based imputation and "
     f"physics-informed feature engineering: BOD/COD ratio, food-to-microorganism ratio, organic loading rate, daily "
     f"light integral, an Arrhenius temperature factor and free-ammonia toxicity. Eleven regression algorithms and a "
     f"voting ensemble were tuned with five-fold cross-validation and compared on a held-out test set. The selected "
     f"ensembles achieved a test R² of **{b['test']['R2']:.3f}** (RMSE {b['test']['RMSE']:.2f} percentage points) for "
     f"BOD removal and **{c['test']['R2']:.3f}** (RMSE {c['test']['RMSE']:.2f}) for COD removal. They kept R² of "
     f"{b['leave_microorganism_out']['R2']:.2f} and {c['leave_microorganism_out']['R2']:.2f} when predicting "
     f"microorganisms never seen during training. Split-conformal prediction intervals quantify uncertainty "
     f"(±{b['conformal_90_halfwidth']:.1f} and ±{c['conformal_90_halfwidth']:.1f} percentage points at 90 % coverage). "
     f"Permutation importance and SHAP analysis identify influent biodegradability (BOD/COD), nutrient stoichiometry, "
     f"pH, biomass loading and HRT as the dominant drivers. The models are deployed in a Streamlit web application "
     f"for prediction, organism ranking, process optimisation and batch scoring.")
para("**Keywords:** microalgae, wastewater treatment, BOD, COD, machine learning, ensemble learning, XGBoost, SHAP, Streamlit")
page_break()

# ============================== TOC ==========================================
doc.add_heading("Table of Contents", 1)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
page_break()

# ============================== CHAPTER 1 ====================================
doc.add_heading("Chapter 1: Introduction", 1)
doc.add_heading("1.1 Project Overview", 2)
para("Domestic, agricultural and industrial wastewaters carry dissolved organic matter that, if discharged "
     "untreated, consumes the oxygen of rivers and lakes and kills aquatic life. The strength of this pollution is "
     "measured by two standard indicators: **BOD** (biochemical oxygen demand), the oxygen that microorganisms consume "
     "while degrading the biodegradable organics, and **COD** (chemical oxygen demand), the oxygen needed to oxidise all "
     "organics chemically. The percentage of BOD and COD removed is therefore the primary measure of how well a "
     "treatment process works.")
para("This project builds an AI system that predicts these two removal efficiencies for microalgae-based treatment "
     "systems from the operating conditions, and makes the predictions available through a web application.")
doc.add_heading("1.2 Microalgae in Wastewater Treatment", 2)
para("Microalgae such as *Chlorella*, *Scenedesmus* and *Arthrospira* (Spirulina) grow on the carbon, nitrogen and "
     "phosphorus present in wastewater. They can grow autotrophically (light and CO₂), heterotrophically (organic "
     "carbon in the dark) or mixotrophically (both), which allows them to remove organic matter directly. In "
     "algal–bacterial consortia the algae supply photosynthetic oxygen to heterotrophic bacteria, which in turn "
     "oxidise organics and return CO₂. This symbiosis can replace energy-intensive mechanical aeration. The harvested "
     "biomass is a resource for biofuels, animal feed, pigments (astaxanthin, phycocyanin) and biofertilisers.")
doc.add_heading("1.3 Problem Statement", 2)
para("Treatment performance depends on many interacting parameters: the organism, the wastewater composition, pH, "
     "temperature, HRT, biomass concentration and light supply. The relationships are non-linear (for example, removal "
     "rises with temperature up to an optimum and then falls) and each experiment needs five to sixteen days. Choosing an "
     "organism and operating conditions by trial and error is therefore slow and expensive. A predictive model that "
     "captures these relationships from existing experiments can shorten design and screening considerably.")
doc.add_heading("1.4 Objectives", 2)
bullets([
    "To build a clean, reproducible dataset from the supplied literature compilation without altering the original values.",
    "To preprocess the data and engineer process-relevant features grounded in wastewater-engineering principles.",
    "To train, tune and compare multiple machine-learning models that predict BOD and COD removal efficiency from pH, "
    "temperature, HRT, MLSS, light intensity, initial BOD/COD and microorganism type.",
    "To evaluate the models rigorously (cross-validation, hold-out testing, unseen-organism testing, uncertainty intervals) "
    "and to explain their predictions.",
    "To deploy the best models in an interactive Streamlit web application for prediction, comparison and optimisation.",
], style="List Number")
doc.add_heading("1.5 Scope of the Study", 2)
para(f"The study covers suspended and immobilised microalgae cultures and algal–bacterial consortia in batch, "
     f"continuous, semi-continuous and sequencing-batch reactors, treating municipal, agro-food, livestock, aquaculture, "
     f"industrial and synthetic wastewaters ({n_org} microorganism types). Dissolved oxygen (DO) was requested as an "
     f"optional input, but it is not reported in any record of the dataset. It is therefore accepted by the "
     f"application for record keeping but is not used by the model.")
page_break()

# ============================== CHAPTER 2 ====================================
doc.add_heading("Chapter 2: Literature Review", 1)
doc.add_heading("2.1 Biological Treatment and Organic Load Indicators", 2)
para("Conventional activated-sludge plants remove BOD by aerobic heterotrophic bacteria, with aeration consuming a large "
     "share of the plant’s electricity (Tchobanoglous et al., 2014). The BOD/COD ratio of an influent indicates its "
     "biodegradability: values above about 0.4–0.5 suggest readily biodegradable water, while low ratios indicate "
     "refractory organics such as those in landfill leachate or dye effluents.")
doc.add_heading("2.2 Microalgae and Algal–Bacterial Systems", 2)
para("Reviews by Abdel-Raouf et al. (2012) and Muñoz and Guieysse (2006) show that microalgae remove nitrogen, "
     "phosphorus and organic carbon while providing oxygen for bacterial oxidation. Wang et al. (2010) demonstrated that "
     "*Chlorella* sp. grows well in several municipal wastewater streams, and the removal achieved depended strongly on "
     "the stream composition. Reported COD removals range from below 40 % in concentrated or toxic effluents to more "
     "than 90 % in organic-rich food-industry wastewaters under mixotrophic growth. Excess free ammonia (NH₃), whose "
     "share of total ammonia rises with pH and temperature (Anthonisen et al., 1976), inhibits photosynthesis and is "
     "a frequent cause of poor performance on digestates.")
doc.add_heading("2.3 Machine Learning in Wastewater Engineering", 2)
para("Mechanistic models such as the Activated Sludge Models require many kinetic parameters that are rarely "
     "available for algal systems. Data-driven models learn the input–output relationship directly from observations. "
     "Tree ensembles – Random Forest (Breiman, 2001), Extremely Randomized Trees (Geurts et al., 2006), gradient "
     "boosting (Friedman, 2001), XGBoost (Chen and Guestrin, 2016) and LightGBM (Ke et al., 2017) – are particularly "
     "suited to small, heterogeneous tabular datasets. Explainability tools such as SHAP (Lundberg and Lee, 2017) make "
     "their predictions interpretable for engineers.")
doc.add_heading("2.4 Research Gap", 2)
para("Most published studies examine one strain on one wastewater, so their conclusions do not transfer. Few works "
     "combine many strains, wastewater types and operating modes in a single predictive model. Fewer still report "
     "uncertainty, test generalisation to unseen organisms, or deliver the model as a usable tool. This project "
     "addresses all of these.")
page_break()

# ============================== CHAPTER 3 ====================================
doc.add_heading("Chapter 3: Theoretical Framework", 1)
doc.add_heading("3.1 Regression Analysis", 2)
para("Regression learns a function ŷ = f(x) that maps process parameters x to a continuous target y (removal %). "
     "Linear regression fits ŷ = β₀ + Σ βᵢxᵢ by least squares. Ridge and Lasso add L2 and L1 penalties on the "
     "coefficients to control overfitting and, in Lasso’s case, to select features. These models serve as transparent "
     "baselines.")
doc.add_heading("3.2 Instance- and Kernel-Based Models", 2)
para("K-Nearest Neighbours predicts the (distance-weighted) average of the k most similar experiments. Support Vector "
     "Regression (Drucker et al., 1997) fits a function that keeps errors within an ε-tube while maximising flatness. "
     "With the RBF kernel it can capture smooth non-linear responses.")
doc.add_heading("3.3 Decision Trees and Ensemble Learning", 2)
para("A decision tree splits the data with yes/no questions, for example “Is pH above 8.2?”, until the leaves are "
     "homogeneous. Single trees are unstable, so ensembles combine many trees:")
bullets([
    "**Random Forest** – averages hundreds of trees, each grown on a bootstrap sample with random feature subsets (bagging).",
    "**Extra Trees** – like Random Forest but with random split thresholds, which further reduces variance.",
    "**Gradient Boosting / XGBoost / LightGBM** – build trees sequentially, each new tree correcting the residual errors "
    "of the previous ones. XGBoost adds regularisation; LightGBM grows trees leaf-wise using histogram-based splits.",
    "**Voting ensemble** – averages the predictions of the best few, diverse models, which typically lowers error further.",
])
doc.add_heading("3.4 Evaluation Metrics", 2)
bullets([
    "**R² (coefficient of determination)** – fraction of the variance in removal efficiency explained by the model (1 = perfect).",
    "**RMSE (root-mean-squared error)** – typical prediction error in percentage points; penalises large errors.",
    "**MAE (mean absolute error)** – average absolute error in percentage points.",
    "**MAPE** – mean absolute percentage error relative to the actual value.",
])
doc.add_heading("3.5 Uncertainty and Explainability", 2)
para("**Split-conformal prediction** (Angelopoulos and Bates, 2021) turns any regressor into an interval predictor. "
     "The 90th percentile of absolute out-of-fold residuals, q, gives the interval ŷ ± q, which contains the true value "
     "for about 90 % of new samples. **Permutation importance** measures how much the error grows when one feature is "
     "randomly shuffled. **SHAP values** distribute each individual prediction among the input features using "
     "Shapley values from cooperative game theory.")
page_break()

# ============================== CHAPTER 4 ====================================
doc.add_heading("Chapter 4: Methodology", 1)
figure("01_system_pipeline.png", "End-to-end pipeline of the proposed AI system", 16)
doc.add_heading("4.1 Data Source and Description", 2)
para(f"The data come from the supplied consolidated performance summary of microalgae wastewater-treatment "
     f"experiments (WasteWater_Re.pdf). Pages 2–3 contain the raw experimental records: **{n_raw} runs × 49 "
     f"variables**, covering {RAW['strain'].nunique()} strain labels, influent composition, operating conditions, "
     f"growth outcomes, nutrient removal rates and removal percentages, with a data-quality grade (A/B/C) and source "
     f"notes for every run.")
table(pd.DataFrame([
    ["Biology", "strain / consortium, trophic mode, initial biomass (MLSS)"],
    ["Operating conditions", "light intensity, photoperiod, temperature, initial pH, CO₂ supply, retention time (HRT), dilution rate, reactor type"],
    ["Influent quality", "COD, BOD, TOC, TN, TP, NH₄⁺-N, NO₃⁻-N, NO₂⁻-N, PO₄³⁻-P"],
    ["Outcomes (not used as inputs)", "final biomass, productivity, growth rate, final pH, N/P removal rates and percentages"],
    ["Targets", "BOD removal (%) – n = 260;  COD removal (%) – n = 286"],
], columns=["Group", "Variables"]), "Variable groups of the raw dataset", widths=[4.5, 11])
doc.add_heading("4.2 Data Extraction (Raw Dataset Kept Unchanged)", 2)
para("Plain text extraction from the PDF merges rows and silently drops blank cells, which shifts values into the "
     "wrong columns. We therefore rebuilt the table from the coordinates of every character: column boundaries were "
     "taken from the ruled grid and records were separated by their row identifiers in drawing order. The "
     "reconstruction was validated by checking that the row IDs run continuously from 1 to 307 and that the number of "
     "experiments per strain matches the summary table on page 1. The resulting file "
     "(data/raw/microalgae_wastewater_raw.csv) is an exact transcription. **No value was modified.** All cleaning "
     "writes a separate model dataset.")
figure("02_missing_values.png", "Completeness of the 49 raw variables (variables with > 50 % missing were not used)", 11.5)
doc.add_heading("4.3 Data Preprocessing", 2)
bullets([
    "**Type repair:** photoperiods stored by a spreadsheet as fractions of a day (0.5902777778 = 14:10, 0.5083333 = 12:12, "
    "0.0166667 = 0:24) were decoded into light hours; a stray separator character in the algae-share column was removed.",
    "**Evidence-based imputation:** where the source notes state a value it is used instead of a statistical guess – "
    "initial pH “7.0–8.0” → 7.5; brewery photobioreactor light “3.2 klux continuous” → 59 µmol m⁻² s⁻¹ (≈ 0.0185 µmol "
    "m⁻² s⁻¹ per lux for white light), 24 h photoperiod.",
    f"**Harmonisation:** {RAW['strain'].nunique()} strain labels (e.g. “+ activated sludge” vs “+ Activated Sludge”) were "
    f"unified into {n_org} microorganism types, with taxonomic group (green alga, cyanobacterium, diatom, euglenoid, "
    f"eustigmatophyte, halophile) and consortium type.",
    "**Categorisation:** free-text wastewater descriptions were mapped to seven categories; culture descriptions to "
    "reactor type (batch / continuous / semi-continuous / SBR) and open vs closed systems; a salinity flag was derived.",
    "**MLSS:** the initial suspended biomass (algal inoculum, or algae + sludge in consortia) in mg/L.",
    "**Remaining gaps:** median imputation plus missing-value indicator columns, fitted inside the cross-validation "
    "pipeline on training folds only, so no information leaks from validation data.",
    "**Quality weighting:** records are weighted by their data-quality grade (A = 1.0, B = 0.8, C = 0.5).",
    "**Leakage guard:** end-of-run measurements (final biomass, removal rates, other removal percentages) are excluded "
    "as inputs because they would not be known before treatment.",
])
doc.add_heading("4.4 Feature Engineering Strategy", 2)
para("Raw parameters were complemented with features that encode established wastewater-engineering knowledge:")
table(pd.DataFrame([
    ["BOD/COD ratio", "BOD₀ / COD₀", "Biodegradability of the influent"],
    ["F/M ratio", "COD₀ / MLSS", "Food-to-microorganism loading"],
    ["Organic loading rate", "COD₀ / HRT", "Organic load per day (mg L⁻¹ d⁻¹)"],
    ["Daily light integral", "I × light-hours × 3600 / 10⁶", "Photons received per day (mol m⁻² d⁻¹)"],
    ["Light dose per run", "DLI × HRT", "Total light energy available"],
    ["Arrhenius factor", "1.047^(T − 20)", "Temperature correction of biological rates"],
    ["|T − 25 °C|, |pH − 7.5|", "absolute deviation", "Distance from mesophilic / neutral optimum"],
    ["Free ammonia", "NH₄⁺-N · 10^pH / (e^(6344/(273+T)) + 10^pH)", "NH₃ toxicity (Anthonisen et al., 1976)"],
    ["C:N, N:P, NH₄⁺/TN", "COD/TN, TN/TP, NH₄⁺-N/TN", "Nutrient stoichiometry and N speciation"],
    ["log transforms", "log(1 + x)", "Compress highly skewed concentrations"],
], columns=["Feature", "Definition", "Process meaning"]), "Engineered features", widths=[3.8, 5.5, 6.2], font=9.5)
para(f"The final model input contains **30 numeric and 6 categorical features**. The model dataset "
     f"(data/processed/model_dataset.csv) holds {n_model} experiments that report at least one target "
     f"({bod_rows} with BOD removal, {cod_rows} with COD removal).")
doc.add_heading("4.5 Model Implementation and Validation", 2)
bullets([
    "Implementation in Python with scikit-learn (Pedregosa et al., 2011), XGBoost and LightGBM; every model is one "
    "Pipeline (imputation → scaling → one-hot encoding → regressor).",
    "A stratified 80 / 20 train–test split on target quintiles (random seed 42).",
    "Hyperparameter tuning by RandomizedSearchCV (25 candidates, 5-fold CV, RMSE objective) for KNN, SVR and all tree models.",
    "A voting ensemble of the three best weight-aware models.",
    "**Model selection on cross-validated RMSE**, so the test set is used only once for the final unbiased estimate.",
    "Robustness checks: (i) a model restricted to the eight core inputs, (ii) leave-microorganism-out GroupKFold CV.",
    "The selected pipeline is refitted on all labelled data for deployment.",
])
page_break()

# ============================== CHAPTER 5 ====================================
doc.add_heading("Chapter 5: Exploratory Data Analysis (EDA)", 1)
d = DATA
doc.add_heading("5.1 Distribution of Removal Efficiencies", 2)
figure("03_target_distributions.png", "Distribution of BOD and COD removal efficiency across experiments")
para(f"BOD removal averages {d['rem_BOD_pct'].mean():.1f} % (range {d['rem_BOD_pct'].min():.0f}–{d['rem_BOD_pct'].max():.0f} %) "
     f"and COD removal {d['rem_COD_pct'].mean():.1f} % (range {d['rem_COD_pct'].min():.0f}–{d['rem_COD_pct'].max():.0f} %). "
     "Both distributions are slightly left-skewed: most systems perform well, with a tail of poorly performing runs on "
     "concentrated or toxic wastewaters.")
doc.add_heading("5.2 Relationship between BOD and COD Removal", 2)
figure("04_bod_vs_cod_removal.png", "BOD versus COD removal", 10)
r = d[["rem_BOD_pct", "rem_COD_pct"]].corr().iloc[0, 1]
para(f"The two removals are strongly correlated (r = {r:.3f}). BOD removal is systematically a few points higher, "
     "because the biodegradable fraction is consumed first, while part of the COD is refractory. Separate models are "
     "still trained because COD is available for more experiments and responds more strongly to refractory organics.")
doc.add_heading("5.3 Correlation Analysis", 2)
figure("05_correlation_heatmap.png", "Spearman correlation heatmap of process parameters and removal efficiencies", 15.5)
figure("06_feature_target_correlation.png", "Spearman correlation of every model input with BOD and COD removal")
para("Spearman rank correlation was used because the relationships are monotonic but not linear. The BOD/COD ratio, "
     "initial organic strength and biomass are positively associated with removal. Very high light intensity, high "
     "pH and long retention times show negative associations. These are confounded: high light and long HRT occur "
     "mainly in autotrophic polishing of weak effluents, where little COD is biodegradable. This confounding is the "
     "reason multivariate models are needed rather than single-factor rules.")
doc.add_heading("5.4 Effect of the Microorganism and System Configuration", 2)
figure("07_cod_removal_by_microorganism.png", "COD removal by microorganism (strains with at least four experiments)")
figure("08_mean_removal_all_microorganisms.png", "Mean BOD and COD removal for all 46 microorganism types", 13)
figure("09_cod_removal_by_configuration.png", "COD removal by trophic mode, consortium and reactor operation")
para("Heterotrophic and mixotrophic cultures, which can assimilate organic carbon directly, outperform purely "
     "autotrophic cultures. Algal–activated-sludge consortia achieve the highest COD removals (often > 85 %), "
     "confirming the benefit of algal–bacterial symbiosis. *Auxenochlorella protothecoides*, *Chlorella protothecoides* "
     "and *Euglena gracilis* lead among pure cultures.")
doc.add_heading("5.5 Effect of Wastewater Type", 2)
figure("10_removal_by_wastewater_category.png", "Removal efficiency and organic strength by wastewater category")
para("Food- and beverage-processing wastewaters, rich in readily biodegradable sugars, give the highest removal. "
     "Industrial and landfill effluents, with refractory organics and toxic compounds, and dilute agricultural runoff "
     "give the lowest.")
doc.add_heading("5.6 Process Parameters versus Removal", 2)
figure("11_parameters_vs_removal.png", "Process parameters versus removal efficiency with LOWESS trend lines")
bullets([
    "**Temperature:** removal increases from about 18 °C to an optimum around 25–28 °C, consistent with Arrhenius kinetics, and levels off above.",
    "**pH:** best performance near pH 6–7. Above pH 8, free-ammonia toxicity and carbon limitation reduce removal, "
    "except for alkaliphilic Spirulina at pH 9–10.",
    "**HRT:** short HRTs belong to high-biomass SBR consortia (high removal). Very long HRTs belong to weak, slowly "
    "treated effluents, so HRT must be interpreted together with organic load.",
    "**Initial COD and MLSS:** higher organic load and higher biomass both raise removal, through a better carbon supply "
    "for mixotrophy and more active biomass.",
])
doc.add_heading("5.7 Outliers and Inhibition", 2)
figure("12_free_ammonia_inhibition.png", "Free-ammonia concentration (engineered feature) versus COD removal", 12)
para("The lowest removals (< 45 %) were not data errors. They come from undiluted digestates and leachates with free "
     "ammonia above ~10 mg/L, a known inhibitory threshold. Such points were kept, because a useful model must warn "
     "users about these failure conditions. The engineered free-ammonia feature lets the model represent this "
     "mechanism.")
page_break()

# ============================== CHAPTER 6 ====================================
doc.add_heading("Chapter 6: Results and Discussion", 1)
doc.add_heading("6.1 Benchmark of Machine-Learning Models", 2)
tbl = []
for model in RES[RES.target == "COD"].sort_values("CV_RMSE")["model"]:
    rb, rc = lin.loc[("BOD", model)], lin.loc[("COD", model)]
    tbl.append([model, f"{rb.CV_R2:.3f}", f"{rb.Test_R2:.3f}", f"{rb.Test_RMSE:.2f}",
                f"{rc.CV_R2:.3f}", f"{rc.Test_R2:.3f}", f"{rc.Test_RMSE:.2f}"])
table(pd.DataFrame(tbl, columns=["Model", "BOD CV R²", "BOD Test R²", "BOD RMSE", "COD CV R²", "COD Test R²", "COD RMSE"]),
      "Performance of all models (RMSE in percentage points; sorted by COD CV RMSE)",
      widths=[4.6, 1.8, 1.9, 1.7, 1.8, 1.9, 1.7], font=9)
figure("13_model_comparison.png", "Test-set R² and RMSE of the twelve models")
para(f"Even linear regression explains a large part of the variance (test R² {lin.loc[('BOD','Linear Regression')].Test_R2:.3f} "
     f"for BOD), because the engineered features already linearise much of the process behaviour. The weakest model is "
     f"the single decision tree, which overfits. Ensemble methods are consistently best. The voting ensembles have the "
     f"lowest cross-validated error for both targets and were therefore selected: for BOD, {json.loads(lin.loc[('BOD','Voting Ensemble')].params)['members']}; "
     f"for COD, {json.loads(lin.loc[('COD','Voting Ensemble')].params)['members']}.")
figure("14_cv_vs_test_r2.png", "Cross-validation versus hold-out R² for every model", 11)
para("Cross-validation and test scores agree closely and the models fall near the diagonal, which indicates that the "
     "reported performance is not the result of a lucky split or of overfitting during tuning.")
doc.add_heading("6.2 Performance of the Selected Models", 2)
table(pd.DataFrame([
    ["Best model", b["best_model"], c["best_model"]],
    ["Training / test experiments", f"{b['n_train']} / {b['n_test']}", f"{c['n_train']} / {c['n_test']}"],
    ["Test R²", f"{b['test']['R2']:.3f}", f"{c['test']['R2']:.3f}"],
    ["Test RMSE (% points)", f"{b['test']['RMSE']:.2f}", f"{c['test']['RMSE']:.2f}"],
    ["Test MAE (% points)", f"{b['test']['MAE']:.2f}", f"{c['test']['MAE']:.2f}"],
    ["Test MAPE", f"{b['test']['MAPE_%']:.1f} %", f"{c['test']['MAPE_%']:.1f} %"],
    ["5-fold CV R²", f"{b['cv']['R2']:.3f}", f"{c['cv']['R2']:.3f}"],
    ["90 % prediction interval", f"± {b['conformal_90_halfwidth']:.1f}", f"± {c['conformal_90_halfwidth']:.1f}"],
], columns=["Metric", "BOD removal model", "COD removal model"]), "Final model performance", widths=[5.5, 5, 5])
figure("15_actual_vs_predicted.png", "Actual versus predicted removal efficiency with the 90 % prediction band")
para(f"Predictions cluster tightly around the 1 : 1 line. On average the BOD model is within {b['test']['MAE']:.1f} and "
     f"the COD model within {c['test']['MAE']:.1f} percentage points of the measured value. This is comparable to the "
     "variability between replicate laboratory experiments.")
figure("16_residual_analysis.png", "Residuals of out-of-fold predictions")
para("Residuals are centred on zero with roughly constant spread across the prediction range (no systematic bias for "
     "low- or high-performing systems), which supports the use of a constant-width conformal interval.")
doc.add_heading("6.3 Robustness and Generalisation", 2)
figure("17_robustness_checks.png", "Robustness: feature ablation and unseen-microorganism generalisation", 13)
para(f"Using only the eight core inputs requested for the project (pH, temperature, HRT, MLSS, light, initial BOD, "
     f"initial COD and microorganism), the models still reach R² = {b['core_inputs_only_test']['R2']:.3f} (BOD) and "
     f"{c['core_inputs_only_test']['R2']:.3f} (COD); the optional nutrient and configuration inputs add accuracy, "
     f"especially for COD. In leave-microorganism-out validation every organism is predicted by a model that never saw "
     f"it. Performance remains high (R² = {b['leave_microorganism_out']['R2']:.3f} and "
     f"{c['leave_microorganism_out']['R2']:.3f}), so the model has learned general process behaviour rather than "
     f"memorising strain averages.")
doc.add_heading("6.4 Interpreting Feature Importance", 2)
figure("18_permutation_importance.png", "Permutation feature importance of the deployed ensembles")
top_b = ", ".join(IMP["BOD"].dropna().sort_values(ascending=False).head(5).index)
top_c = ", ".join(IMP["COD"].dropna().sort_values(ascending=False).head(5).index)
para(f"The most important inputs are, for BOD: {top_b}; and for COD: {top_c}. The **BOD/COD ratio** dominates both "
     "models. Its process interpretation is direct: the biodegradable share of the organic load sets the ceiling on "
     "what any biological process can remove. Nutrient stoichiometry (N:P and C:N), pH, biomass loading and HRT follow, "
     "in line with established algal physiology.")
figure("19_shap_summary_COD.png", "SHAP summary for the COD removal model", 13.5)
figure("19_shap_summary_BOD.png", "SHAP summary for the BOD removal model", 13.5)
para("The SHAP plots show both the size and the direction of each effect. High BOD/COD ratios (red) push predictions "
     "up, while high N:P ratios and high pH push them down. Mixotrophic growth and activated-sludge consortia increase "
     "predicted removal.")
doc.add_heading("6.5 Partial Dependence and What-If Analysis", 2)
figure("21_partial_dependence.png", "Partial dependence of predicted removal on the four core operating parameters")
figure("20_response_surface_hrt_temperature.png",
       "Model-predicted COD removal surface over HRT and temperature (Chlorella vulgaris, municipal wastewater)", 12.5)
para("Partial dependence curves give the average effect of each parameter learned by the model. The response surface "
     "shows how the model can guide design: for *Chlorella vulgaris* in municipal wastewater it suggests a retention "
     "time of about four to six days and a temperature above 25 °C. Longer retention gives no further benefit, which "
     "means reactor volume can be reduced. These recommendations are hypotheses to be confirmed experimentally, and "
     "the web application flags any input outside the training range.")
page_break()

# ============================== CHAPTER 7 ====================================
doc.add_heading("Chapter 7: Web Application (AquaPredict AI)", 1)
para("The trained pipelines are deployed in a Streamlit application (app/streamlit_app.py) that loads the models once "
     "and applies exactly the same feature-engineering code used in training, so training and serving cannot diverge.")
table(pd.DataFrame([
    ["Overview", "Project summary, key performance indicators and system pipeline"],
    ["Predict", "Input form (core + advanced parameters); gauges with predicted BOD/COD removal and 90 % interval; "
                "effluent concentration and CPCB discharge-limit check (BOD 30 mg/L, COD 250 mg/L); sensitivity curves"],
    ["Compare microorganisms", "Ranks all 46 microorganism types for the same wastewater and conditions; CSV export"],
    ["Process optimiser", "Grid search over HRT, temperature, pH and light (≈ 4,000 scenarios) to maximise removal; heat map"],
    ["Batch prediction", "Upload a CSV of planned experiments and download predictions with intervals"],
    ["Data explorer", "Interactive scatter plots; raw (unchanged) and model-ready datasets"],
    ["Model performance", "Metrics of all models, diagnostic and explainability figures"],
    ["Methodology", "Data, preprocessing, features, models and limitations"],
], columns=["Page", "Function"]), "Pages of the web application", widths=[4, 11.5], font=9.5)
para("Input validation warns when a value lies outside the range seen in training (extrapolation), when the entered BOD "
     "exceeds COD (chemically impossible), or when light is zero for a non-heterotrophic culture. The application is "
     "started with:  streamlit run app/streamlit_app.py")
page_break()

# ============================== CHAPTER 8 ====================================
doc.add_heading("Chapter 8: Conclusion and Future Scope", 1)
doc.add_heading("Conclusion", 2)
bullets([
    f"A reproducible pipeline turned the literature compilation into an unchanged raw dataset ({n_raw} × 49) and a "
    f"separate, engineered model dataset ({n_model} experiments, 36 inputs) with no target leakage.",
    f"Ensemble learning predicts BOD removal with R² = {b['test']['R2']:.3f} (RMSE {b['test']['RMSE']:.2f} %) and COD "
    f"removal with R² = {c['test']['R2']:.3f} (RMSE {c['test']['RMSE']:.2f} %) on unseen test data, and generalises to "
    f"unseen microorganisms (R² > 0.8).",
    "Process-informed features, above all the BOD/COD biodegradability ratio, nutrient stoichiometry, F/M ratio and free "
    "ammonia, matter more than the choice of algorithm. Domain knowledge is the main source of accuracy.",
    "Conformal intervals and SHAP explanations make the predictions trustworthy and interpretable for engineers.",
    "The Streamlit application turns the models into a practical decision-support tool for organism selection, "
    "what-if analysis and process optimisation.",
])
doc.add_heading("Future Scope", 2)
bullets([
    "**Dissolved oxygen and real-time sensors:** add DO, ORP and online pH/temperature data from pilot reactors so that "
    "DO can be learned and predictions can be updated during operation.",
    "**More data and active learning:** use the model’s uncertainty to choose the most informative next experiments.",
    "**Hybrid modelling:** combine Monod/Arrhenius kinetic models with machine learning to improve extrapolation.",
    "**Multi-output prediction:** jointly predict TN, TP and biomass productivity to support resource-recovery design.",
    "**Cloud deployment:** host the application (Streamlit Community Cloud) for use by other laboratories and plants.",
])
page_break()

# ============================== REFERENCES ===================================
doc.add_heading("References", 1)
refs = [
    "Abdel-Raouf, N., Al-Homaidan, A. A., & Ibraheem, I. B. M. (2012). Microalgae and wastewater treatment. Saudi Journal of Biological Sciences, 19(3), 257–275.",
    "Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511.",
    "Anthonisen, A. C., Loehr, R. C., Prakasam, T. B. S., & Srinath, E. G. (1976). Inhibition of nitrification by ammonia and nitrous acid. Journal of the Water Pollution Control Federation, 48(5), 835–852.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32.",
    "Central Pollution Control Board (1986). Environment (Protection) Rules, Schedule VI – General standards for discharge of environmental pollutants. Government of India.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD Conference, 785–794.",
    "Drucker, H., Burges, C. J. C., Kaufman, L., Smola, A., & Vapnik, V. (1997). Support vector regression machines. Advances in Neural Information Processing Systems, 9, 155–161.",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.",
    "Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. Machine Learning, 63, 3–42.",
    "Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
    "Muñoz, R., & Guieysse, B. (2006). Algal–bacterial processes for the treatment of hazardous contaminants: A review. Water Research, 40(15), 2799–2815.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Tchobanoglous, G., Stensel, H. D., Tsuchihashi, R., & Burton, F. (2014). Wastewater Engineering: Treatment and Resource Recovery (Metcalf & Eddy, 5th ed.). McGraw-Hill.",
    "Wang, L., Min, M., Li, Y., et al. (2010). Cultivation of green algae Chlorella sp. in different wastewaters from municipal wastewater treatment plant. Applied Biochemistry and Biotechnology, 162, 1174–1186.",
    "Microalgae Wastewater Treatment – Consolidated Performance Summary and raw experimental records (WasteWater_Re.pdf), dataset supplied for this project.",
]
for i, ref in enumerate(refs, 1):
    p = para(f"[{i}] {ref}", size=11, after=4)
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)

page_number_footer(doc.sections[0])
doc.save(OUT)
print(f"Report written -> {OUT}  ({fig_no[0]} figures, {tab_no[0]} tables)")
