"""Builds notebooks/Wastewater_AI_Pipeline.ipynb (run once; then execute with nbconvert)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# AI-Based Prediction of BOD & COD Removal in Microalgae Wastewater Treatment\n"
       "**End-to-end pipeline:** raw data → preprocessing → feature engineering → EDA → 12 models → "
       "evaluation → explainability → what-if analysis.\n\n"
       "The heavy lifting lives in `src/` (reusable by the Streamlit app); this notebook walks through every step "
       "and shows the results."),
    code("import sys, json, warnings\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT / 'src'))\nwarnings.filterwarnings('ignore')\n"
         "import pandas as pd, numpy as np, joblib\nfrom IPython.display import Image, display\n"
         "pd.set_option('display.max_columns', 60)\nFIG = ROOT / 'reports' / 'figures'"),
    md("## 1. Raw dataset (transcribed from the source PDF, never modified)\n"
       "`src/extract_dataset.py` rebuilds the 307 × 49 table from character coordinates, so blank cells never shift values."),
    code("raw = pd.read_csv(ROOT / 'data/raw/microalgae_wastewater_raw.csv')\nprint(raw.shape)\nraw.head()"),
    code("raw[['rem_BOD_pct','rem_COD_pct','temp_C','pH_initial','time_d','light_umol_m2_s','init_COD_mgL','init_BOD_mgL']].describe().T.round(2)"),
    code("display(Image(FIG / '02_missing_values.png', width=650))"),
    md("## 2. Preprocessing & feature engineering → new model dataset\n"
       "* decode Excel time fractions in photoperiod (`0.5902777778` → 14 h light)\n"
       "* evidence-based imputation from the source notes; remaining gaps → median + missing-indicator **inside** the CV pipeline\n"
       "* harmonise 49 strain labels → 46 microorganism types; add taxonomic group, consortium, reactor and wastewater category\n"
       "* engineered features: BOD/COD, F/M, OLR, DLI, Arrhenius factor, free ammonia (Anthonisen), C:N, N:P\n"
       "* leakage guard: end-of-run measurements are never used as inputs"),
    code("from preprocess import build_model_dataset, NUMERIC_FEATURES, CATEGORICAL_FEATURES, LEAKAGE_COLUMNS\n"
         "df = build_model_dataset()\nprint(df.shape, '| numeric features:', len(NUMERIC_FEATURES), '| categorical:', len(CATEGORICAL_FEATURES))\n"
         "df[['microorganism','consortium','wastewater_category','BOD_COD_ratio','log_F_M','DLI_mol_m2_d','log_free_ammonia','rem_BOD_pct','rem_COD_pct']].head(8)"),
    md("## 3. Exploratory data analysis"),
    code("for f in ['03_target_distributions.png','04_bod_vs_cod_removal.png','05_correlation_heatmap.png',\n"
         "          '06_feature_target_correlation.png','07_cod_removal_by_microorganism.png','09_cod_removal_by_configuration.png',\n"
         "          '10_removal_by_wastewater_category.png','11_parameters_vs_removal.png','12_free_ammonia_inhibition.png']:\n"
         "    display(Image(FIG / f, width=900))"),
    md("## 4. Model training & selection\n"
       "Run `python src/train.py` to retrain (≈ 3–4 min). Below we load the stored results."),
    code("res = pd.read_csv(ROOT / 'reports/model_results.csv')\nres.drop(columns='params').round(3).sort_values(['target','CV_RMSE'])"),
    code("metrics = json.loads((ROOT / 'reports/metrics.json').read_text())\n"
         "pd.DataFrame({k: {'best model': v['best_model'], 'test R2': v['test']['R2'], 'test RMSE': v['test']['RMSE'],\n"
         "  'test MAE': v['test']['MAE'], 'CV R2': v['cv']['R2'], 'core-8-inputs R2': v['core_inputs_only_test']['R2'],\n"
         "  'unseen organism R2': v['leave_microorganism_out']['R2'], '90% PI ±': v['conformal_90_halfwidth']} for k, v in metrics.items()}).round(3)"),
    code("for f in ['13_model_comparison.png','14_cv_vs_test_r2.png','15_actual_vs_predicted.png','16_residual_analysis.png','17_robustness_checks.png']:\n"
         "    display(Image(FIG / f, width=900))"),
    md("## 5. Explainability"),
    code("for f in ['18_permutation_importance.png','19_shap_summary_BOD.png','19_shap_summary_COD.png','21_partial_dependence.png']:\n"
         "    display(Image(FIG / f, width=900))"),
    md("## 6. Using the trained model — single prediction"),
    code("from preprocess import engineer\nbod, cod = (joblib.load(ROOT / f'models/{t}_model.joblib') for t in ('BOD','COD'))\n"
         "sample = {'microorganism':'Chlorella vulgaris','pH_initial':7.2,'temp_C':25,'time_d':7,'MLSS_mgL':120,\n"
         "          'light_umol_m2_s':120,'init_COD_mgL':400,'init_BOD_mgL':160,'light_hours':16,'CO2_pct':1,\n"
         "          'init_TN_mgL':45,'init_TP_mgL':7,'init_NH4N_mgL':35,'dilution_raw_fraction':1,'open_system':0,\n"
         "          'saline':0,'halotolerant':0,'organism_group':'Green microalga (Chlorophyta)','consortium':'Pure microalgae',\n"
         "          'trophic_mode':'mixotrophic','reactor_type':'Batch','wastewater_category':'Municipal wastewater'}\n"
         "X = engineer(pd.DataFrame([sample]))[NUMERIC_FEATURES + CATEGORICAL_FEATURES]\n"
         "for b in (bod, cod):\n"
         "    p = float(np.clip(b['pipeline'].predict(X)[0], 0, 100))\n"
         "    print(f\"{b['label']} removal = {p:.1f} %  (90% PI {p-b['interval_q90']:.1f} – {min(100,p+b['interval_q90']):.1f} %)\")"),
    md("## 7. What-if analysis"),
    code("display(Image(FIG / '20_response_surface_hrt_temperature.png', width=750))"),
    md("## 8. Conclusions\n"
       "* Ensemble learning predicts BOD removal with R² ≈ 0.92 and COD removal with R² ≈ 0.83 on unseen test data.\n"
       "* Performance holds for microorganisms never seen in training (leave-group-out R² > 0.8), so the model has learned process behaviour rather than memorising strains.\n"
       "* Influent organic strength, biomass (MLSS / F:M), organism type and HRT dominate; free-ammonia toxicity explains failures on concentrated digestates.\n"
       "* The deployed Streamlit app (`streamlit run app/streamlit_app.py`) turns the model into a decision-support tool."),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "Wastewater_AI_Pipeline.ipynb"
nbf.write(nb, out)
print("wrote", out)
