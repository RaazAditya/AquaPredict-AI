# AquaPredict AI — AI-Based Prediction of BOD & COD Removal in Microalgae Wastewater Treatment

Machine-learning system that predicts **BOD and COD removal efficiency (%)** of microalgae and
algal–bacterial wastewater-treatment systems from process parameters, deployed as a **Streamlit web app**.

**Inputs:** pH · temperature · HRT · MLSS · light intensity · initial BOD/COD · microorganism type
(+ optional: photoperiod, CO₂, TN, TP, NH₄⁺-N, reactor, wastewater category). DO is accepted as an optional field but is
not used by the model, because no record in the dataset reports it.

| Target | Best model | Test R² | Test RMSE | Unseen-organism R² | 90 % PI |
|---|---|---|---|---|---|
| BOD removal | Voting ensemble (GBM + SVR + Extra Trees) | **0.921** | 3.76 % | 0.853 | ±6.6 % |
| COD removal | Voting ensemble (LightGBM + GBM + XGBoost) | **0.825** | 5.72 % | 0.817 | ±7.6 % |

## Project structure
```
data/raw/microalgae_wastewater_raw.csv      307 x 49, exact transcription of the source PDF (never modified)
data/processed/model_dataset.csv            286 x 64, cleaned + engineered dataset used for training
src/extract_dataset.py                      PDF -> raw CSV (character-geometry table reconstruction)
src/preprocess.py                           cleaning, evidence-based imputation, feature engineering
src/train.py                                12 models, tuning, CV, robustness checks, export
src/charts.py                               22 report/PPT figures (300 dpi)  -> reports/figures/
src/make_report.py                          builds the project report (.docx)
notebooks/Wastewater_AI_Pipeline.ipynb      end-to-end walkthrough with outputs
app/streamlit_app.py                        the website
models/                                     trained pipelines + app defaults
reports/                                    metrics.json, model_results.csv, figures, report
```

## Run it
```powershell
pip install -r requirements.txt
```
```powershell
streamlit run app/streamlit_app.py
```
Rebuild everything from scratch (about 5 minutes):
```powershell
python run_pipeline.py
```

## Website pages
Overview · **Predict** (gauges, 90 % interval, effluent concentration vs CPCB limits, sensitivity curves) ·
**Compare microorganisms** (ranks all 46) · **Process optimiser** (grid search over HRT, T, pH, light) ·
**Batch prediction** (CSV upload/download) · Data explorer · Model performance · Methodology.
