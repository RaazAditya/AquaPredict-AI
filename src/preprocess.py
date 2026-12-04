"""
Step 1 - Preprocessing & feature engineering.

Reads the untouched raw transcription  data/raw/microalgae_wastewater_raw.csv
and writes a NEW model-ready dataset   data/processed/model_dataset.csv
(the raw file is never modified).

Pipeline
--------
1. Type repair        : text-to-number conversion, Excel time-fractions in the
                        photoperiod column ("0.5902777778" = 14:10) decoded,
                        stray separators (",") removed.
2. Harmonisation      : microorganism names unified (e.g. "+ activated sludge"
                        vs "+ Activated Sludge"), reactor / wastewater categories.
3. Evidence-based     : values stated in the source notes are used instead of
   imputation           blind statistics (e.g. "Initial pH 7.0-8.0" -> 7.5,
                        "Light 3.2 klux continuous" -> 59 umol m-2 s-1).
4. Physics-informed   : BOD/COD ratio, F/M ratio, organic loading rate, daily
   feature engineering  light integral, Arrhenius temperature factor, free
                        ammonia (Anthonisen), C:N and N:P stoichiometry ...
5. Leakage guard      : only variables known BEFORE treatment are model inputs.
                        End-of-run measurements (final biomass, removal rates,
                        other removal %) are kept for EDA but never used as
                        predictors.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "microalgae_wastewater_raw.csv"
MODEL_CSV = ROOT / "data" / "processed" / "model_dataset.csv"

TARGETS = {"BOD": "rem_BOD_pct", "COD": "rem_COD_pct"}

# --------------------------------------------------------------------------
# Domain look-ups
# --------------------------------------------------------------------------
GENUS_GROUP = {  # taxonomic / functional group of the photosynthetic partner
    "Arthrospira": "Cyanobacteria", "Spirulina": "Cyanobacteria",
    "Phaeodactylum": "Diatom", "Nannochloropsis": "Eustigmatophyte",
    "Euglena": "Euglenoid", "Dunaliella": "Halophilic green alga",
}
HALOTOLERANT = {"Dunaliella", "Nannochloropsis", "Phaeodactylum"}


def microorganism_name(strain: str) -> str:
    """Harmonise strain names into one 'microorganism type' vocabulary."""
    s = re.sub(r"\s+", " ", str(strain)).strip()
    s = s.replace("FACHB-275 ", "")
    s = re.sub(r"\(ACOI 204/07\)", "", s).strip()
    s = re.sub(r"\+ activated sludge", "+ Activated Sludge", s, flags=re.I)
    s = re.sub(r"\+ nitrifying bacteria", "+ Nitrifying Bacteria", s, flags=re.I)
    s = re.sub(r"\+ bacteria", "+ Bacteria", s, flags=re.I)
    return s


def consortium_type(name: str) -> str:
    n = name.lower()
    if "activated sludge" in n:
        return "Microalgae + Activated sludge"
    if "nitrifying" in n:
        return "Microalgae + Nitrifying bacteria"
    if "bacteria" in n:
        return "Microalgae + Bacteria"
    return "Pure microalgae"


def wastewater_category(w: str) -> str:
    w = str(w).lower()
    rules = [
        ("Synthetic / defined medium", ["synthetic", "bg11", "zarrouk medium", "tap medium"]),
        ("Livestock manure / digestate", ["swine", "piggery", "pig ", "manure", "digestate", "biogas", "slurry", "dairy farm", "parlor", "parlour", "poultry manure"]),
        ("Aquaculture / marine", ["aquaculture", "shrimp", "hatchery", "fish ", "turbot", "sea bass", "flounder", "finfish", "marine"]),
        ("Food & beverage processing", ["brewery", "dairy", "whey", "cheese", "starch", "potato", "tofu", "soybean", "citrus", "fruit", "winery", "bakery", "soft drink", "olive", "poultry", "slaughter", "fish canning", "fish processing", "fishery", "cassava", "msg", "glutamate", "corn steep", "molasses", "pickle", "seafood", "malt", "trub"]),
        ("Industrial / landfill", ["landfill", "leachate", "textile", "tannery", "tanning", "rubber", "paper", "chemical", "fertilizer", "mine", "glycerol", "desalination", "salt wash"]),
        ("Agricultural / storm runoff", ["runoff", "drainage", "stormwater", "retention basin"]),
        ("Municipal wastewater", ["municipal", "sewage", "domestic", "urban", "secondary", "primary", "tertiary", "reverse-osmosis"]),
    ]
    for cat, keys in rules:
        if any(k in w for k in keys):
            return cat
    return "Other"


def reactor_type(mode: str) -> str:
    m = str(mode).lower()
    if m.startswith("sbr"):
        return "SBR"
    if m.startswith("semi-continuous"):
        return "Semi-continuous"
    if m.startswith("continuous"):
        return "Continuous"
    return "Batch"


def open_system(mode: str) -> int:
    m = str(mode).lower()
    return int(any(k in m for k in ["raceway", "hrap", "pond", "open"]))


def is_saline(w: str) -> int:
    w = str(w).lower()
    return int(any(k in w for k in ["nacl", "psu", "saline", "brine", "marine", "seawater", "salt"]))


def photoperiod_light_hours(v) -> float:
    """'16:8' -> 16 ; Excel fraction 0.5902777778 (=14:10) -> 14 ; '0:24:00' -> 0."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    if ":" in s:
        return float(s.split(":")[0])
    f = float(s)
    if f < 1:  # Excel stored "HH:MM" as a fraction of a day
        return float(int(round(f * 24 * 60)) // 60)
    return f


# --------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    # 1. type repair ----------------------------------------------------------
    df["algae_share_biomass"] = pd.to_numeric(df["algae_share_biomass"].replace(",", np.nan), errors="coerce")
    df["light_hours"] = df["photoperiod_L_D"].map(photoperiod_light_hours)
    df["trophic_mode"] = df["trophic_mode"].str.replace(r"\s*\(dark\)", "", regex=True)

    # 2. evidence-based imputation from the source notes ---------------------
    notes = df["notes"].fillna("")
    m = notes.str.contains("Initial pH 7.0-8.0", regex=False) & df["pH_initial"].isna()
    df.loc[m, "pH_initial"] = 7.5                                   # midpoint stated in notes
    # all brewery-PBR runs of strain ACOI 204/07 share one set-up; the light
    # description ("3.2 klux continuous") is given in the notes of rows 15-20
    m = df["strain"].str.contains("ACOI 204/07", regex=False)
    df.loc[m & df["light_umol_m2_s"].isna(), "light_umol_m2_s"] = round(3.2e3 * 0.0185, 1)  # lux -> PPFD (white LED)
    df.loc[m & df["light_hours"].isna(), "light_hours"] = 24.0      # "continuous"
    df.loc[m & df["trophic_mode"].isna(), "trophic_mode"] = "mixotrophic"  # light + organic brewery COD
    df["time_d"] = df["time_d"].astype(float)

    # 3. harmonised categorical descriptors ----------------------------------
    df["microorganism"] = df["strain"].map(microorganism_name)
    df["genus"] = df["microorganism"].str.split().str[0]
    df["organism_group"] = df["genus"].map(GENUS_GROUP).fillna("Green microalga (Chlorophyta)")
    df["consortium"] = df["microorganism"].map(consortium_type)
    df["halotolerant"] = df["genus"].isin(HALOTOLERANT).astype(int)
    df["wastewater_category"] = df["wastewater_type"].map(wastewater_category)
    df["reactor_type"] = df["culture_mode"].map(reactor_type)
    df["open_system"] = df["culture_mode"].map(open_system)
    df["saline"] = df["wastewater_type"].map(is_saline)
    df["immobilised"] = df["culture_mode"].str.contains("immobil", case=False).astype(int)

    # MLSS: initial mixed-liquor suspended solids (inoculum / sludge biomass) in mg/L
    df["MLSS_mgL"] = df["init_biomass_gL"] * 1000.0
    # DO is not reported in any record -> kept as an explicit all-missing field
    df["DO_mgL"] = np.nan
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Physics/biology-informed features. Pure functions of the inputs, so the
    same code runs inside the Streamlit app for a single user sample."""
    out = df.copy()
    eps = 1e-6
    cod, bod = out["init_COD_mgL"], out["init_BOD_mgL"]
    tn, tp, nh4 = out["init_TN_mgL"], out["init_TP_mgL"], out["init_NH4N_mgL"]
    T, pH, hrt = out["temp_C"], out["pH_initial"], out["time_d"]

    out["BOD_COD_ratio"] = bod / (cod + eps)                 # biodegradability index
    out["log_COD"] = np.log1p(cod)
    out["log_BOD"] = np.log1p(bod)
    out["log_TN"] = np.log1p(tn)
    out["COD_N_ratio"] = cod / (tn + eps)                    # carbon : nitrogen stoichiometry
    out["N_P_ratio"] = tn / (tp + eps)                       # Redfield ~16:1 (mass ~7:1)
    out["NH4_fraction"] = nh4 / (tn + eps)
    out["OLR_mgL_d"] = cod / (hrt + eps)                     # organic loading rate
    out["log_OLR"] = np.log1p(out["OLR_mgL_d"])
    out["F_M_ratio"] = cod / (out["MLSS_mgL"] + eps)         # food-to-microorganism ratio (per run)
    out["log_F_M"] = np.log1p(out["F_M_ratio"])
    out["DLI_mol_m2_d"] = out["light_umol_m2_s"] * out["light_hours"] * 3600 / 1e6  # daily light integral
    out["light_dose_HRT"] = out["DLI_mol_m2_d"] * hrt        # total photons delivered per run
    out["arrhenius_factor"] = 1.047 ** (T - 20)              # theta^(T-20), theta = 1.047
    out["temp_dev_opt"] = (T - 25).abs()                     # distance from mesophilic optimum
    out["pH_dev_neutral"] = (pH - 7.5).abs()
    # free ammonia (Anthonisen et al., 1976) - inhibits algal photosynthesis
    fa_frac = 10 ** pH / (np.exp(6344 / (273 + T)) + 10 ** pH)
    out["free_ammonia_mgL"] = 17 / 14 * nh4 * fa_frac
    out["log_free_ammonia"] = np.log1p(out["free_ammonia_mgL"])
    out["is_dark"] = (out["light_umol_m2_s"].fillna(1) == 0).astype(int)
    return out


# Model inputs (pre-treatment knowledge only) ------------------------------------
NUMERIC_FEATURES = [
    # user-facing core parameters
    "pH_initial", "temp_C", "time_d", "MLSS_mgL", "light_umol_m2_s",
    "init_COD_mgL", "init_BOD_mgL",
    # optional operating / influent parameters
    "light_hours", "CO2_pct", "init_TN_mgL", "init_TP_mgL", "init_NH4N_mgL",
    "dilution_raw_fraction", "open_system", "saline", "halotolerant",
    # engineered
    "BOD_COD_ratio", "log_COD", "log_BOD", "COD_N_ratio", "N_P_ratio",
    "NH4_fraction", "log_OLR", "log_F_M", "DLI_mol_m2_d", "light_dose_HRT",
    "arrhenius_factor", "temp_dev_opt", "pH_dev_neutral", "log_free_ammonia",
]
CATEGORICAL_FEATURES = ["microorganism", "organism_group", "consortium", "trophic_mode",
                        "reactor_type", "wastewater_category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# end-of-run / outcome variables - NEVER model inputs (target leakage)
LEAKAGE_COLUMNS = [
    "final_biomass_gL", "final_OD680", "biomass_prod_mgL_d", "mu_per_d", "final_pH",
    "TN_rate_mgL_d", "NH3N_rate_mgL_d", "NO2N_rate_mgL_d", "NO3N_rate_mgL_d",
    "TP_rate_mgL_d", "DOC_rate_mgL_d", "rem_NH4N_pct", "rem_NO2N_pct", "rem_NO3N_pct",
    "rem_PO4P_pct", "rem_TN_pct", "rem_TP_pct", "rem_TOC_pct",
]

QUALITY_WEIGHT = {"A": 1.0, "B": 0.8, "C": 0.5}  # trust in the literature record


def build_model_dataset() -> pd.DataFrame:
    df = engineer(clean(load_raw()))
    # keep records that report at least one of the two targets
    df = df[df["rem_BOD_pct"].notna() | df["rem_COD_pct"].notna()].copy()
    df["sample_weight"] = df["data_quality"].map(QUALITY_WEIGHT).fillna(0.5)
    keep = (["row_id", "strain", "wastewater_type", "culture_mode", "genus", "data_quality",
             "sample_weight", "DO_mgL"] + FEATURES + LEAKAGE_COLUMNS + list(TARGETS.values()))
    return df[list(dict.fromkeys(keep))].reset_index(drop=True)


if __name__ == "__main__":
    data = build_model_dataset()
    MODEL_CSV.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(MODEL_CSV, index=False)
    print(f"Model dataset: {data.shape[0]} rows x {data.shape[1]} columns -> {MODEL_CSV}")
    print("BOD-labelled rows:", data["rem_BOD_pct"].notna().sum(),
          "| COD-labelled rows:", data["rem_COD_pct"].notna().sum())
    print("Wastewater categories:\n", data["wastewater_category"].value_counts().to_string())
