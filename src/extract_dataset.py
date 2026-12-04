"""
Step 0 - Extract the raw experimental dataset from the source PDF.

The dataset supplied for this project lives as a 307-row x 49-column table on
pages 2-3 of `WasteWater_Re.pdf`. Plain text extraction merges rows and drops
blank cells, which silently shifts values into the wrong columns. This script
therefore rebuilds the table from the *geometry* of every character:

  * column x-boundaries come from the ruled table grid on each page,
  * row y-boundaries come from the position of each `row_id`,
  * each character is placed in the (row, column) cell that contains it.

The output CSV is a faithful transcription: NO value is changed, cleaned or
imputed here. All cleaning happens later in `preprocess.py`, which writes a
separate model-ready dataset.

Usage:
    python src/extract_dataset.py "C:/path/to/WasteWater_Re.pdf"
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "microalgae_wastewater_raw.csv"

COLUMNS = [
    "row_id", "strain", "wastewater_type", "culture_mode", "trophic_mode",
    "light_umol_m2_s", "photoperiod_L_D", "temp_C", "pH_initial", "CO2_pct",
    "time_d", "dilution_rate_d", "init_NH4N_mgL", "init_NO2N_mgL",
    "init_NO3N_mgL", "init_PO4P_mgL", "init_TN_mgL", "init_TP_mgL",
    "init_COD_mgL", "init_BOD_mgL", "init_TOC_mgL", "init_DOC_mgL",
    "init_biomass_gL", "dilution_raw_fraction", "algae_parts_per_sludge",
    "algae_share_biomass", "final_biomass_gL", "final_OD680",
    "biomass_prod_mgL_d", "mu_per_d", "final_pH", "TN_rate_mgL_d",
    "NH3N_rate_mgL_d", "NO2N_rate_mgL_d", "NO3N_rate_mgL_d", "TP_rate_mgL_d",
    "DOC_rate_mgL_d", "rem_NH4N_pct", "rem_NO2N_pct", "rem_NO3N_pct",
    "rem_PO4P_pct", "rem_TN_pct", "rem_TP_pct", "rem_COD_pct", "rem_BOD_pct",
    "rem_TOC_pct", "data_quality", "source_location", "notes",
]


NUMERIC_COLS = set(range(COLUMNS.index("light_umol_m2_s"), COLUMNS.index("data_quality")))


def _cell_text(chars: list[dict]) -> str:
    """Join characters of one cell into text, line by line, inserting spaces
    where the horizontal gap is larger than a fraction of the font size."""
    if not chars:
        return ""
    chars = sorted(chars, key=lambda c: (round(c["top"], 1), c["x0"]))
    lines: list[list[dict]] = []
    for c in chars:
        if lines and abs(lines[-1][0]["top"] - c["top"]) < 0.6:
            lines[-1].append(c)
        else:
            lines.append([c])
    out = []
    for line in lines:
        line.sort(key=lambda c: c["x0"])
        s, prev = "", None
        for c in line:
            if prev is not None and c["x0"] - prev["x1"] > 0.18 * c["size"] and c["text"] != " ":
                if not s.endswith(" "):
                    s += " "
            s += c["text"]
            prev = c
        out.append(" ".join(s.split()))
    return " ".join(x for x in out if x).strip()


def _runs(chars: list[dict]) -> list[list[dict]]:
    """Split the content stream into runs of horizontally adjacent characters."""
    runs, cur = [], [chars[0]]
    for a, b in zip(chars, chars[1:]):
        if abs(b["top"] - a["top"]) < 0.3 and -0.3 < b["x0"] - a["x1"] < 0.6 * b["size"] + 0.5:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    return runs


def _kind(ch: str) -> str:
    return "digit" if ch.isdigit() or ch in ".:" else ("alpha" if ch.isalpha() else "punct")


def _segments(run: list[dict], col_of) -> list[tuple[int, list[dict]]]:
    """Assign every character of a run to a grid column by its centre, then
    repair small overhangs: within one space-free word, a short non-numeric
    piece (<= 3 chars) that pokes over a column border - e.g. the 'h' and
    'rk)' of a centred 'heterotrophic (dark)' - is merged back into its word.
    Pieces containing digits, or letter-after-number joins like '70.4'|'A',
    mean two neighbouring cells genuinely touch, so they are kept apart."""
    words, cur = [], []
    for c in run:
        if c["text"] == " ":
            if cur:
                words.append(cur)
            cur = []
        else:
            cur.append(c)
    if cur:
        words.append(cur)

    out: list[tuple[int, list[dict]]] = []
    for word in words:
        segs: list[list] = []
        for c in word:
            col = col_of((c["x0"] + c["x1"]) / 2)
            if segs and segs[-1][0] == col:
                segs[-1][1].append(c)
            else:
                segs.append([col, [c]])
        while len(segs) > 1:
            small = [
                i for i, (_, ch) in enumerate(segs)
                if len(ch) <= 3 and not any(x["text"].isdigit() for x in ch)
                and (i == 0 or segs[i - 1][1][-1]["text"].isalpha())
                and (i == len(segs) - 1 or segs[i + 1][1][0]["text"].isalpha() or i > 0)
            ]
            if not small:
                break
            i = small[0]
            j = i + 1 if i == 0 else i - 1
            segs[j][1] = (segs[i][1] + segs[j][1]) if j > i else (segs[j][1] + segs[i][1])
            del segs[i]
        out.extend((col, ch) for col, ch in segs)
    return out


def extract(pdf_path: Path) -> pd.DataFrame:
    """Rows are segmented in *content-stream order* (each record is drawn
    row by row, so multi-line text that is bottom-aligned and visually rises
    into the previous row still belongs to its own record). Columns are
    assigned from the ruled grid, character by character."""
    records: list[list[str]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages[1:3]:  # pages 2-3 hold the raw records
            table = page.find_tables()[0]
            xs = sorted({round(c[0], 2) for c in table.cells} | {round(c[2], 2) for c in table.cells})
            if len(xs) != len(COLUMNS) + 1:
                raise RuntimeError(f"Expected {len(COLUMNS)} columns, found {len(xs) - 1}")

            def col_of(x: float) -> int:
                for i in range(len(xs) - 1):
                    if x < xs[i + 1]:
                        return i
                return len(xs) - 2

            rows: list[list[list[dict]]] = []
            expected = len(records) + 1
            for run in _runs(page.chars):
                prev_col = None
                for col, chars in _segments(run, col_of):
                    text = "".join(c["text"] for c in chars).strip()
                    # a purely textual word can never belong to a numeric
                    # measurement column: it is overhang from the text cell
                    # immediately to its left in the same run
                    if (prev_col is not None and col in NUMERIC_COLS
                            and not any(ch.isdigit() for ch in text)):
                        col = prev_col
                    prev_col = col
                    if col == 0 and text.isdigit() and int(text) == expected:
                        rows.append([[] for _ in COLUMNS])
                        expected += 1
                    if rows:
                        rows[-1][col].extend(chars)
            records.extend([_cell_text(cell) for cell in r] for r in rows)

    df = pd.DataFrame(records, columns=COLUMNS)
    df["row_id"] = pd.to_numeric(df["row_id"], errors="raise").astype(int)
    if df["row_id"].tolist() != list(range(1, len(df) + 1)):
        raise RuntimeError("row_id sequence is broken - extraction misaligned")
    return df


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "WasteWater_Re.pdf"
    df = extract(src)
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    print(f"Extracted {len(df)} rows x {df.shape[1]} columns -> {RAW_CSV}")
