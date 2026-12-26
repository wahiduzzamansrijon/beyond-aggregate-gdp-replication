# Beyond Aggregate GDP: Replication Package

Replication dataset and Python scripts for:

**Beyond Aggregate GDP: Exogenous Biophysical Hazards, Nonlinear Heat, Employment-Weighted Masking, Genuine Savings Blind Spots, and Dynamic Recovery Across 98 Economies (1995–2024)**

## Authors

- **Wahiduzzaman Srijon** — Department of Economics, Gopalganj Science and Technology University (GSTU), Bangladesh
- **Shuvo Chakrabarti** (Corresponding author) — Department of Economics, Gopalganj Science and Technology University (GSTU), Bangladesh (`shuvo.21eco033@gstu.edu.bd`)
- **Prattaya Chakrabarty** — Department of Environmental Science and Disaster Management (ESD), Gopalganj Science and Technology University (GSTU), Bangladesh

## Repository Contents

- `Panel_Dataset.xlsx` — Harmonized 98-economy panel (1995–2024, 2,940 country-years; sheet `Master_Panel`) and bilateral trade and inverse-distance weights linking 98 economies to 224 global partners (sheet `W_Trade_Geo_98xWorld`).
- `replicate_all_tables.py` — Replicates Tables 2–10 and Supplementary Tables B.1–B.11, saving CSV outputs to `tables/`.
- `generate_all_figures.py` — Generates Figures 1–6 and Supplementary Figs. B.1–B.2 (300 DPI PNGs) in `figures/`.
- `LICENSE` — MIT License.

## Requirements

Python 3.9 or higher with the following packages:

```bash
pip install numpy pandas scipy openpyxl matplotlib
```

## Usage

Run both scripts from the repository root:

```bash
# Replicate all main and supplementary tables (B = 999 Wild Cluster Bootstrap + 98-drop LOCO)
python replicate_all_tables.py

# Generate all main and supplementary figures (300 DPI)
python generate_all_figures.py
```

### Optional Flags

- `--fetch-wdi`: Downloads World Bank WDI sub-accounts (`ΔGNS`, `ΔCFC`, and `ΔEducation` for 1995–2021) directly from the World Bank API to include all six wealth components in Table 5, Table B.5, and Figure 3B.
- `--quick` (`replicate_all_tables.py` only): Runs a faster pass with `B = 99` bootstrap draws and skips the 98-drop leave-one-country-out loop.
- `--data` / `--out`: Override the default input workbook (`Panel_Dataset.xlsx`) or output directory (`tables/` or `figures/`).

## Underlying Data Sources

All variables in `Panel_Dataset.xlsx` are compiled from publicly available sources: SPEIbase v2.11 (CSIC), CRU CY v4.10 (University of East Anglia), IBTrACS v04r01 (NOAA NCEI), USGS ComCat, CRED EM-DAT, World Bank World Development Indicators (WDI) and Historical Income Classifications, CEPII Gravity V202211, and Penn World Table 11.0.

## License

This repository is released under the MIT License (see `LICENSE`).
