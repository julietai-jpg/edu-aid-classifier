"""Download OECD CRS project-level data and keep only education-sector rows.

Source: OECD Creditor Reporting System (CRS) bulk files, fetched with the
`oda_reader` package (https://docs.one.org/tools/oda-reader/), which pulls the
official yearly files published by the OECD:
https://data-explorer.oecd.org/  (dataset: "CRS: Creditor Reporting System (flows)")

Usage:
    python src/download_data.py --years 2019 2020 2021 2022 2023

Output: data/raw/crs_education_<year>.csv.gz (one file per year; years already
downloaded are skipped, so the script can be re-run after a failed year).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import oda_reader

KEEP_COLS = [
    "Year", "DonorName", "AgencyName", "CrsID", "ProjectNumber", "RecipientName",
    "FlowName", "PurposeCode", "PurposeName", "SectorCode", "SectorName",
    "ProjectTitle", "ShortDescription", "LongDescription", "USD_Disbursement",
]
EDUCATION_SECTORS = {111, 112, 113, 114}  # 3-digit DAC sector codes for education

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def education_rows(year: int) -> pd.DataFrame:
    parts = []
    for chunk in oda_reader.download_crs_file(year, as_iterator=True):
        sector = pd.to_numeric(chunk["SectorCode"], errors="coerce")
        keep = chunk.loc[sector.isin(EDUCATION_SECTORS), KEEP_COLS]
        if len(keep):
            parts.append(keep)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEEP_COLS)
    print(f"{year}: {len(df):,} education rows", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023])
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    failed = []
    for y in args.years:
        out = RAW / f"crs_education_{y}.csv.gz"
        if out.exists():
            print(f"{y}: already downloaded, skipping")
            continue
        try:
            education_rows(y).to_csv(out, index=False, compression="gzip")
        except Exception as e:  # one missing year should not stop the others
            failed.append(y)
            print(f"WARNING: could not download {y}: {str(e)[:300]}", file=sys.stderr)
    if failed:
        sys.exit(f"Failed years: {failed}. Re-run later; finished years are kept.")


if __name__ == "__main__":
    main()
