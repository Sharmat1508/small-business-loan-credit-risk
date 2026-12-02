"""
STEP 1 - Clean the raw SBA loan file with SQL (DuckDB) and run data-quality checks.

Input : data/raw/SBAnational.csv
Output: data/processed/loans_clean.parquet, outputs/tables/data_quality.csv
Run   : python src/01_clean_data.py
"""
import sys

import duckdb
import pandas as pd

from utils import RAW_FILE, PROCESSED, SQL_DIR, ROOT, save_table, save_metrics


def main():
    if not RAW_FILE.exists():
        sys.exit(
            f"\nERROR: could not find {RAW_FILE.relative_to(ROOT)}\n"
            "Download SBAnational.csv (see README > Data) and put it in data/raw/\n"
        )

    print("Step 1: cleaning raw loan data with SQL ...")
    con = duckdb.connect()
    sql = (SQL_DIR / "01_clean_loans.sql").read_text().replace("{{RAW_FILE}}", RAW_FILE.as_posix())
    con.execute(sql)

    raw_rows = con.execute("SELECT count(*) FROM raw").fetchone()[0]
    clean_rows = con.execute("SELECT count(*) FROM loans").fetchone()[0]
    print(f"  raw rows loaded : {raw_rows:,}")
    print(f"  clean rows kept : {clean_rows:,}  ({clean_rows / raw_rows:.1%} of raw)")

    # ---- data-quality report: one row per column ---------------------------------
    loans = con.execute("SELECT * FROM loans").df()
    quality = pd.DataFrame({
        "column": loans.columns,
        "dtype": [str(t) for t in loans.dtypes],
        "null_count": loans.isna().sum().values,
        "distinct_values": [loans[c].nunique() for c in loans.columns],
        "example_value": [loans[c].dropna().iloc[0] if loans[c].notna().any() else None for c in loans.columns],
    })
    save_table(quality, "data_quality.csv")

    # ---- sanity checks: stop early if something is clearly wrong --------------------
    assert clean_rows > 0, "No rows survived cleaning - check the raw file's column names."
    assert loans["loan_id"].is_unique, "Duplicate loan IDs remain."
    assert loans["defaulted"].isin([0, 1]).all(), "Target must be 0/1."

    default_rate = loans["defaulted"].mean()
    print(f"  overall default (charge-off) rate: {default_rate:.1%}")
    print(f"  approval years: {loans['approval_fy'].min()} - {loans['approval_fy'].max()}")

    out = PROCESSED / "loans_clean.parquet"
    con.execute(f"COPY loans TO '{out.as_posix()}' (FORMAT PARQUET)")
    con.close()
    print(f"  saved -> {out.relative_to(ROOT)}")

    save_metrics("data", {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "overall_default_rate": round(default_rate, 4),
        "total_approved_usd": round(float(loans["gross_approved"].sum()), 0),
        "min_year": int(loans["approval_fy"].min()),
        "max_year": int(loans["approval_fy"].max()),
    })
    print("Step 1 complete.\n")


if __name__ == "__main__":
    main()
