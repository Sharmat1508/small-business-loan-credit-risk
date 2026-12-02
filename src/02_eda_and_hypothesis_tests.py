"""
STEP 2 - Exploratory analysis in SQL + statistical hypothesis tests.

Runs every query in sql/eda/, saves each result as a CSV, draws the key charts and
tests three business hypotheses about what drives small-business loan defaults.

Input : data/processed/loans_clean.parquet
Output: outputs/tables/eda_*.csv, outputs/tables/hypothesis_tests.csv, outputs/figures/*.png
Run   : python src/02_eda_and_hypothesis_tests.py
"""
import duckdb
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

from utils import PROCESSED, SQL_DIR, save_table, save_fig, save_metrics, BLUE, RED, GREY


def run_eda_queries(con) -> dict:
    results = {}
    for sql_file in sorted((SQL_DIR / "eda").glob("*.sql")):
        name = sql_file.stem[3:]  # drop the "01_" prefix
        df = con.execute(sql_file.read_text()).df()
        save_table(df, f"eda_{name}.csv")
        results[name] = df
    return results


def plot_vintage(df):
    fig, ax = plt.subplots()
    ax.bar(df["approval_fy"], df["loans"] / 1000, color=GREY, alpha=0.5, label="Loans approved (K)")
    ax.set_ylabel("Loans approved (thousands)")
    ax2 = ax.twinx()
    ax2.plot(df["approval_fy"], df["default_rate_pct"], color=RED, marker="o", lw=2, label="Default rate %")
    ax2.set_ylabel("Default (charge-off) rate %")
    ax2.grid(False)
    ax.axvspan(2004.5, 2008.5, color=RED, alpha=0.08)
    ax.text(2006.5, 0.97, "FY2005-08: crisis-era vintages", fontsize=8, color=RED, ha="center", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_title("Loan volume and default rate by approval year (vintage)")
    ax.set_xlabel("Approval fiscal year")
    save_fig(fig, "01_default_rate_by_vintage.png")


def plot_sector(df):
    df = df.sort_values("default_rate_pct")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    overall = (df["default_rate_pct"] * df["loans"]).sum() / df["loans"].sum()
    colors = [RED if v > overall else BLUE for v in df["default_rate_pct"]]
    ax.barh(df["sector"], df["default_rate_pct"], color=colors)
    ax.axvline(overall, color="black", ls="--", lw=1)
    ax.text(overall, -0.9, f" avg {overall:.1f}%", fontsize=8)
    ax.set_xlabel("Default rate %")
    ax.set_title("Default rate by industry sector (red = above average)")
    save_fig(fig, "02_default_rate_by_sector.png")


def plot_loan_size(df):
    fig, ax = plt.subplots()
    labels = df["loan_size_bucket"].str[3:]
    ax.bar(labels, df["default_rate_pct"], color=BLUE, label="Default rate %")
    ax.plot(labels, df["loss_rate_pct"], color=RED, marker="o", lw=2, label="$ loss rate %")
    for x, v in zip(labels, df["default_rate_pct"]):
        ax.text(x, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("%")
    ax.set_title("Smaller loans default far more often")
    ax.legend()
    save_fig(fig, "03_default_rate_by_loan_size.png")


def two_group_test(con, hypothesis, group_sql, group_a, group_b):
    """Chi-square test: is the default rate of group A really different from group B?"""
    q = f"""
        SELECT {group_sql} AS grp, sum(defaulted) AS defaults, count(*) - sum(defaulted) AS non_defaults
        FROM loans WHERE {group_sql} IN ('{group_a}', '{group_b}') GROUP BY grp
    """
    t = con.execute(q).df().set_index("grp").loc[[group_a, group_b]]
    chi2, p_value, _, _ = chi2_contingency(t[["defaults", "non_defaults"]].values)
    rate = t["defaults"] / (t["defaults"] + t["non_defaults"]) * 100
    return {
        "hypothesis": hypothesis,
        "group_a": group_a, "group_a_default_rate_pct": round(rate[group_a], 2),
        "group_b": group_b, "group_b_default_rate_pct": round(rate[group_b], 2),
        "difference_pct_pts": round(rate[group_a] - rate[group_b], 2),
        "chi_square": round(chi2, 1),
        "p_value": p_value,
        "conclusion": "Significant (p < 0.05) - reject H0" if p_value < 0.05 else "Not significant - keep H0",
    }


def main():
    print("Step 2: exploratory analysis + hypothesis tests ...")
    con = duckdb.connect()
    con.execute(f"CREATE VIEW loans AS SELECT * FROM read_parquet('{(PROCESSED / 'loans_clean.parquet').as_posix()}')")

    eda = run_eda_queries(con)
    plot_vintage(eda["default_rate_by_vintage"])
    plot_sector(eda["default_rate_by_sector"])
    plot_loan_size(eda["default_rate_by_loan_size"])

    tests = pd.DataFrame([
        two_group_test(con, "H1: New businesses default more than established ones",
                       "business_age", "New", "Existing"),
        two_group_test(con, "H2: Real-estate-backed loans default less than other loans",
                       "CASE WHEN real_estate_backed = 1 THEN 'Real estate' ELSE 'Other' END",
                       "Other", "Real estate"),
        two_group_test(con, "H3: Loans from out-of-state banks default more",
                       "CASE WHEN out_of_state_bank = 1 THEN 'Out-of-state' ELSE 'In-state' END",
                       "Out-of-state", "In-state"),
    ])
    save_table(tests, "hypothesis_tests.csv")
    print(tests[["hypothesis", "group_a_default_rate_pct", "group_b_default_rate_pct", "p_value"]].to_string(index=False))

    vint = eda["default_rate_by_vintage"]
    vint_big = vint[vint["loans"] >= 1000]
    sector = eda["default_rate_by_sector"]
    size = eda["default_rate_by_loan_size"]
    save_metrics("eda", {
        "worst_vintage_year": int(vint_big.loc[vint_big["default_rate_pct"].idxmax(), "approval_fy"]),
        "worst_vintage_default_rate_pct": float(vint_big["default_rate_pct"].max()),
        "riskiest_sector": sector.iloc[0]["sector"],
        "riskiest_sector_default_rate_pct": float(sector.iloc[0]["default_rate_pct"]),
        "safest_sector": sector.iloc[-1]["sector"],
        "safest_sector_default_rate_pct": float(sector.iloc[-1]["default_rate_pct"]),
        "small_loan_default_rate_pct": float(size.iloc[0]["default_rate_pct"]),
        "large_loan_default_rate_pct": float(size.iloc[-1]["default_rate_pct"]),
        "hypotheses_significant": int((tests["p_value"] < 0.05).sum()),
    })
    con.close()
    print("Step 2 complete.\n")


if __name__ == "__main__":
    main()
