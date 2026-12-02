"""
STEP 4 - Turn the model into a business decision: approval cutoff + risk-based pricing.

Profit logic (simple, transparent assumptions - change them below and re-run):
  * A loan paid in full earns the bank NET_MARGIN_ON_GOOD_LOAN x principal over its life.
  * A charged-off loan costs the bank the charged-off principal NOT covered by the SBA
    guarantee:  loss = chargeoff_amount x (1 - sba_guarantee_pct).

The cutoff is CHOSEN on the validation set and REPORTED on the untouched test set,
so the profit uplift is not "graded on its own homework".

Input : data/processed/scored_valid.parquet, scored_test.parquet
Output: outputs/tables/strategy_*.csv, outputs/figures/06_*.png, 07_*.png
Run   : python src/04_credit_strategy_and_pricing.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import (PROCESSED, read_parquet, save_table, save_fig, save_metrics,
                   make_band_edges, assign_band, BLUE, RED, GREY)

# ---- business assumptions (state these clearly in interviews) -------------------
NET_MARGIN_ON_GOOD_LOAN = 0.05   # lifetime net profit on a paid-in-full loan, % of principal
TARGET_MARGIN = 0.02             # profit cushion the bank wants on top of expected losses
N_BANDS = 10


def add_economics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bank_loss"] = np.where(df["defaulted"] == 1, df["chargeoff_amount"] * (1 - df["sba_guarantee_pct"]), 0.0)
    df["profit"] = np.where(df["defaulted"] == 1, -df["bank_loss"], NET_MARGIN_ON_GOOD_LOAN * df["gross_approved"])
    return df


def policy_result(df, threshold) -> dict:
    approved = df[df["pd"] <= threshold]
    declined = df[df["pd"] > threshold]
    return {
        "pd_cutoff": threshold,
        "approval_rate": len(approved) / len(df),
        "approved_default_rate": approved["defaulted"].mean() if len(approved) else np.nan,
        "profit": approved["profit"].sum(),
        "losses_avoided": declined["bank_loss"].sum(),
        "good_loans_declined": int((declined["defaulted"] == 0).sum()),
        "defaults_avoided": int(declined["defaulted"].sum()),
    }


def cutoff_sweep(df) -> pd.DataFrame:
    thresholds = np.unique(np.quantile(df["pd"], np.linspace(0.05, 1.0, 96)))
    return pd.DataFrame([policy_result(df, t) for t in thresholds])


def band_table(df, edges, threshold) -> pd.DataFrame:
    df = df.assign(risk_band=assign_band(df["pd"], edges))
    g = df.groupby("risk_band").agg(
        loans=("pd", "size"), min_pd=("pd", "min"), max_pd=("pd", "max"), avg_pd=("pd", "mean"),
        actual_default_rate=("defaulted", "mean"), approved_usd=("gross_approved", "sum"),
        bank_loss_usd=("bank_loss", "sum"), profit_usd=("profit", "sum"))
    good_usd = df[df["defaulted"] == 0].groupby("risk_band")["gross_approved"].sum()
    g["loss_rate_pct_of_principal"] = g["bank_loss_usd"] / g["approved_usd"] * 100
    # Break-even lifetime margin: the margin on good loans needed to pay for this band's losses
    g["breakeven_margin_pct"] = g["bank_loss_usd"] / good_usd * 100
    g["recommended_margin_pct"] = g["breakeven_margin_pct"] + TARGET_MARGIN * 100
    g["decision"] = np.where(g["avg_pd"] <= threshold, "Approve", "Decline / manual review")
    tiers = iter("ABCDEFGHIJ")
    g["pricing_tier"] = [next(tiers) if d == "Approve" else "-" for d in g["decision"]]
    return g.reset_index().round(4)


def plot_profit_curve(sweep, best, baseline):
    fig, ax = plt.subplots()
    ax.plot(sweep["approval_rate"] * 100, sweep["profit"] / 1e6, color=BLUE, lw=2)
    ax.axhline(baseline["profit"] / 1e6, color=GREY, ls="--", lw=1, label="Approve everyone")
    ax.scatter([best["approval_rate"] * 100], [best["profit"] / 1e6], color=RED, s=80, zorder=5,
               label=f"Recommended cutoff: approve {best['approval_rate']:.0%}")
    ax.set_xlabel("Approval rate %")
    ax.set_ylabel("Portfolio profit ($M)")
    ax.set_title("Profit vs. approval rate (test set)")
    ax.legend()
    save_fig(fig, "06_profit_vs_approval_rate.png")


def plot_bands(bands):
    fig, ax = plt.subplots()
    colors = [BLUE if d == "Approve" else RED for d in bands["decision"]]
    ax.bar(bands["risk_band"].astype(str), bands["actual_default_rate"] * 100, color=colors)
    ax.plot(bands["risk_band"].astype(str), bands["avg_pd"] * 100, color="black", marker="o", lw=1.5,
            label="Predicted PD %")
    ax.set_xlabel("Risk band (1 = lowest risk)")
    ax.set_ylabel("Default rate %")
    ax.set_title("Actual vs. predicted default rate by risk band (blue = approve, red = decline)")
    ax.legend()
    save_fig(fig, "07_risk_bands.png")


def main():
    print("Step 4: approval strategy + risk-based pricing ...")
    valid = add_economics(read_parquet(PROCESSED / "scored_valid.parquet"))
    test = add_economics(read_parquet(PROCESSED / "scored_test.parquet"))

    # 1) choose the profit-maximizing cutoff on VALIDATION
    sweep_valid = cutoff_sweep(valid)
    best_cutoff = float(sweep_valid.loc[sweep_valid["profit"].idxmax(), "pd_cutoff"])

    # 2) report it on TEST against the "approve everyone" baseline
    baseline = policy_result(test, 1.0)
    chosen = policy_result(test, best_cutoff)
    sweep_test = cutoff_sweep(test)
    save_table(sweep_test.round(4), "strategy_cutoff_sweep_test.csv")

    uplift = chosen["profit"] - baseline["profit"]
    summary = pd.DataFrame([{"policy": "Approve everyone (baseline)", **baseline},
                            {"policy": f"Model cutoff PD <= {best_cutoff:.3f}", **chosen}])
    save_table(summary.round(4), "strategy_policy_comparison.csv")
    print(summary[["policy", "approval_rate", "approved_default_rate", "profit"]].to_string(index=False))

    # 3) risk bands + pricing tiers (edges from validation, applied to test)
    edges = make_band_edges(valid["pd"], N_BANDS)
    bands = band_table(test, edges, best_cutoff)
    save_table(bands, "strategy_risk_bands_and_pricing.csv")
    plot_profit_curve(sweep_test, chosen, baseline)
    plot_bands(bands)

    approved_bands = bands[bands["decision"] == "Approve"]
    save_metrics("strategy", {
        "assumed_margin_on_good_loans": NET_MARGIN_ON_GOOD_LOAN,
        "pd_cutoff": round(best_cutoff, 4),
        "test_loans": len(test),
        "approval_rate": round(chosen["approval_rate"], 4),
        "baseline_default_rate": round(baseline["approved_default_rate"], 4),
        "approved_default_rate": round(chosen["approved_default_rate"], 4),
        "default_rate_reduction_pct_pts": round((baseline["approved_default_rate"] - chosen["approved_default_rate"]) * 100, 2),
        "baseline_profit_usd": round(baseline["profit"], 0),
        "model_profit_usd": round(chosen["profit"], 0),
        "profit_uplift_usd": round(uplift, 0),
        "profit_uplift_pct": round(uplift / abs(baseline["profit"]) * 100, 1) if baseline["profit"] else None,
        "losses_avoided_usd": round(chosen["losses_avoided"], 0),
        "defaults_avoided": chosen["defaults_avoided"],
        "good_loans_declined": chosen["good_loans_declined"],
        "lowest_band_default_rate_pct": round(bands.iloc[0]["actual_default_rate"] * 100, 2),
        "highest_band_default_rate_pct": round(bands.iloc[-1]["actual_default_rate"] * 100, 2),
        "pricing_tiers": len(approved_bands),
        "margin_range_pct": [round(approved_bands["recommended_margin_pct"].min(), 2),
                             round(approved_bands["recommended_margin_pct"].max(), 2)],
    })
    print(f"  profit uplift vs approve-all on test: ${uplift:,.0f}")
    print("Step 4 complete.\n")


if __name__ == "__main__":
    main()
