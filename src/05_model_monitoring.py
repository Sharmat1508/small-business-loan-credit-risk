"""
STEP 5 - Monitoring plan: would this model have held up in the 2005-2008 crisis vintages?

Compares the development test set (FY1995-2004) with the out-of-time sample (FY2005-2008):
  * Population Stability Index (PSI) of the score and of each input (CSI)
  * Rank ordering (AUC / KS) on the new data
  * Calibration: actual vs. predicted default rate, overall, by risk band and by vintage
Each metric gets a Green / Amber / Red status and a pre-agreed action.

Input : data/processed/scored_valid.parquet, scored_test.parquet, scored_oot.parquet
Output: outputs/tables/monitoring_*.csv, outputs/figures/08_*.png
Run   : python src/05_model_monitoring.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from utils import (PROCESSED, read_parquet, save_table, save_fig, save_metrics, load_metrics,
                   make_band_edges, assign_band, psi, BLUE, RED)

NUMERIC_INPUTS = ["log_loan_amount", "sba_guarantee_pct", "log_employees"]
CATEGORICAL_INPUTS = ["sector", "business_age", "urban_rural", "revolving_line", "low_doc"]


def status(value, amber, red, higher_is_worse=True):
    if not higher_is_worse:
        value, amber, red = -value, -amber, -red
    return "RED" if value >= red else "AMBER" if value >= amber else "GREEN"


def main():
    print("Step 5: out-of-time monitoring ...")
    valid = read_parquet(PROCESSED / "scored_valid.parquet")
    ref = read_parquet(PROCESSED / "scored_test.parquet")   # development reference
    oot = read_parquet(PROCESSED / "scored_oot.parquet")    # "future" data

    # --- stability -------------------------------------------------------------
    score_psi = psi(ref["pd"], oot["pd"])
    csi = [{"input": c, "type": "numeric", "psi": psi(ref[c], oot[c])} for c in NUMERIC_INPUTS]
    csi += [{"input": c, "type": "categorical", "psi": psi(ref[c], oot[c], categorical=True)} for c in CATEGORICAL_INPUTS]
    csi = pd.DataFrame(csi).sort_values("psi", ascending=False).round(4)
    csi["status"] = [status(v, 0.10, 0.25) for v in csi["psi"]]
    save_table(csi, "monitoring_input_stability.csv")

    # --- discrimination --------------------------------------------------------
    dev_auc, oot_auc = roc_auc_score(ref["defaulted"], ref["pd"]), roc_auc_score(oot["defaulted"], oot["pd"])
    fpr, tpr, _ = roc_curve(oot["defaulted"], oot["pd"])
    oot_ks = float(np.max(tpr - fpr))

    # --- calibration -----------------------------------------------------------
    ae_ratio = oot["defaulted"].mean() / oot["pd"].mean()   # actual / expected
    edges = make_band_edges(valid["pd"])
    by_band = []
    for label, df in [("Development (FY95-04)", ref), ("Out-of-time (FY05-08)", oot)]:
        t = df.assign(risk_band=assign_band(df["pd"], edges)).groupby("risk_band").agg(
            loans=("pd", "size"), predicted_pd=("pd", "mean"), actual_default_rate=("defaulted", "mean"))
        by_band.append(t.reset_index().assign(sample=label))
    by_band = pd.concat(by_band).round(4)
    save_table(by_band, "monitoring_calibration_by_band.csv")

    by_vintage = oot.groupby("approval_fy").agg(
        loans=("pd", "size"), predicted_pd=("pd", "mean"), actual_default_rate=("defaulted", "mean")).reset_index()
    by_vintage["actual_to_expected"] = by_vintage["actual_default_rate"] / by_vintage["predicted_pd"]
    save_table(by_vintage.round(4), "monitoring_by_vintage.csv")

    # --- the monitoring dashboard: metric, thresholds, status, action ------------
    dashboard = pd.DataFrame([
        {"metric": "Score PSI (dev vs. new loans)", "value": round(score_psi, 3),
         "green": "< 0.10", "amber": "0.10-0.25", "red": "> 0.25",
         "status": status(score_psi, 0.10, 0.25),
         "action_if_red": "Investigate applicant-mix shift; review cutoff and marketing targeting"},
        {"metric": "Max input CSI", "value": round(csi["psi"].max(), 3),
         "green": "< 0.10", "amber": "0.10-0.25", "red": "> 0.25",
         "status": status(csi["psi"].max(), 0.10, 0.25),
         "action_if_red": f"Deep-dive the drifting input ({csi.iloc[0]['input']})"},
        {"metric": "AUC drop vs. development", "value": round(dev_auc - oot_auc, 3),
         "green": "< 0.03", "amber": "0.03-0.05", "red": "> 0.05",
         "status": status(dev_auc - oot_auc, 0.03, 0.05),
         "action_if_red": "Rebuild model on recent vintages"},
        {"metric": "Actual / expected default rate", "value": round(ae_ratio, 2),
         "green": "0.90-1.10", "amber": "1.10-1.25", "red": "> 1.25",
         "status": status(abs(ae_ratio - 1), 0.10, 0.25),
         "action_if_red": "Recalibrate PDs, tighten cutoff, re-price riskiest tiers"},
    ])
    save_table(dashboard, "monitoring_dashboard.csv")
    print(dashboard[["metric", "value", "status"]].to_string(index=False))

    # --- charts ------------------------------------------------------------------
    fig, ax = plt.subplots()
    ax.plot(by_vintage["approval_fy"], by_vintage["predicted_pd"] * 100, color=BLUE, marker="o", lw=2, label="Predicted PD %")
    ax.plot(by_vintage["approval_fy"], by_vintage["actual_default_rate"] * 100, color=RED, marker="o", lw=2, label="Actual default %")
    ax.set_xticks(by_vintage["approval_fy"])
    ax.set_xlabel("Approval fiscal year")
    ax.set_ylabel("%")
    verdict = ("under-predicts defaults" if ae_ratio > 1.10 else
               "over-predicts defaults" if ae_ratio < 0.90 else "stays well calibrated")
    ax.set_title(f"Out-of-time check (FY05-08): AUC {oot_auc:.3f}, model {verdict} (A/E = {ae_ratio:.2f})")
    ax.legend()
    save_fig(fig, "08_monitoring_actual_vs_expected.png")

    save_metrics("monitoring", {
        "dev_auc": round(dev_auc, 4), "oot_auc": round(oot_auc, 4), "oot_ks": round(oot_ks, 4),
        "auc_drop": round(dev_auc - oot_auc, 4), "score_psi": round(score_psi, 4),
        "oot_actual_default_rate": round(float(oot["defaulted"].mean()), 4),
        "oot_predicted_pd": round(float(oot["pd"].mean()), 4),
        "actual_to_expected": round(float(ae_ratio), 2),
        "red_flags": dashboard.loc[dashboard["status"] == "RED", "metric"].tolist(),
    })
    print("Step 5 complete.\n")


if __name__ == "__main__":
    main()
