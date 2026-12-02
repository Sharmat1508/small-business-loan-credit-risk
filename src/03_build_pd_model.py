"""
STEP 3 - Build a Probability-of-Default (PD) model.

* Development sample : loans approved FY1995-2004 -> split 60% train / 20% validation / 20% test
* Out-of-time sample : loans approved FY2005-2008 -> used later to monitor how the model holds up
  in the financial-crisis vintages (data the model never saw).
* Two models compete: an interpretable Logistic Regression (scorecard-style) vs. a
  Gradient Boosting challenger. The challenger only wins if it is clearly better (>= +0.01 AUC),
  because explainability matters for credit decisions.

Only information known AT APPROVAL is used. Outcome fields (charge-off amount/date,
disbursement, balance) are excluded to avoid data leakage.

Input : data/processed/loans_clean.parquet
Output: models/pd_model.joblib, data/processed/scored_*.parquet, outputs/tables/model_*.csv
Run   : python src/03_build_pd_model.py
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from utils import (PROCESSED, MODELS, read_parquet, write_parquet, save_table,
                   save_fig, save_metrics, BLUE, RED, GREY)

DEV_YEARS = (1995, 2004)
OOT_YEARS = (2005, 2008)
RANDOM_STATE = 42
MIN_AUC_GAIN_FOR_CHALLENGER = 0.01

NUMERIC = ["log_loan_amount", "sba_guarantee_pct", "log_employees",
           "log_jobs_created", "log_jobs_retained", "is_franchise",
           "out_of_state_bank"]
CATEGORICAL = ["sector", "business_age", "urban_rural", "revolving_line", "low_doc", "state"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "defaulted"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_loan_amount"] = np.log1p(df["gross_approved"])
    df["log_employees"] = np.log1p(df["num_employees"].clip(lower=0))
    df["log_jobs_created"] = np.log1p(df["jobs_created"].clip(lower=0))
    df["log_jobs_retained"] = np.log1p(df["jobs_retained"].clip(lower=0))
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    return df


def logistic_model() -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200, drop="first"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000, C=1.0))])


def gradient_boosting_model() -> Pipeline:
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATEGORICAL),
    ])
    cat_idx = list(range(len(NUMERIC), len(FEATURES)))
    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
        categorical_features=cat_idx, early_stopping=True, random_state=RANDOM_STATE)
    return Pipeline([("prep", prep), ("model", model)])


def ks_statistic(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(model_name, sample, y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"model": model_name, "sample": sample, "rows": len(y),
            "auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(ks_statistic(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4),
            "avg_predicted_pd": round(float(np.mean(p)), 4), "actual_default_rate": round(float(np.mean(y)), 4)}


def risk_drivers(lr_pipeline) -> pd.DataFrame:
    """Odds ratios from the logistic model = plain-English risk drivers."""
    prep = lr_pipeline.named_steps["prep"]
    encoder = prep.named_transformers_["cat"]
    # baseline (dropped) category of each categorical column, e.g. business_age -> 'Existing'
    baselines = {col: cats[idx] for col, cats, idx in zip(CATEGORICAL, encoder.categories_, encoder.drop_idx_)}

    def readable(name):
        name = name.replace("num__", "")
        if name.startswith("cat__"):
            name = name[5:]
            col = next(c for c in CATEGORICAL if name.startswith(c + "_"))
            return f"{col} = {name[len(col) + 1:]} (vs. {baselines[col]})"
        return f"{name} (+1 std dev)"

    names = prep.get_feature_names_out()
    coefs = lr_pipeline.named_steps["model"].coef_[0]
    drivers = pd.DataFrame({"feature": [readable(n) for n in names], "coefficient": coefs})
    drivers["odds_ratio"] = np.exp(drivers["coefficient"])
    drivers["direction"] = np.where(drivers["coefficient"] > 0, "increases risk", "decreases risk")
    drivers["abs_coef"] = drivers["coefficient"].abs()
    return drivers.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")


def plot_roc(curves):
    fig, ax = plt.subplots(figsize=(6, 6))
    for (label, y, p), color in zip(curves, [BLUE, RED]):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Random")
    ax.set_xlabel("False positive rate (good loans flagged)")
    ax.set_ylabel("True positive rate (defaults caught)")
    ax.set_title("ROC curve - test set")
    ax.legend(loc="lower right")
    save_fig(fig, "04_roc_curve.png")


def plot_drivers(drivers):
    top = drivers.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["coefficient"], color=[RED if c > 0 else BLUE for c in top["coefficient"]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Log-odds effect on default (red = raises risk, blue = lowers it)")
    ax.set_title("Top 15 drivers of small-business loan default")
    save_fig(fig, "05_top_risk_drivers.png")


def main():
    print("Step 3: building PD models ...")
    loans = add_features(read_parquet(PROCESSED / "loans_clean.parquet"))
    dev = loans[loans["approval_fy"].between(*DEV_YEARS)].reset_index(drop=True)
    oot = loans[loans["approval_fy"].between(*OOT_YEARS)].reset_index(drop=True)

    train, temp = train_test_split(dev, test_size=0.4, stratify=dev[TARGET], random_state=RANDOM_STATE)
    valid, test = train_test_split(temp, test_size=0.5, stratify=temp[TARGET], random_state=RANDOM_STATE)
    print(f"  train {len(train):,} | validation {len(valid):,} | test {len(test):,} | out-of-time {len(oot):,}")

    models = {"Logistic Regression": logistic_model(), "Gradient Boosting": gradient_boosting_model()}
    rows = []
    for name, pipe in models.items():
        print(f"  fitting {name} ...")
        pipe.fit(train[FEATURES], train[TARGET])
        for sample_name, sample in [("validation", valid), ("test", test)]:
            rows.append(evaluate(name, sample_name, sample[TARGET], pipe.predict_proba(sample[FEATURES])[:, 1]))
    metrics = pd.DataFrame(rows)
    save_table(metrics, "model_comparison.csv")
    print(metrics[["model", "sample", "auc", "gini", "ks"]].to_string(index=False))

    # Champion / challenger decision is made on VALIDATION, never on test
    v = metrics[metrics["sample"] == "validation"].set_index("model")["auc"]
    gain = v["Gradient Boosting"] - v["Logistic Regression"]
    champion_name = "Gradient Boosting" if gain >= MIN_AUC_GAIN_FOR_CHALLENGER else "Logistic Regression"
    champion = models[champion_name]
    print(f"  champion: {champion_name} (challenger AUC gain on validation = {gain:+.4f})")
    joblib.dump(champion, MODELS / "pd_model.joblib")

    drivers = risk_drivers(models["Logistic Regression"])
    save_table(drivers, "model_risk_drivers.csv")
    plot_drivers(drivers)
    plot_roc([(n, test[TARGET], m.predict_proba(test[FEATURES])[:, 1]) for n, m in models.items()])

    # Score every sample with the champion and save for the strategy + monitoring steps
    for name, df in [("valid", valid), ("test", test), ("oot", oot)]:
        out = df.copy()
        out["pd"] = champion.predict_proba(df[FEATURES])[:, 1]
        write_parquet(out, PROCESSED / f"scored_{name}.parquet")

    champ_test = metrics[(metrics["model"] == champion_name) & (metrics["sample"] == "test")].iloc[0]
    save_metrics("model", {
        "champion": champion_name,
        "train_rows": len(train), "valid_rows": len(valid), "test_rows": len(test), "oot_rows": len(oot),
        "test_auc": champ_test["auc"], "test_gini": champ_test["gini"], "test_ks": champ_test["ks"],
        "lr_test_auc": float(metrics.query("model == 'Logistic Regression' and sample == 'test'")["auc"].iloc[0]),
        "gb_test_auc": float(metrics.query("model == 'Gradient Boosting' and sample == 'test'")["auc"].iloc[0]),
        "top_risk_drivers": drivers.head(5)["feature"].tolist(),
    })
    print("Step 3 complete.\n")


if __name__ == "__main__":
    main()
