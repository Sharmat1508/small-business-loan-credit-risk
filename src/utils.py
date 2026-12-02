"""Shared paths and helper functions used by every step of the pipeline."""
from pathlib import Path
import json

import duckdb
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save charts straight to files (no pop-up windows needed)
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "SBAnational.csv"
PROCESSED = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
MODELS = ROOT / "models"
METRICS_FILE = ROOT / "outputs" / "metrics.json"

for folder in (PROCESSED, TABLES, FIGURES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

# Consistent chart styling
plt.rcParams.update({
    "figure.figsize": (9, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "text.parse_math": False,  # show "$50K" literally instead of as math
})
BLUE, RED, GREY = "#2a6fdb", "#d1495b", "#8d99ae"


# ---------------------------------------------------------------- data I/O
def read_parquet(path: Path) -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    con.close()
    return df


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    con = duckdb.connect()
    con.register("df_view", df)
    con.execute(f"COPY df_view TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.close()


def save_table(df: pd.DataFrame, name: str) -> None:
    path = TABLES / name
    df.to_csv(path, index=False)
    print(f"  saved table -> {path.relative_to(ROOT)}")


def save_fig(fig, name: str) -> None:
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved chart -> {path.relative_to(ROOT)}")


# ---------------------------------------------------------------- metrics log
def _to_builtin(obj):
    if hasattr(obj, "item"):  # numpy number -> python number
        return obj.item()
    return str(obj)


def save_metrics(section: str, values: dict) -> None:
    """Store headline numbers so the final summary can quote them exactly."""
    data = load_metrics()
    data[section] = values
    METRICS_FILE.write_text(json.dumps(data, indent=2, default=_to_builtin))


def load_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {}


# ---------------------------------------------------------------- risk bands
def make_band_edges(pd_scores, n_bands: int = 10) -> np.ndarray:
    """Decile cut points of predicted PD (computed once, on the validation set)."""
    edges = np.quantile(pd_scores, np.linspace(0, 1, n_bands + 1))
    edges[0], edges[-1] = 0.0, 1.0
    return np.unique(edges)


def assign_band(pd_scores, edges) -> np.ndarray:
    """Band 1 = lowest predicted risk, band 10 = highest."""
    return np.clip(np.searchsorted(edges, pd_scores, side="right"), 1, len(edges) - 1)


def psi(expected, actual, edges=None, categorical=False) -> float:
    """Population Stability Index: how much a distribution has shifted.
    < 0.10 stable | 0.10-0.25 moderate shift | > 0.25 major shift."""
    if categorical:
        e = pd.Series(expected).astype(str).value_counts(normalize=True)
        a = pd.Series(actual).astype(str).value_counts(normalize=True)
        e, a = e.align(a, fill_value=0)
    else:
        if edges is None:
            edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
            edges[0], edges[-1] = -np.inf, np.inf
        e = pd.Series(np.histogram(expected, bins=edges)[0]) / len(expected)
        a = pd.Series(np.histogram(actual, bins=edges)[0]) / len(actual)
    e, a = e.clip(lower=1e-4), a.clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())
