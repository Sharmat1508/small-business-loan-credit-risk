"""Run the whole pipeline end to end:  python run_all.py"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    "01_clean_data.py",
    "02_eda_and_hypothesis_tests.py",
    "03_build_pd_model.py",
    "04_credit_strategy_and_pricing.py",
    "05_model_monitoring.py",
    "06_results_summary.py",
]

src = Path(__file__).resolve().parent / "src"
start = time.time()
for step in STEPS:
    print(f"========== {step} ==========")
    result = subprocess.run([sys.executable, str(src / step)])
    if result.returncode != 0:
        sys.exit(f"\nPipeline stopped: {step} failed. Copy the error above and fix it before re-running.")
print(f"\nAll steps finished in {time.time() - start:,.0f} seconds.")
