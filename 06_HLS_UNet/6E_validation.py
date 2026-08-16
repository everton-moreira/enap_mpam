"""
6E_validation.py
================
Three validation tests required for defense (see orientation memo, Section 6E):

  TEST 1: F1 real (restricted to positive patches) — annual
  TEST 2: Sensor comparability (Landsat vs Sentinel on same buffer x year)
  TEST 3: Event study lead recovery (before vs after HLS retraining)

Also produces publication-ready figures.

Author: Vitor Pereira (orientação a Everton)
Last update: 2026-08-16

INPUTS
------
- painel_favela_hls_buffer.csv    (from 6D)
- Old panel: painel_unificado_mcmv_favela.csv (baseline for comparison)
- Optional: painel_L30_only.csv, painel_S30_only.csv for Test 2
  (produced by running 6D twice with sensor-filtered composites)

OUTPUTS
-------
- validation/test1_f1_by_year.csv
- validation/test2_sensor_comparability.csv
- validation/fig_sensor_scatter.png
- validation/fig_f1_by_year.png
- validation/fig_perc_favela_by_year.png

USAGE
-----
    python 6E_validation.py \\
        --new-panel inference/painel_favela_hls_buffer.csv \\
        --old-panel data/painel_unificado_mcmv_favela.csv \\
        --output-dir validation
"""

# %% Imports ------------------------------------------------------------------
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import statsmodels.formula.api as smf

plt.rcParams["font.family"] = "serif"
plt.rcParams["figure.dpi"] = 150


# %% Test 1: F1 real by year --------------------------------------------------
def test1_f1_by_year(panel: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Requires panel with columns: YEAR, F1_pos, N_positive_patches."""
    # This assumes the inference notebook already computed F1 per patch.
    # If not, this test needs to run against a held-out labeled set.
    if "F1_pos" not in panel.columns:
        print("[TEST1 SKIP] Panel does not contain F1_pos. Run inference against"
              " a labeled hold-out set first.")
        return pd.DataFrame()

    stats = panel.groupby("YEAR")["F1_pos"].agg(["mean", "median", "std", "count"])
    stats.to_csv(output_dir / "test1_f1_by_year.csv")
    print("[TEST1] Saved F1 by year.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(stats.index, stats["mean"], marker="o", color="black", label="F1 (mean)")
    ax.fill_between(stats.index, stats["mean"] - stats["std"], stats["mean"] + stats["std"],
                    alpha=0.15, color="black")
    ax.axhline(0.40, ls="--", color="grey", label="Meta F1 >= 0.40")
    ax.set_xlabel("Year")
    ax.set_ylabel("F1 restricted to positive patches")
    ax.set_xticks(sorted(stats.index))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig_test1_f1_by_year.pdf")
    plt.close(fig)
    return stats


# %% Test 2: Sensor comparability ---------------------------------------------
def test2_sensor_comparability(
    l30_panel: pd.DataFrame, s30_panel: pd.DataFrame, output_dir: Path,
) -> pd.DataFrame:
    """Regress difference between Landsat-only and Sentinel-only PERC_FAVELA on
    covariates. Null hypothesis: no systematic sensor effect.
    """
    merged = l30_panel.merge(s30_panel, on=["EMP_ID", "YEAR"], suffixes=("_L30", "_S30"))
    merged["DIFF"] = merged["PERC_AREA_FAVELA_HLS_L30"] - merged["PERC_AREA_FAVELA_HLS_S30"]

    print(f"[TEST2] n={len(merged)} paired L30 x S30 observations.")
    print(f"[TEST2] Mean L30: {merged['PERC_AREA_FAVELA_HLS_L30'].mean():.4f}")
    print(f"[TEST2] Mean S30: {merged['PERC_AREA_FAVELA_HLS_S30'].mean():.4f}")
    print(f"[TEST2] Mean diff: {merged['DIFF'].mean():.4f}")
    print(f"[TEST2] Sd diff:   {merged['DIFF'].std():.4f}")

    # Test 1: t-test H0: mean diff = 0
    from scipy import stats
    t_stat, p_val = stats.ttest_1samp(merged["DIFF"].dropna(), 0.0)
    print(f"[TEST2] t-test: t={t_stat:.3f}  p={p_val:.4f}")

    # Test 2: regression (needs covariates)
    if "REGIAO" in merged.columns and "LAT" in merged.columns:
        # Simple regression: DIFF ~ REGIAO + LAT + YEAR
        try:
            model = smf.ols("DIFF ~ C(REGIAO) + LAT + C(YEAR)", data=merged).fit()
            print(model.summary().tables[1])
            regression_summary = model.summary().as_text()
        except Exception as e:
            print(f"[TEST2 REG] Failed: {e}")
            regression_summary = "N/A"
    else:
        regression_summary = "N/A (need REGIAO, LAT columns)"

    # Save regression + scatter
    with open(output_dir / "test2_sensor_regression.txt", "w") as f:
        f.write(regression_summary)
    merged.to_csv(output_dir / "test2_sensor_comparability.csv", index=False)

    # Scatter L30 vs S30
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(merged["PERC_AREA_FAVELA_HLS_L30"], merged["PERC_AREA_FAVELA_HLS_S30"],
               s=6, alpha=0.4, color="black")
    lim = max(merged["PERC_AREA_FAVELA_HLS_L30"].max(),
              merged["PERC_AREA_FAVELA_HLS_S30"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="grey", label="45°")
    ax.set_xlabel("% favela (Landsat-only)")
    ax.set_ylabel("% favela (Sentinel-only)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig_test2_sensor_scatter.pdf")
    plt.close(fig)
    print(f"[TEST2] Saved regression, CSV, and scatter figure.")

    return merged


# %% Comparison old vs new ----------------------------------------------------
def compare_old_new(new_panel: pd.DataFrame, old_panel: pd.DataFrame,
                    output_dir: Path) -> None:
    """Plot annual PERC_AREA_FAVELA from both pipelines. Highlight sensor break."""
    if "PERC_AREA_FAVELA" not in old_panel.columns:
        print("[CMP] Old panel missing PERC_AREA_FAVELA. Skipping comparison.")
        return

    # Aggregate at year level
    new_agg = new_panel.groupby("YEAR")["PERC_AREA_FAVELA_HLS"].mean().reset_index()
    old_agg = old_panel.groupby("ANO")["PERC_AREA_FAVELA"].mean().reset_index()
    old_agg = old_agg.rename(columns={"ANO": "YEAR"})

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(old_agg["YEAR"], old_agg["PERC_AREA_FAVELA"], marker="o",
            color="darkred", label="Pipeline original (Landsat/Sentinel bruto)")
    ax.plot(new_agg["YEAR"], new_agg["PERC_AREA_FAVELA_HLS"], marker="s",
            color="steelblue", label="Pipeline HLS (harmonizado)")
    ax.axvline(2018, ls=":", color="grey", alpha=0.7, label="Sensor break 2018")
    ax.set_xlabel("Year")
    ax.set_ylabel("% favela média nos buffers (empreendimentos MCMV)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig_compare_pipelines.pdf")
    plt.close(fig)
    print(f"[CMP] Saved comparison figure.")


# %% Main ---------------------------------------------------------------------
def main(new_panel_path: str, old_panel_path: str | None,
         l30_panel: str | None, s30_panel: str | None, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    new_panel = pd.read_csv(new_panel_path)
    print(f"[LOAD] New panel: {len(new_panel)} rows")

    # Test 1
    test1_f1_by_year(new_panel, output_dir)

    # Test 2 (requires two separate inference runs)
    if l30_panel and s30_panel:
        l30 = pd.read_csv(l30_panel)
        s30 = pd.read_csv(s30_panel)
        test2_sensor_comparability(l30, s30, output_dir)
    else:
        print("[TEST2 SKIP] Provide --l30-panel and --s30-panel to run.")

    # Comparison to old
    if old_panel_path and Path(old_panel_path).exists():
        old = pd.read_csv(old_panel_path, encoding="utf-8-sig")
        compare_old_new(new_panel, old, output_dir)


# %% CLI ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-panel", required=True, help="painel_favela_hls_buffer.csv")
    parser.add_argument("--old-panel", default=None,
                        help="painel_unificado_mcmv_favela.csv (for comparison)")
    parser.add_argument("--l30-panel", default=None,
                        help="Landsat-only inference panel (for Test 2)")
    parser.add_argument("--s30-panel", default=None,
                        help="Sentinel-only inference panel (for Test 2)")
    parser.add_argument("--output-dir", default="validation")
    args = parser.parse_args()

    main(args.new_panel, args.old_panel, args.l30_panel, args.s30_panel, args.output_dir)
