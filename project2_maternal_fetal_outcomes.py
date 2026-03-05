"""
Maternal-Fetal Medicine Outcomes Analytics — Sinai Health / BORN Ontario Style
Author: Nicholas Steven
Target Role: Decision Support / Clinical Data Analyst — Sinai Health System
Repo: github.com/nicholasstevenr/SinaiHealth-health-data-project

Perinatal quality indicators: NTSV C-section rate, early elective delivery,
NICU rate (risk-adjusted), PPH, APGAR. SPC p-chart/u-chart + funnel plot.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SUPPRESSION_THRESHOLD = 6
np.random.seed(42)


# ── 1. Simulate BORN Ontario-Style Perinatal Registry ─────────────────────────

def simulate_perinatal_registry(n: int = 4800, seed: int = 42) -> pd.DataFrame:
    """Simulate 2 years of deliveries at a high-volume academic obstetric centre."""
    rng = np.random.default_rng(seed)
    months = np.repeat(np.arange(1, 25), n // 24)[:n]

    gest_age   = rng.normal(38.8, 2.1, n).clip(24, 42).round(1)
    parity     = rng.choice([0, 1, 2, 3], n, p=[0.42, 0.33, 0.17, 0.08])
    multiple   = rng.random(n) < 0.03
    mat_age    = rng.normal(31.5, 5.2, n).clip(16, 50).round(0).astype(int)
    bw_z       = rng.normal(0, 1, n)  # birth weight z-score

    # Delivery mode (influenced by parity, gestation, multiple)
    c_sect_base_prob = 0.26 - 0.08 * (parity >= 1).astype(float) + 0.15 * multiple
    c_sect_prob      = np.clip(c_sect_base_prob + rng.normal(0, 0.03, n), 0.05, 0.55)
    c_section        = rng.random(n) < c_sect_prob
    primary_csect    = c_section & (parity == 0)

    # NICU admission (term infants only for indicator)
    nicu_base = 0.018 + 0.008 * multiple + 0.004 * (bw_z < -1.5).astype(float)
    nicu      = rng.random(n) < np.clip(nicu_base, 0, 0.15)
    nicu_term = nicu & (gest_age >= 37)

    # Early elective delivery <39 weeks (with slight seasonal pattern)
    seasonal_factor = 1 + 0.3 * np.sin(months / 12 * 2 * np.pi - np.pi)
    early_elec_base = 0.048 * seasonal_factor / seasonal_factor.mean()
    early_elective  = (rng.random(n) < np.clip(early_elec_base, 0.01, 0.12)) & \
                      (gest_age >= 37) & (gest_age < 39)

    # PPH — rising trend in months 10-12
    pph_base = 0.031 + 0.005 * ((months >= 10) & (months <= 12)).astype(float)
    pph       = rng.random(n) < np.clip(pph_base, 0.01, 0.10)

    # APGAR <7 at 5 min
    apgar_low = rng.random(n) < 0.0068

    df = pd.DataFrame({
        "month":          months,
        "gest_age":       gest_age,
        "parity":         parity,
        "multiple":       multiple.astype(int),
        "mat_age":        mat_age,
        "bw_z":           bw_z.round(2),
        "c_section":      c_section.astype(int),
        "primary_csect":  primary_csect.astype(int),
        "nicu":           nicu.astype(int),
        "nicu_term":      nicu_term.astype(int),
        "early_elective": early_elective.astype(int),
        "pph":            pph.astype(int),
        "apgar_low":      apgar_low.astype(int),
    })
    # Robson Group 1 proxy: nulliparous singleton cephalic term
    df["robson1"] = ((df["parity"] == 0) & (df["multiple"] == 0) & (df["gest_age"] >= 37)).astype(int)
    print(f"\n── Perinatal Registry Summary ──")
    print(f"  Total deliveries: {n:,}")
    print(f"  Overall C-section rate: {df['c_section'].mean()*100:.1f}%")
    print(f"  NTSV (Robson 1) C-section rate: "
          f"{df.loc[df['robson1']==1,'primary_csect'].mean()*100:.1f}%")
    print(f"  Early elective rate: {df['early_elective'].mean()*100:.1f}%")
    print(f"  NICU (term) rate per 1,000: {df['nicu_term'].mean()*1000:.1f}")
    print(f"  PPH rate: {df['pph'].mean()*100:.1f}%")
    return df


# ── 2. Monthly Indicator SPC p-chart ─────────────────────────────────────────

def monthly_spc(df: pd.DataFrame, indicator: str, denom: str = None) -> pd.DataFrame:
    """Generic monthly SPC p-chart for a binary indicator."""
    monthly = df.groupby("month").agg(
        n       = (indicator, "count"),
        events  = (indicator, "sum")
    ).reset_index()
    if denom:
        monthly["n"] = df.groupby("month")[denom].sum().values
    monthly["p"]   = monthly["events"] / monthly["n"]
    p_bar          = monthly["events"].sum() / monthly["n"].sum()
    monthly["cl"]  = p_bar
    monthly["ucl"] = (p_bar + 3 * np.sqrt(p_bar * (1 - p_bar) / monthly["n"])).clip(0, 1)
    monthly["lcl"] = (p_bar - 3 * np.sqrt(p_bar * (1 - p_bar) / monthly["n"])).clip(0, 1)
    monthly["signal"] = (monthly["p"] > monthly["ucl"]) | (monthly["p"] < monthly["lcl"])
    signals = monthly[monthly["signal"]]
    print(f"\n── SPC p-chart: {indicator} ──")
    print(f"  CL: {p_bar*100:.2f}%  |  "
          f"UCL: {monthly['ucl'].mean()*100:.2f}%  |  "
          f"Signals: {len(signals)} months")
    return monthly


# ── 3. Risk-Adjusted NICU Rate ────────────────────────────────────────────────

def risk_adjusted_nicu(df: pd.DataFrame) -> dict:
    """Logistic regression for expected NICU rate; O/E ratio."""
    from statsmodels.formula.api import logit
    sub = df[df["gest_age"] >= 37].copy()
    model = logit("nicu_term ~ gest_age + bw_z + multiple + mat_age + parity",
                  data=sub).fit(disp=0)
    sub["expected_nicu"] = model.predict(sub)
    oe_ratio = sub["nicu_term"].sum() / sub["expected_nicu"].sum()
    print(f"\n── Risk-Adjusted NICU Rate (term infants) ──")
    print(f"  Observed NICU: {sub['nicu_term'].sum()} "
          f"({sub['nicu_term'].mean()*1000:.1f}/1,000 births)")
    print(f"  Expected NICU: {sub['expected_nicu'].sum():.1f}")
    print(f"  O/E ratio: {oe_ratio:.2f} "
          f"({'above limit' if oe_ratio > 1.2 else 'within limits'})")
    return {"model": model, "oe_ratio": oe_ratio}


# ── 4. Funnel Plot Data (C-section rate by simulated obstetrician) ────────────

def csect_funnel_data(df: pd.DataFrame, n_obs: int = 20) -> pd.DataFrame:
    """Assign deliveries to simulated obstetricians; compute C-section rate vs. volume."""
    rng = np.random.default_rng(77)
    df  = df.copy()
    df["obstetrician"] = rng.integers(1, n_obs + 1, len(df))
    grp = df.groupby("obstetrician").agg(
        volume  = ("c_section", "count"),
        csects  = ("c_section", "sum")
    ).reset_index()
    grp["csect_rate"] = grp["csects"] / grp["volume"]
    grp.loc[grp["volume"] < SUPPRESSION_THRESHOLD, "csect_rate"] = np.nan

    # Funnel limits
    p_bar = grp["csects"].sum() / grp["volume"].sum()
    grp["funnel_ucl3"] = (p_bar + 3 * np.sqrt(p_bar * (1 - p_bar) / grp["volume"])).clip(0, 1)
    grp["funnel_lcl3"] = (p_bar - 3 * np.sqrt(p_bar * (1 - p_bar) / grp["volume"])).clip(0, 1)
    grp["outlier"]     = (grp["csect_rate"] > grp["funnel_ucl3"]) | \
                          (grp["csect_rate"] < grp["funnel_lcl3"])
    outliers = grp[grp["outlier"] == True]
    print(f"\n── Obstetrician C-Section Rate Funnel Plot ──")
    print(f"  Overall C-section rate: {p_bar*100:.1f}%")
    print(f"  Obstetricians outside 3-sigma: {len(outliers)}")
    return grp


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df  = simulate_perinatal_registry()
    spc = monthly_spc(df, "early_elective")
    monthly_spc(df, "pph")
    r_nicu = risk_adjusted_nicu(df)
    funnel = csect_funnel_data(df)
