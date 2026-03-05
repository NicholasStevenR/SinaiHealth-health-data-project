"""
Clinical Utilization Management & ALC Analytics — Sinai Health Style
Author: Nicholas Steven
Target Role: Decision Support / Clinical Data Analyst — Sinai Health System
Repo: github.com/nicholasstevenr/SinaiHealth-health-data-project

ALC patient identification, root cause attribution, placement delay KM,
functional decline risk model, SPC p-chart monitoring.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

UNITS   = ["Medicine 4A", "Medicine 4B", "Surgery 6A", "Neurology 3B",
           "Bridgepoint CCC", "Bridgepoint Rehab"]
ALC_CODES = {1: "Awaiting LTC", 2: "Awaiting Rehab",
             3: "Awaiting Home Care", 4: "Awaiting Housing", 5: "Personal Choice"}
SUPPRESSION_THRESHOLD = 6
np.random.seed(42)


# ── 1. Simulate ADT + ALC Census ──────────────────────────────────────────────

def simulate_alc_census(n_patients: int = 3200, seed: int = 42) -> pd.DataFrame:
    """Simulate 26-week inpatient census with ALC flags."""
    rng = np.random.default_rng(seed)
    # Total bed-days per week across all units
    weeks       = np.arange(1, 27)
    total_bdays = rng.integers(800, 950, len(weeks))  # ~850/week

    # ALC rate improving after week 13 (intervention)
    alc_rate_base = rng.uniform(0.16, 0.21, 13)
    alc_rate_post = rng.uniform(0.12, 0.16, 13)
    alc_rate      = np.concatenate([alc_rate_base, alc_rate_post])
    alc_bdays     = (total_bdays * alc_rate).astype(int)

    census = pd.DataFrame({
        "week":           weeks,
        "total_bed_days": total_bdays,
        "alc_bed_days":   alc_bdays,
        "alc_rate":       alc_rate,
    })

    # Patient-level ALC detail
    pat_rng = np.random.default_rng(99)
    n_alc   = int(alc_bdays.sum() / 6)  # ~6 days per patient episode
    alc_reason    = pat_rng.choice([1,2,3,4,5], n_alc, p=[0.54,0.22,0.16,0.05,0.03])
    alc_days      = pat_rng.exponential(7, n_alc).clip(1, 60).astype(int)
    chess_score   = pat_rng.integers(0, 6, n_alc)
    adl_change    = -pat_rng.exponential(0.3, n_alc) * (alc_days / 14)
    unit          = pat_rng.choice(UNITS, n_alc)

    patients = pd.DataFrame({
        "pat_id":      [f"ALC{i:06d}" for i in range(n_alc)],
        "unit":        unit,
        "alc_reason":  alc_reason,
        "alc_reason_label": [ALC_CODES[r] for r in alc_reason],
        "alc_days":    alc_days,
        "chess_score": chess_score,
        "adl_change":  adl_change.round(1),
        "escalation_flag": (alc_days > 21).astype(int),
    })
    print(f"\n── ALC Census Summary ──")
    print(f"  Mean ALC rate (pre):  {alc_rate_base.mean()*100:.1f}%")
    print(f"  Mean ALC rate (post): {alc_rate_post.mean()*100:.1f}%")
    print(f"  ALC patient episodes: {n_alc:,}")
    print(f"  Escalation (>21d):    {patients['escalation_flag'].sum():,} "
          f"({patients['escalation_flag'].mean()*100:.1f}%)")
    return census, patients


# ── 2. Root Cause Attribution ──────────────────────────────────────────────────

def root_cause_analysis(patients: pd.DataFrame) -> pd.DataFrame:
    """ALC reason code distribution by unit."""
    grp = patients.groupby(["unit","alc_reason_label"]).agg(
        n         = ("pat_id", "count"),
        mean_days = ("alc_days", "mean")
    ).reset_index()
    grp.loc[grp["n"] < SUPPRESSION_THRESHOLD, "mean_days"] = np.nan
    pivot = grp.pivot_table(index="unit", columns="alc_reason_label", values="n", fill_value=0)
    print("\n── ALC Root Cause by Unit ──")
    print(pivot.to_string())
    return grp


# ── 3. SPC p-chart ────────────────────────────────────────────────────────────

def alc_spc_pchart(census: pd.DataFrame) -> pd.DataFrame:
    """Weekly ALC rate SPC p-chart with UCL/LCL."""
    p_bar = census["alc_bed_days"].sum() / census["total_bed_days"].sum()
    n     = census["total_bed_days"]
    census = census.copy()
    census["cl"]  = p_bar
    census["ucl"] = (p_bar + 3 * np.sqrt(p_bar * (1 - p_bar) / n)).clip(0, 1)
    census["lcl"] = (p_bar - 3 * np.sqrt(p_bar * (1 - p_bar) / n)).clip(0, 1)
    census["signal"] = (census["alc_rate"] > census["ucl"]) | \
                        (census["alc_rate"] < census["lcl"])
    signals = census[census["signal"]]
    print(f"\n── ALC SPC p-Chart ──")
    print(f"  CL (overall ALC rate): {p_bar*100:.1f}%")
    print(f"  UCL (avg):             {census['ucl'].mean()*100:.1f}%")
    print(f"  Signals detected:      {len(signals)} weeks")
    return census


# ── 4. Placement Delay Kaplan-Meier ───────────────────────────────────────────

def placement_delay_km(patients: pd.DataFrame) -> pd.DataFrame:
    """Manual weighted KM for ALC days by placement type."""
    t_grid  = np.arange(0, 61)
    records = []
    for reason_code, label in [(1, "Awaiting LTC"), (2, "Awaiting Rehab"),
                                (3, "Awaiting Home Care")]:
        sub = patients[patients["alc_reason"] == reason_code]
        if len(sub) < SUPPRESSION_THRESHOLD:
            continue
        t = sub["alc_days"].values
        S = 1.0
        for ti in t_grid:
            at_risk = (t >= ti).sum()
            events  = ((t >= ti) & (t <= ti + 1)).sum()
            if at_risk > 0:
                S *= (1 - events / at_risk)
            records.append({"placement_type": label, "day": ti, "pct_not_placed": S * 100})
    km_df = pd.DataFrame(records)
    print("\n── Placement Delay KM (% still awaiting placement) ──")
    for pt in ["Awaiting LTC", "Awaiting Rehab", "Awaiting Home Care"]:
        row = km_df[(km_df["placement_type"] == pt) & (km_df["day"] == 28)]
        if len(row):
            print(f"  {pt}: {row['pct_not_placed'].values[0]:.1f}% still waiting at day 28")
    return km_df


# ── 5. Functional Decline Risk Model ──────────────────────────────────────────

def functional_decline_model(patients: pd.DataFrame) -> dict:
    """Logistic regression: predictors of >21-day ALC stay."""
    from statsmodels.formula.api import logit
    df = patients.copy()
    df["long_alc"] = (df["alc_days"] > 21).astype(int)
    model = logit("long_alc ~ chess_score + alc_reason", data=df).fit(disp=0)
    aor   = np.exp(model.params)
    ci    = np.exp(model.conf_int())
    print("\n── Functional Decline / Long ALC Risk (Logistic Regression) ──")
    print(f"  CHESS ≥3 aOR: {aor['chess_score']:.2f} "
          f"({ci.loc['chess_score',0]:.2f}–{ci.loc['chess_score',1]:.2f})")
    print(f"  ALC reason aOR: {aor['alc_reason']:.2f}")
    return {"model": model, "aor": aor}


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    census, patients = simulate_alc_census()
    root_cause_analysis(patients)
    spc = alc_spc_pchart(census)
    km  = placement_delay_km(patients)
    functional_decline_model(patients)
