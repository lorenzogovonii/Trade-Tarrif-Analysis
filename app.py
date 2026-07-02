"""
Trade Policy & Tariffs: Econometric Analysis (Streamlit App)
=============================================================
Author: Lorenzo Govoni

Interactive web app that fetches real cross-country data from the World Bank API
and estimates the effect of tariff rates on trade openness using OLS regression
with country and year fixed effects.

Inspired by "Policy Uncertainty, Trade, and Welfare: Theory and Evidence for China and the United States" by Handley & Limão (2017). 
"""

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import streamlit as st

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Trade Policy & Tariffs",
    page_icon="📊",
    layout="wide",
)

st.title("Trade Policy & Tariffs: Econometric Analysis")
st.markdown(
    "Estimating the effect of tariff rates on trade openness using cross-country "
    "World Bank data, with country and year fixed effects. "
    "Inspired by Handley & Limão (2017)."
)

# ── SIDEBAR CONTROLS ─────────────────────────────────────────────────────────

st.sidebar.header("Parameters")
year_range = st.sidebar.slider(
    "Year range",
    min_value=1990,
    max_value=2022,
    value=(2000, 2020),
    step=1,
)
start_year, end_year = year_range

run_button = st.sidebar.button("Run analysis", type="primary")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Data source:** [World Bank Open Data](https://data.worldbank.org/)  \n"
    "**Indicators:**  \n"
    "- `NE.TRD.GNFS.ZS` — Trade (% of GDP)  \n"
    "- `TM.TAX.MRCH.WM.AR.ZS` — Tariff rate, applied, weighted mean  \n"
    "- `NY.GDP.PCAP.KD` — GDP per capita (constant 2015 USD)  \n"
    "- `SP.POP.TOTL` — Population, total"
)

# ── DATA FETCHING (CACHED) ───────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def fetch_wb(indicator: str, start: int, end: int) -> pd.DataFrame:
    """Fetch a World Bank indicator for all countries across a date range."""
    url = (
        f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
        f"?date={start}:{end}&format=json&per_page=20000"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    _, data = r.json()
    rows = [
        {
            "country": d["country"]["value"],
            "iso3":    d["countryiso3code"],
            "year":    int(d["date"]),
            "value":   d["value"],
        }
        for d in data
        if d["value"] is not None and d["countryiso3code"]
    ]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def build_panel(start: int, end: int) -> pd.DataFrame:
    """Fetch, merge, clean, and transform the panel."""
    trade   = fetch_wb("NE.TRD.GNFS.ZS",        start, end).rename(columns={"value": "trade_openness"})
    tariffs = fetch_wb("TM.TAX.MRCH.WM.AR.ZS",  start, end).rename(columns={"value": "tariff_rate"})
    gdppc   = fetch_wb("NY.GDP.PCAP.KD",        start, end).rename(columns={"value": "gdppc"})
    pop     = fetch_wb("SP.POP.TOTL",           start, end).rename(columns={"value": "population"})

    df = (
        trade
        .merge(tariffs[["iso3", "year", "tariff_rate"]], on=["iso3", "year"], how="inner")
        .merge(gdppc[["iso3", "year", "gdppc"]],         on=["iso3", "year"], how="inner")
        .merge(pop[["iso3", "year", "population"]],       on=["iso3", "year"], how="inner")
    )

    df["log_gdppc"]  = np.log(df["gdppc"])
    df["log_pop"]    = np.log(df["population"])
    df["log_trade"]  = np.log(df["trade_openness"])
    df["log_tariff"] = np.log(df["tariff_rate"] + 1)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["log_trade", "log_tariff", "log_gdppc", "log_pop"]
    )
    df = df[df["iso3"].str.len() == 3]
    return df


# ── MAIN ─────────────────────────────────────────────────────────────────────

if not run_button:
    st.info("👈 Set your year range in the sidebar and click **Run analysis** to fetch the data and estimate the models.")
    st.stop()

with st.spinner("Fetching data from the World Bank API..."):
    df = build_panel(start_year, end_year)

# Sample summary
c1, c2, c3 = st.columns(3)
c1.metric("Observations", f"{len(df):,}")
c2.metric("Countries",    f"{df['iso3'].nunique()}")
c3.metric("Years",        f"{df['year'].min()}–{df['year'].max()}")

# ── DESCRIPTIVE STATS ────────────────────────────────────────────────────────

st.subheader("Descriptive statistics")
desc = df[["trade_openness", "tariff_rate", "gdppc"]].describe().round(2)
st.dataframe(desc, use_container_width=True)

# ── REGRESSIONS ──────────────────────────────────────────────────────────────

st.subheader("Regression results")

with st.spinner("Estimating models..."):
    m1 = smf.ols(
        "log_trade ~ log_tariff + log_gdppc + log_pop",
        data=df
    ).fit(cov_type="HC3")

    m2 = smf.ols(
        "log_trade ~ log_tariff + log_gdppc + log_pop + C(iso3) + C(year)",
        data=df
    ).fit(cov_type="HC3")


def coef_table(model, keep=("log_tariff", "log_gdppc", "log_pop", "Intercept")):
    rows = []
    for var in keep:
        if var in model.params:
            coef = model.params[var]
            se   = model.bse[var]
            pval = model.pvalues[var]
            stars = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.1 else ""))
            rows.append({
                "Variable":  var,
                "Coef":      round(coef, 3),
                "Std Err":   round(se, 3),
                "p-value":   round(pval, 3),
                "Sig":       stars,
            })
    return pd.DataFrame(rows)


col_a, col_b = st.columns(2)

with col_a:
    st.markdown("**Model 1: Pooled OLS**")
    st.caption(f"R² = {m1.rsquared:.3f}   |   N = {int(m1.nobs):,}")
    st.dataframe(coef_table(m1), use_container_width=True, hide_index=True)

with col_b:
    st.markdown("**Model 2: Country + Year Fixed Effects**")
    st.caption(f"R² = {m2.rsquared:.3f}   |   N = {int(m2.nobs):,}")
    st.dataframe(coef_table(m2), use_container_width=True, hide_index=True)

st.markdown(
    """
    **Interpretation.** The coefficient on `log_tariff` captures the elasticity of trade
    openness with respect to tariff rates. A negative and significant coefficient indicates
    that higher tariffs are associated with lower trade openness, consistent with standard
    trade theory and Handley & Limão (2017). Model 2 adds country and year fixed effects
    to absorb time-invariant country characteristics and global year-specific shocks.

    Significance codes: `***` p<0.01, `**` p<0.05, `*` p<0.1. Standard errors are
    heteroskedasticity-robust (HC3).
    """
)

# ── VISUALIZATION ────────────────────────────────────────────────────────────

st.subheader("Visualization")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Trade Policy & Openness: Cross-Country Evidence", fontsize=13, fontweight="bold")

sns.regplot(
    data=df.sample(min(2000, len(df)), random_state=42),
    x="log_tariff", y="log_trade",
    scatter_kws={"alpha": 0.25, "s": 15, "color": "steelblue"},
    line_kws={"color": "firebrick", "lw": 2},
    ax=axes[0],
)
axes[0].set_xlabel("Log(Tariff Rate + 1)")
axes[0].set_ylabel("Log(Trade Openness, % GDP)")
axes[0].set_title("A. Tariffs vs. Trade Openness (Pooled)")

yearly = df.groupby("year")["tariff_rate"].mean().reset_index()
axes[1].plot(yearly["year"], yearly["tariff_rate"], marker="o", color="steelblue", lw=2)
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Mean Tariff Rate (%)")
axes[1].set_title("B. Global Average Tariff Rate Over Time")
axes[1].grid(alpha=0.3)

plt.tight_layout()
st.pyplot(fig)

# ── DATA & DOWNLOADS ─────────────────────────────────────────────────────────

with st.expander("View merged panel data"):
    st.dataframe(df, use_container_width=True)

st.download_button(
    label="Download dataset (CSV)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name=f"trade_panel_{start_year}_{end_year}.csv",
    mime="text/csv",
)
