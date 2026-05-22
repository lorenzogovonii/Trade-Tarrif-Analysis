**Live app:** https://trade-policy-and-tariffs.streamlit.app/
# Trade Policy & Tariffs: Econometric Analysis

Interactive Streamlit app that fetches World Bank data and estimates the effect of tariff rates on trade openness using OLS with country and year fixed effects.

Inspired by Handley & Limão (2017).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud (free)

1. Create a public GitHub repo and push `app.py`, `requirements.txt`, and this README.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repo, set the main file to `app.py`, and click **Deploy**.
4. You'll get a public URL like `https://your-app-name.streamlit.app`.

## Data

All data is fetched live from the [World Bank Open Data API](https://data.worldbank.org/):

- `NE.TRD.GNFS.ZS` — Trade (% of GDP)
- `TM.TAX.MRCH.WM.AR.ZS` — Tariff rate, applied, weighted mean, all products
- `NY.GDP.PCAP.KD` — GDP per capita (constant 2015 USD)
- `SP.POP.TOTL` — Population, total

## Method

Two specifications are estimated:

**Model 1 — Pooled OLS:**

```
log(trade_openness) = β₀ + β₁·log(tariff + 1) + β₂·log(gdppc) + β₃·log(pop) + ε
```

**Model 2 — Two-way fixed effects:**

Same as Model 1, plus country (`C(iso3)`) and year (`C(year)`) dummies.

Standard errors are heteroskedasticity-robust (HC3).
