# MMM — Concepts, Algorithms, Framework Comparison & 5-Phase Pipeline

*Source: Pages 162–163*

* **Reference Guide:** `https://eliya.io/blog/mmm-software/pymc-marketing-bayesian-mmm-guide`

## Why Bayesian Regression Excels for Correlated Marketing Channels

Marketing channels are frequently scaled up or down at the exact same time (like running Meta and Google ads together during holiday sales), causing their data to become highly correlated (**multicollinearity**).

| Algorithm Family | How It Handles Correlated Channels | Real-World Failure or Business Risk |
| :--- | :--- | :--- |
| **Standard Linear & Polynomial Regression** | Enters a mathematical tug-of-war between overlapping channels | Breaks math: yields impossible negative or massive positive ROAS values; polynomial terms add squared/cubed data creating extreme, unpredictable curves that destroy business logic |
| **Ridge & Lasso Regression (Regularization)** | Ridge shrinks coefficients together; Lasso picks one dominant channel and deletes the other entirely | Lacks business logic: both rely strictly on historical spending data and cannot integrate outside knowledge to split overlapping credit |
| **Decision Trees & Boosting (XGBoost)** | Sequentially favors whichever channel looks slightly "cleaner" in the data split | Picks arbitrary favorites: virtually ignores the "twin" channel, giving excellent sales predictions but distorted feature importance metrics |
| **Random Forests** | Randomly selects channels across thousands of individual trees | Splits credit blindly (~50/50) based purely on mathematical randomness, ignoring real-world performance differences |
| **Bayesian Regression** | Accepts that columns are correlated, but uses outside knowledge to intelligently distribute credit | **The Superior Choice:** Uses **Priors** as a logical referee, injecting real-world business constraints and past experimental data (like a geo-lift test) directly into the math |

### Five Core Outputs of a Finished MMM

1. **Contribution by channel:** How much of total sales each channel drove, separated from the baseline driven by trend, seasonality, and holidays.
2. **Return by channel:** Revenue returned per dollar spent in each channel over the model period.
3. **Response curves (Saturation):** How returns change as spend rises, including the point where the next dollar starts buying less (diminishing marginal returns).
4. **Carryover (Adstock):** How long a channel keeps working after the ad runs—an effect that tapers off slowly over time instead of stopping when the flight ends.
5. **Budget scenarios:** What the model predicts would happen if you moved money from one channel to another, or added to the total.

### Media Mix Modelling vs. Multi-Touch Attribution vs. Incrementality Testing

| Criteria | Media Mix Modelling (MMM) | Multi-Touch Attribution (MTA) | Incrementality Testing |
| :--- | :--- | :--- | :--- |
| **Question it answers** | How should budget split across channels? | Which touches sat on the path to each conversion? | Did this campaign cause visits that wouldn't have happened anyway? |
| **Data it uses** | Aggregated spend, impressions, and sales over time, plus outside factors | User- or device-level touchpoint and conversion data | Results from an exposed group compared with a held-out control group |
| **Level of detail** | Channel, sometimes tactic or region | Campaign, audience, placement, creative | Whatever you test—one channel, campaign, or tactic at a time |
| **Channels covered** | All, including offline, CTV, audio, and DOOH | Trackable touches only | Any channel you can withhold from a control group |
| **Speed** | Slow, most teams refresh quarterly or less often | Fast, daily or near real time | Weeks per test |
| **Shows cause?** | Estimates it, based on model assumptions | No, shows association | Yes, when the test is designed well |
| **User-level data needed** | None | Yes | None for geo tests (platform tests use platform's own data) |
| **Best for** | Annual and quarterly budget allocation | In-flight optimization | Settling disputes and calibrating the other two |
| **Biggest weakness** | Needs historical variation and can't see below channel level | Over-credits touches near the sale and misses untracked channels | Gives up some reach during the test and answers one question at a time |

## 5-Phase PyMC-Marketing Implementation Breakdown

| Phase | Step | Pipeline Action | PyMC / Python Details | Technical & Mathematical Need | Business & Strategic Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1: Data Prep** | **1a** | Source Data Ingestion | Ingest `raw_df`, compute $\text{ADR} = \frac{\text{transient\_revenue}}{\text{transient\_brn}}$, set $y = \text{transient\_brn}$ | Converts currency revenue into physical unit demand (booked rooms) so pricing fluctuations (ADR) don't skew volume modeling | Prevents confusing rate hikes with actual marketing performance; isolates true demand generation |
| **1: Data Prep** | **1b** | Zero-Activity Filtering | Drop non-active channels (e.g., Enterprise-Display) with zero spend and zero impressions | Eliminates zero-variance matrices that cause collinearity, matrix non-invertibility, and MCMC sampling stalls | Improves model stability, speeds up convergence, and avoids estimating unidentifiable parameters |
| **1: Data Prep** | **1c** | Temporal & Feature Prep | Create linear `trend` feature (`range(n)`), structure time indices, align macro controls | Establishes a deterministic time baseline to account for organic business trajectory | Prevents paid channels from taking false credit for underlying corporate expansion or organic growth |
| **1: Data Prep** | **1d** | STL Seasonal Decomposition | Apply 52-week STL decomposition per brand; z-score standardize seasonality output | Removes recurring yearly cyclicality (e.g., summer holiday travel spikes) directly from target $y$ | Guarantees seasonal demand surges are not incorrectly attributed to concurrent marketing campaigns |
| **2: Custom Priors** | **2a** | Spend-Share Priors | Compute historical channel spend shares to construct channel-specific `prior_sigma` | Larger budget channels receive wider prior variance allocations | Keeps media coefficients ($\beta$) statistically grounded and proportional to channel investment magnitude |
| **2: Custom Priors** | **2b** | Logistic Saturation Setup | Configure `LogisticSaturation` with custom `alpha`/`beta` arrays & `Gamma`/`HalfNormal` priors | Models non-linear diminishing returns using S-curves | Identifies channel saturation limits to tell budget managers when throwing more money stops working |
| **2: Custom Priors** | **2c** | Geometric Adstock Setup | Define `GeometricAdstock(l_max=10)` with channel-specific `Beta(alpha, beta)` priors | Accounts for multi-week memory/carryover effect where ads seen this week drive future bookings | Reveals true lag effects, preventing high-funnel awareness channels from appearing unprofitable in week 1 |
| **2: Custom Priors** | **2d** | Model Prior Config | Set `Normal(0.55, 0.05)` baseline intercept and `TruncatedNormal` non-negative likelihood bounds | Bounds statistical space to prevent impossible outputs (e.g., negative room bookings) | Enforces logical business realities and prevents model instability in out-of-sample edge cases |
| **3: Model Arch** | **3a** | MMM Class Initialization | Instantiate `MMM` with target/channel max-scaling and hierarchical `dims=("brand",)` | Allows parameter sharing across brands (pooling) so smaller brands borrow statistical strength | Drastically improves parameter accuracy for low-volume or newer hotel brands with limited history |
| **3: Model Arch** | **3b** | Custom Mu Effect | Subclass `MuEffect` to build `PositiveControlEffect` with `HalfNormal` on `rooms_available` | Enforces a strict positive coefficient constraint: selling capacity can only add or hold baseline sales | Ensures operational physical constraints (available room inventory) align with modeled sales potential |
| **3: Model Arch** | **3c** | Linear Trend Effect | Add `LinearTrend` with 5 changepoints and a sparse `Laplace` prior (`delta`) via `LinearTrendEffect` | Flexibly captures macro structural shifts (e.g., post-COVID recovery, downturns) at discrete intervals | Protects media channels from absorbing exogenous structural economic gains or macro declines |
| **3: Model Arch** | **3d** | Model Graph & Prior Check | Compile PyMC graph, render DAGs via `graphviz`, run `sample_prior_predictive` | Audits prior distributions before seeing data to ensure prior assumptions don't restrict posterior space | Validates structural soundness early, avoiding wasted model fitting on flawed configurations |
| **4: Training** | **4a** | Fast NUTS Sampling | Run `mmm.fit()` using Rust-compiled `nutpie` sampler with 4 chains and 2,000 draws | Replaces standard Python NUTS sampling with compiled C++/Rust execution to accelerate MCMC | Reduces model fitting execution time from hours to minutes, enabling rapid iteration |
| **4: Training** | **4b** | Trace & Convergence Audit | Compute ArviZ `r_hat` metrics (`az.summary`) and plot MCMC chain trajectories (`plot_trace`) | Checks whether MCMC chains mixed properly and reached global stationary distribution without divergences | Guarantees model insights are mathematically reliable and not artifacts of non-convergence |
| **4: Training** | **4c** | Posterior Predictive Fit | Execute `sample_posterior_predictive()` to simulate out-of-sample prediction bounds | Checks if posterior parameters accurately regenerate historical target distributions across time | Provides statistical confidence intervals (50% and 94% HDI) around room night forecasts | 
| **4: Training** | **4d** | Contribution Decomposition | Isolate media, control, intercept, and mu-effect posterior means back to original scales | Deconstructs total sales into exact unit volume generated by baseline drivers vs. marketing channels | Answers the core executive question: "How many room nights did Meta, Google Search, and TV generate?" | 
| **4: Training** | **4e** | Model Metrics Audit | Calculate MAPE, $R^2$, and Adjusted $R^2$ per brand and across weekly enterprise totals | Measures statistical error and variance explained to assess predictive fit and accuracy | Provides leadership with explicit accuracy scores (e.g., $R^2 > 0.85$, MAPE $< 5\%$) | 
| **5: Output** | **5a** | Domain Lift Adjustments | Run `adjust_channel_contribution` to rebalance historical channel lift against `trend` | Integrates real-world geo-lift / incrementality test results directly into Bayesian model contributions | Calibrates observational MMM estimates with experimental ground-truth data | 
| **5: Output** | **5b** | Brand & Enterprise ROI | Multiply incremental room nights by `ADR`, divide by channel spend to derive ROI | Translates unit room night contributions into dollar revenue and compares against actual channel costs | Identifies true $\text{ROI} = \text{Revenue} / \text{Cost}$ to optimize spend allocation across brands | 
| **5: Output** | **5c** | Reverse Adstock Analysis | Compute `reverse_adstock_channel` to quantify direct vs. carried-over adstock across quarters | Calculates exact quarterly carryover percentages ("pullback weights") across 9-week lagging horizons | Shows how marketing dollars spent in Q4 drive bookings in Q1, solving cross-quarter attribution | 
| **5: Output** | **5d** | Master Data Assembly | Combine impressions, spend, contributions, and target into long-format `df_master_output` | Formats all raw data, model outputs, and calculated weights into a unified structure | Feeds enterprise dashboards (PowerBI/Tableau) and Redshift for automated executive reporting |

# MMM — Complete PyMC-Marketing Python Pipeline Code

*Source: Pages 163–184*

```python
import warnings
import os
import datetime
import time
import openpyxl
import arviz as az
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.xtensor as xt
import seaborn as sns
import awswrangler as wr
import psycopg2
from typing import Any
from dotenv import load_dotenv
from graphviz import Digraph
from statsmodels.tsa.seasonal import STL
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.additive_effect import LinearTrendEffect, MuEffect
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.multidimensional import MMM, MultiDimensionalBudgetOptimizerWrapper
from pymc_marketing.mmm.transformers import geometric_adstock, logistic_saturation
from pymc_marketing.prior import Prior

warnings.filterwarnings("ignore", category=UserWarning)
az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [12, 7]
plt.rcParams["figure.dpi"] = 100

seed: int = sum(map(ord, "mmm_multidimensional"))
rng: np.random.Generator = np.random.default_rng(seed=seed)

# =====================================================================
# PHASE 1: DATA INGESTION, HOLIDAYS, EVENTS, MACRO CONTROLS & STL
# =====================================================================
raw_df = pd.read_csv('s3://cde-pci-train/citizen_data/transient/advanced_analytics/MMM/APACx/Model_Data/Final_Datasets/Australia.csv')
raw_df = raw_df.drop(columns=['Unnamed: 0'])
raw_df["ADR"] = raw_df["transient_revenue"].div(raw_df["transient_brn"].replace(0, np.nan))
raw_df = raw_df.drop(columns=['brand', 'bkg_channel']).rename(columns={'brand_chnl': 'brand'})
raw_df_main = raw_df.copy()

# Holiday Variables (-1, 0, +1 week windows)
holiday_df = pd.read_excel('s3://cde-pci-train/citizen_data/transient/advanced_analytics/MMM/APAC-x/Model_Data/Final_Datasets/APACx Holidays UPDATED.xlsx')
holiday_df = holiday_df[holiday_df['Source Market'] == 'Australia'].drop(columns=['Unnamed: 4'], errors='ignore').copy()
parsed_holiday_date = pd.to_datetime(holiday_df['Holiday Date'], errors='coerce')
given_week_ending = pd.to_datetime(holiday_df['Week Ending (Sunday)'], errors='coerce')

def to_stay_week_start(date_series):
    offset_days = (date_series.dt.weekday + 1) % 7
    return date_series - pd.to_timedelta(offset_days, unit='D')

holiday_df['holiday_week_start'] = to_stay_week_start(parsed_holiday_date).where(parsed_holiday_date.notna(), given_week_ending)
holiday_df = holiday_df.dropna(subset=['holiday_week_start']).copy()
holiday_df['holiday_col'] = (
    'holiday_' + holiday_df['Holiday'].str.lower().str.replace(r'[^a-z0-9]+', '_', regex=True).str.strip('_')
)

windows = []
for offset in [-1, 0, 1]:
    tmp = holiday_df[['Source Market', 'holiday_col', 'holiday_week_start']].copy()
    tmp['flagged_week_start'] = tmp['holiday_week_start'] + pd.Timedelta(weeks=offset)
    windows.append(tmp)

holiday_windows = pd.concat(windows, ignore_index=True).rename(columns={'Source Market': 'Source Country'})
holiday_windows['flag'] = 1
holiday_flags = (
    holiday_windows
    .drop_duplicates(subset=['Source Country', 'flagged_week_start', 'holiday_col'])
    .pivot(index=['Source Country', 'flagged_week_start'], columns='holiday_col', values='flag')
    .fillna(0).astype(int).reset_index()
)

raw_df_main['Week_Start'] = pd.to_datetime(raw_df_main['Week_Start'])
raw_df_main = raw_df_main.merge(
    holiday_flags, left_on=['Source Country', 'Week_Start'], right_on=['Source Country', 'flagged_week_start'], how='left'
)
holiday_cols = [c for c in holiday_flags.columns if c.startswith('holiday_')]
raw_df_main[holiday_cols] = raw_df_main[holiday_cols].fillna(0).astype(int)
raw_df_main = raw_df_main.drop(columns=['flagged_week_start'])

# Drop zero-activity channels
reference_brand = raw_df_main['brand'].unique()[0]
ref_data = raw_df_main[raw_df_main['brand'] == reference_brand]
all_channels = [col for col in raw_df_main.columns if col.endswith('_Impressions')]
channel_totals = pd.DataFrame({
    'channel': all_channels,
    'total_impressions': [ref_data[c].sum() for c in all_channels],
    'total_spend': [ref_data[c.replace('_Impressions', '_Spend')].sum() for c in all_channels],
})
zero_channels = channel_totals.loc[
    (channel_totals['total_spend'] == 0) & (channel_totals['total_impressions'] == 0), 'channel'
].tolist()
zero_spend_cols = [c.replace('_Impressions', '_Spend') for c in zero_channels]
raw_df_main = raw_df_main.drop(columns=zero_channels + zero_spend_cols)

# Major Events (> 7% enterprise BRN spike validation)
events_df = pd.read_excel("Macros/APACx Events 2024 - 2026.xlsm")
events_df = events_df[events_df['Market'] == 'Australia'].copy()
drop_keywords = ['holiday', 'school', 'summer', 'winter']
events_df = events_df[~events_df['Event'].str.lower().str.contains('|'.join(drop_keywords))]
events_df['Event Start (Week Ending Sunday)'] = pd.to_datetime(events_df['Event Start (Week Ending Sunday)'])
events_df['Event End (Week Ending Sunday)'] = pd.to_datetime(events_df['Event End (Week Ending Sunday)'])

enterprise_y = raw_df_main.groupby('Week_Start', as_index=False)['transient_brn'].sum().sort_values('Week_Start')
enterprise_y['pct_change'] = enterprise_y['transient_brn'].pct_change()
new_event_columns = []

for event_name, group in events_df.groupby('Event'):
    col_name = f"event_{event_name.replace(' ', '_')}"
    event_validated = False
    for _, row in group.iterrows():
        in_range_mask = (enterprise_y['Week_Start'] >= row['Event Start (Week Ending Sunday)']) & \
                        (enterprise_y['Week_Start'] <= row['Event End (Week Ending Sunday)'])
        if (enterprise_y.loc[in_range_mask, 'pct_change'] > 0.07).any():
            event_validated = True
            break
    if event_validated:
        flag = pd.Series(False, index=enterprise_y.index)
        for _, row in group.iterrows():
            flag_start = row['Event Start (Week Ending Sunday)'] - pd.Timedelta(weeks=1)
            flag_end = row['Event End (Week Ending Sunday)'] + pd.Timedelta(weeks=1)
            flag |= (enterprise_y['Week_Start'] >= flag_start) & (enterprise_y['Week_Start'] <= flag_end)
        flag_df = pd.DataFrame({'Week_Start': enterprise_y['Week_Start'], col_name: flag.astype(int)})
        raw_df_main = raw_df_main.drop(columns=[col_name], errors='ignore').merge(flag_df, on='Week_Start', how='left')
        new_event_columns.append(col_name)

# Air Traffic & Exchange Rate Macro Merges
air_raw = pd.read_excel("Macros/Australia-Aviation-Airport Traffic Data-March 2026.xlsx", sheet_name="Airport Passengers", skiprows=6)
air_raw.columns = [
    "AIRPORT", "Year", "Month", "Dom_Inbound", "Dom_Outbound", "Dom_Total",
    "Intl_Inbound", "Intl_Outbound", "Intl_Total", "Total_Inbound", "Total_Outbound", "Air_Traffic"
] + list(air_raw.columns[12:])
air_national = air_raw[air_raw["AIRPORT"] == "All Australian Airports"][["Year", "Month", "Air_Traffic"]].dropna(subset=["Year", "Month"]).copy()
air_national["date"] = pd.to_datetime(dict(year=air_national["Year"].astype(int), month=air_national["Month"].astype(int), day=1))
air_national["year_month"] = air_national["date"].dt.to_period("M")

weeks = pd.date_range(start="2023-12-31", end="2026-03-29", freq="7D")
weekly_air = pd.DataFrame({"Week_Start": weeks})
weekly_air["year_month"] = weekly_air["Week_Start"].dt.to_period("M")
weekly_air = weekly_air.merge(air_national[["year_month", "Air_Traffic"]], on="year_month", how="left").drop(columns="year_month")
raw_df_main = raw_df_main.merge(weekly_air, on="Week_Start", how="left")

wb = openpyxl.load_workbook("Macros/Exchange Rate.xlsx", data_only=True, read_only=True)
ws = wb["Sheet1"]
rows = list(ws.iter_rows(values_only=True))
header = rows[0]
target = next(r for r in rows[1:] if r[1] == "AUS.XDC_USD.PA_RT.M")
month_cols = [(i, h) for i, h in enumerate(header) if isinstance(h, str) and len(h) == 8 and h[4:6] == "-M"]
fx_rows = [(pd.Timestamp(year=int(h[:4]), month=int(h[6:8]), day=1), float(target[i])) for i, h in month_cols if target[i] is not None]
fx = pd.DataFrame(fx_rows, columns=["date", "AUD_USD"]).sort_values("date")
fx["year_month"] = fx["date"].dt.to_period("M")
weekly_fx = pd.DataFrame({"Week_Start": weeks})
weekly_fx["year_month"] = weekly_fx["Week_Start"].dt.to_period("M")
weekly_fx = weekly_fx.merge(fx[["year_month", "AUD_USD"]], on="year_month", how="left").drop(columns="year_month")
raw_df_main = raw_df_main.merge(weekly_fx, on="Week_Start", how="left")

# Trend, Target & 52-Week STL Seasonality
raw_df_main['trend'] = range(raw_df_main.shape[0])
raw_df_main["y"] = raw_df_main['transient_brn']

control_columns = [
    'Consumer spending, real, US$ - Housing electricity, gas and other fuels', 'comp_pi', 'category_demand',
    'holiday_australia_day', 'holiday_christmas', 'holiday_new_year', 'holiday_winter_school_holidays_start',
    'trend', 'ADR', 'event_AFL_Season', 'event_Australian_Open', 'event_NRL_Season', 'event_Ski_Season'
]
channel_columns = [col for col in raw_df_main.columns if col.endswith('_Impressions')]
cost_columns = [col for col in raw_df_main.columns if col.endswith('_Spend')]
sales_col = "y"

data_df = raw_df_main[["Week_Start", "brand", sales_col, *channel_columns, *control_columns, *cost_columns]].copy()
data_df["date"] = pd.to_datetime(data_df["Week_Start"])
date_column = "date"

seasonal_rows = []
for brand in data_df['brand'].unique():
    brand_series = data_df[data_df['brand'] == brand].sort_values('date').set_index('date')['y'].asfreq('W-SUN')
    stl_result = STL(brand_series, period=52, robust=True).fit()
    temp = stl_result.seasonal.reset_index()
    temp.columns = ['date', 'seasonality']
    temp['brand'] = brand
    temp['seasonality'] = (temp['seasonality'] - temp['seasonality'].mean()) / temp['seasonality'].std()
    seasonal_rows.append(temp)

seasonality_df = pd.concat(seasonal_rows, ignore_index=True)
data_df = data_df.merge(seasonality_df, on=['date', 'brand'], how='left')
control_columns.append('seasonality')
data_df = data_df[(data_df['date'] >= '2023-12-31') & (data_df['date'] <= '2026-03-29')]
data_df['Year'] = data_df['date'].dt.year

X_train = data_df.drop(columns=['y'])
y_train = data_df[sales_col]

# =====================================================================
# PHASE 2 & 3: CUSTOM PRIORS, SATURATION, ADSTOCK & HIERARCHICAL MMM
# =====================================================================
entrp_pri = {
    'AdHoc-Display_Impressions': 0.01343114095140198,
    'AdHoc-Native_Impressions': 0.00048188704129699557,
    'AdHoc-Social_Impressions': 0.013501692774773857,
    'AdHoc-YouTube_Impressions': 0.0030627192174200115,
    'Amplify Marketing Program-Destination Ads_Impressions': 0.005096213299659371,
    'Amplify Marketing Program-Display_Impressions': 0.010270490681329264,
    'Amplify Marketing Program-Search_Impressions': 0.05960280773925183,
    'Amplify Marketing Program-Social_Impressions': 0.01484032990086959,
    'Destination Marketing-Display_Impressions': 0.0845882147182681,
    'Destination Marketing-Social_Impressions': 0.07017133557345223,
    'Hotel Openings-Hotel Openings_Impressions': 0.023488347286201038 * 0.2,
    'Performance_Marketing-Display_Impressions': 0.003329258190434172 * 0.25,
    'Performance_Marketing-Metasearch_Impressions': 0.10052757507006416 * 0.2,
    'Performance_Marketing-Search_Impressions': 0.5885336940326575 * 10,
    'Performance_Marketing-Social_Impressions': 0.009074293522919769 * 0.2,
}
prior_sigma = np.array([entrp_pri[c] for c in channel_columns])

saturation_params = {c: {'alpha': 2.0, 'beta': (3.0 if 'Metasearch' in c or 'Performance_Marketing-Search' in c else 1.0)} for c in channel_columns}
alpha = np.array([saturation_params[c]['alpha'] for c in channel_columns])
beta = np.array([saturation_params[c]['beta'] for c in channel_columns])

saturation = LogisticSaturation(
    priors={
        "beta": Prior("HalfNormal", sigma=prior_sigma, dims="channel"),
        "lam": Prior("Gamma", alpha=alpha, beta=beta, dims="channel"),
    }
)

adstock = GeometricAdstock(
    priors={"alpha": Prior("Beta", alpha=[2.0] * len(channel_columns), beta=[3.0] * len(channel_columns), dims="channel")},
    l_max=10
)

model_config = {
    "intercept": Prior("Normal", mu=0.55, sigma=0.05, dims="brand"),
    "gamma_control": Prior("Normal", mu=0, sigma=0.05, dims="control"),
    "likelihood": Prior("TruncatedNormal", lower=0, sigma=Prior("HalfNormal", sigma=1.5, dims="brand"), dims=("date", "brand")),
}

class PositiveControlEffect(MuEffect):
    prefix: str
    column: str
    raw_values: Any

    def to_dict(self) -> dict[str, Any]:
        return {"prefix": self.prefix, "column": self.column}

    def _build_array(self, mmm):
        wide = self.raw_values.pivot(index="date", columns="brand", values=self.column)
        wide = wide / wide.std()
        wide = wide.reindex(index=pd.to_datetime(mmm.model.coords["date"]))
        wide = wide.reindex(columns=mmm.model.coords["brand"])
        return wide.to_numpy()

    def create_data(self, mmm):
        pmd.Data(f"{self.prefix}_x", self._build_array(mmm), dims=("date", *mmm.dims))

    def create_effect(self, mmm):
        x = mmm.model[f"{self.prefix}_x"]
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=0.04, dims=mmm.dims)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", x * beta)

    def set_data(self, mmm, model, X):
        pm.set_data({f"{self.prefix}_x": self._build_array(mmm)}, model=model)

rooms_available_effect = PositiveControlEffect(
    prefix="rooms_avail",
    column="rooms_available",
    raw_values=raw_df_main[["Week_Start", "brand", "rooms_available"]].rename(columns={"Week_Start": "date"}).assign(date=lambda d: pd.to_datetime(d["date"])),
)

mmm = MMM(
    date_column=date_column,
    target_column=sales_col,
    channel_columns=channel_columns,
    control_columns=control_columns,
    dims=("brand",),
    scaling={"channel": {"method": "max", "dims": ()}, "target": {"method": "max", "dims": ()}},
    adstock=adstock,
    saturation=saturation,
    model_config=model_config,
)
mmm.add_mu_effect(rooms_available_effect)

linear_trend = LinearTrend(
    priors={"delta": Prior("Laplace", mu=0, b=Prior("HalfNormal", sigma=0.2, dims="brand"), dims=("changepoint", "brand"))},
    n_changepoints=5,
    include_intercept=False,
    dims=("brand",),
)
mmm.mu_effects.append(LinearTrendEffect(trend=linear_trend, prefix="trend"))
mmm.build_model(X=X_train, y=y_train)
mmm.add_original_scale_contribution_variable(
    var=["channel_contribution", "control_contribution", "intercept_contribution", "rooms_avail_effect_contribution"]
)

# =====================================================================
# PHASE 4 & 5: NUTPIE SAMPLING, DECOMPOSITION, ROI & REVERSE ADSTOCK
# =====================================================================
prior_predictive = mmm.sample_prior_predictive(X=X_train, y=y_train, samples=2_000)
mmm.fit(X=X_train, y=y_train, chains=4, draws=2_000, target_accept=0.85, nuts_sampler="nutpie", random_seed=rng, progressbar=False)
mmm.sample_posterior_predictive(X=X_train, extend_idata=True, combined=True, random_seed=rng)

print("Divergences:", mmm.idata.sample_stats.diverging.sum().item())
scalers = mmm.get_scales_as_xarray()

# Domain Lift Adjustments
def adjust_channel_contribution(df, year, boost_amounts, data_df, donor_channel='trend'):
    df = df.copy()
    for channel, boost_pp in boost_amounts.items():
        for brand in data_df['brand'].unique():
            y_brand_year = data_df.loc[(data_df['date'].dt.year == year) & (data_df['brand'] == brand), 'y'].sum()
            boost_amount = (boost_pp / 100) * y_brand_year
            is_channel = (df['channel'] == channel) & (df['year'] == year) & (df['brand'] == brand)
            is_donor = (df['channel'] == donor_channel) & (df['year'] == year) & (df['brand'] == brand)
            df.loc[is_channel, 'incremental_brn'] += boost_amount / is_channel.sum()
            df.loc[is_donor, 'incremental_brn'] -= boost_amount / is_donor.sum()
    return df

# Evaluation Metrics (MAPE, R2, Adjusted R2)
def calculate_mape(actual, predicted):
    actual, predicted = np.array(actual), np.array(predicted)
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

def calculate_r2(actual, predicted):
    actual, predicted = np.array(actual), np.array(predicted)
    return 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2)

def calculate_adj_r2(actual, predicted, n_predictors):
    r2 = calculate_r2(actual, predicted)
    n = len(actual)
    return 1 - (1 - r2) * (n - 1) / (n - n_predictors - 1)

# Reverse Adstock Calculation (9-week quarterly pullback weights)
def reverse_adstock_channel(ads_df, channel, adstock_alpha_summary, quarter_start_dates, reverse_max_lag=8, calc_lag=10):
    alpha_val = float(adstock_alpha_summary.loc[f"adstock_alpha[{channel}]", "mean"])
    df = ads_df.copy()
    df["Week_Start"] = pd.to_datetime(df["Week_Start"])
    df = df.sort_values("Week_Start").reset_index(drop=True)
    df["Impressions"] = df[channel]
    df["Model Adstock"] = df[channel.replace("_Impressions", "_adstock")]
    df["Direct+Adstock"] = df["Model Adstock"]
    df["Direct"] = df["Impressions"] * (1 - alpha_val)
    df["Adstock"] = df["Direct+Adstock"] - df["Direct"]

    for start_date in quarter_start_dates:
        matching_rows = df.index[df["Week_Start"] == start_date]
        if len(matching_rows) == 0:
            continue
        start_idx = matching_rows[0]
        df.loc[start_idx, "Adstock"] = df.loc[start_idx, "Direct+Adstock"] - df.loc[start_idx, "Direct"]
        for n in range(1, reverse_max_lag + 1):
            current_idx = start_idx + n
            if current_idx >= len(df):
                break
            carryover = sum(df.loc[current_idx - lag, "Impressions"] * (alpha_val ** lag) for lag in range(1, n + 1))
            df.loc[current_idx, "Adstock"] = df.loc[current_idx, "Direct+Adstock"] - df.loc[current_idx, "Direct"] - carryover * (1 - alpha_val)

    df["Adstock_Perc"] = (df["Adstock"] / df["Direct+Adstock"]).replace([float("inf"), -float("inf")], 0).fillna(0)
    return df

mmm.save("australia_results.nc")
```

# MMM Acceptance Rubric & Stakeholder Review Framework

*Source: Pages 185–186*

## 1. MMM Acceptance Rubric (Exact Table)

| Section / Category | Component / Metric | Criterion / Value | Sign / Magnitude / Notes |
| :--- | :--- | :--- | :--- |
| **For Overall Model** | **Business Criteria** | | |
| **Business Criteria** | **MAPE (at enterprise level)** | At or below 5% | |
| **Business Criteria** | **R-sq** | 85% or above | |
| **For Overall Model** | **Data Science Criteria** | | |
| **Data Science Criteria** | **Divergence** | 0 | |
| **Data Science Criteria** | **R-hat statistic** | 1 | |
| **Data Science Criteria** | **4 chains, 4 draws (2000 - 4000 samples)** | 8k–16k samples | |
| **Data Science Criteria** | **`target_accept`** | 0.8 or more | |
| **For Individual Components** | **Marketing contribution %** | Contextual (look at A:S ratio or Advertising to Market Size ratio) | |
| **For Individual Components** | **Base Factor Contribution %** | | |
| **Source of business change** | **Supply** | | Positive and no limit |
| **Source of business change** | **Category** | | Positive and no limit |
| **Source of business change** | **ADR** | | Negative (ideally under 20%) |
| **Source of business change** | **External Macro indicators** | | Under 20% (Direction should make sense on how that factor impacts BRN) |
| **Source of business change** | **Trend** | | Sign could be either, magnitude under 20% |
| **Source of business change** | **Seasonality** | | Sign could be either, magnitude under 20% |
| **Source of business change** | **Baseline (intercept)** | | Positive and should be the largest contributor |
| **For Individual Components** | **Channel ROI levels** | Usually in the range of `$2 to $20` | |
| **For Individual Components** | **YoY Response vs. CPM Change** | Y-o-Y change should be within `+/- 30%` of response to CPM change (Subtractive difference between Y-o-Y response change to Y-o-Y CPM change) | |

## 2. Executive Framing & Key Slide Areas (From Ben & Abi)

> *"Key questions that remain the same all the time would be related to showing how marketing mix in conjunction with base factors is impacting the business during a given time frame and what that means for the business.*
> *We focus mostly on what did marketing do for the overall business but also the key of MMM is pulling in base factors too and what those components were doing. Key slides or areas we use are:"*

* Base vs. marketing impact
* State of business (trend lines, total business change, by booking channel)
* Source of change
* Contribution YoY pie charts
* Spend by channel, Cost pers by channel
* ROI by tactic
* Response by Tactic
* Views by booking channel (where applicable)
* Views by Brand (where applicable)

## 3. Core Analytical Questions (52-Week YoY Basis)

*All questions are to be answered on a comparable time basis: usually **most recent 52 weeks vs last year 52 weeks**.*

1. How much incremental revenue is driven by market an enterprise level?
2. How much incremental revenue/BRN is driven by a specific brand or brand groupings?
3. How much incremental revenue is driven by individual channels?
4. Why is channel A more effective than channel B? *(Could be diminishing returns, could be CPM or CPC, could be change in customer behavior - the way they consume media, or others?)*
5. Why is channel A's ROI increasing or decreasing over time? What is driving that?
6. What is average ROI vs marginal ROI of the channel? Is avg. ROI high, but the marginal ROI is low? *(Indication of channel satutarion)*
7. Does UF or MF spend influence LF bookings? By how much?
8. Why is a base factor's contribution increasing or decreasing over time ? (Change in market condition? Political environment? Weather condition? Major Events?)

## 4. MMM Output Table Schema Fields (Page 186)

* `country_name`
* `mmm_wave`
* `geo_key`
* `region_key`
* `channel`
* `coefficient_priors`
* `saturatin_alpha` *(saturation_alpha)*
* `saturation_beta`
* `adstock_alpha`
* `adstock_beta`
* `intercept_mu`
* `intercet_sigma` *(intercept_sigma)*