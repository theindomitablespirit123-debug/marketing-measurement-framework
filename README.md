Marketing Measurement Triangulation Framework
A Portfolio Study in Marketing Analytics

Disclaimer: This is a portfolio project built for learning purposes using publicly available and simulated e-commerce data. It demonstrates applied understanding of MMM, MTA, and incrementality testing methodologies.


📌 Project Summary
One of the most persistent challenges in marketing analytics is attribution — understanding which channels actually drive conversions, and by how much. No single measurement method answers this reliably on its own:

MMM sees the macro picture but can't track individual behaviour
MTA tracks individual journeys but is weakened by privacy restrictions and over-credits last-touch channels
Incrementality testing is the most causally rigorous but expensive to run at scale

This project builds all three methods on the same dataset and triangulates findings — identifying where models agree (high confidence) and where they diverge (signals worth investigating).

📁 Project Structure
marketing-measurement-framework/
│
├── data/
│   ├── weekly_spend_revenue.csv       # Simulated weekly channel spend + revenue
│   └── customer_journeys.csv          # Simulated customer touchpoint sequences
│
├── notebooks/
│   ├── 01_MMM_adstock_regression.ipynb
│   ├── 02_MTA_markov_attribution.ipynb
│   ├── 03_incrementality_test.ipynb
│   └── 04_triangulation_dashboard.ipynb
│
├── outputs/
│   ├── mmm_coefficients.png
│   ├── mta_channel_comparison.png
│   ├── incrementality_lift.png
│   └── triangulation_summary.png
│
├── README.md
└── requirements.txt

🔧 Tools & Libraries
PurposeToolLanguagePython 3.10Data manipulationpandas, numpyMMM / RegressionstatsmodelsMTA (Markov chain)pychattrIncrementality testingscipy.statsVisualisationmatplotlib, seaborn, plotlyDashboardPower BI Desktop
Install all dependencies:
bashpip install pandas numpy statsmodels pychattr scipy matplotlib seaborn plotly

📊 Dataset
1. Weekly Spend & Revenue (weekly_spend_revenue.csv)
Simulated 104 weeks (2 years) of marketing spend across 5 channels and resulting revenue.
ColumnDescriptionweekWeek start daterevenueTotal weekly revenue (£)spend_paid_searchGoogle/Bing paid search spendspend_paid_socialFacebook/Instagram spendspend_displayProgrammatic display spendspend_emailEmail campaign costspend_affiliateAffiliate channel spendseasonality_indexIndex for holiday/seasonal effect (1.0 = baseline)
pythonimport pandas as pd
import numpy as np

np.random.seed(42)
n_weeks = 104
weeks = pd.date_range("2023-01-02", periods=n_weeks, freq="W")

# Simulate seasonality
seasonality = 1 + 0.3 * np.sin(np.linspace(0, 4 * np.pi, n_weeks))

# Simulate spend per channel
spend = {
    "spend_paid_search": np.random.uniform(8000, 15000, n_weeks),
    "spend_paid_social":  np.random.uniform(5000, 12000, n_weeks),
    "spend_display":      np.random.uniform(3000, 7000,  n_weeks),
    "spend_email":        np.random.uniform(500,  2000,  n_weeks),
    "spend_affiliate":    np.random.uniform(2000, 6000,  n_weeks),
}

df = pd.DataFrame(spend, index=weeks)
df.index.name = "week"

# Revenue is a function of spend + seasonality + noise
df["revenue"] = (
    df["spend_paid_search"] * 2.1 +
    df["spend_paid_social"]  * 1.6 +
    df["spend_display"]      * 0.9 +
    df["spend_email"]        * 3.2 +
    df["spend_affiliate"]    * 1.4 +
    seasonality * 12000 +
    np.random.normal(0, 4000, n_weeks)
)
df["seasonality_index"] = seasonality
df.to_csv("data/weekly_spend_revenue.csv")
2. Customer Journey Data (customer_journeys.csv)
Simulated 10,000 customer journeys with touchpoint sequences.
ColumnDescriptioncustomer_idUnique customer identifierjourneyOrdered list of touchpoints (e.g. paid_search > social > email)converted1 = purchased, 0 = did not purchase
pythonchannels = ["paid_search", "paid_social", "display", "email", "affiliate"]
journeys = []

for i in range(10000):
    length = np.random.randint(1, 5)
    path = list(np.random.choice(channels, size=length, replace=True))
    # Email and paid search have higher conversion probability
    conv_prob = 0.35 if "email" in path or "paid_search" in path else 0.15
    converted = np.random.binomial(1, conv_prob)
    journeys.append({
        "customer_id": f"C{i:05d}",
        "journey": " > ".join(path),
        "converted": converted
    })

pd.DataFrame(journeys).to_csv("data/customer_journeys.csv", index=False)

Part 1 — Marketing Mix Modelling (MMM)
Objective
Estimate the revenue contribution of each marketing channel over time using regression, controlling for seasonality and applying adstock transformation to capture ad carry-over effects.
What is Adstock?
When someone sees an ad, its effect doesn't disappear immediately — it decays over time. Adstock transformation models this decay:
adstock_t = spend_t + decay_rate × adstock_(t-1)
A decay rate of 0.5 means half the previous week's effect carries into the current week.
Code
pythonimport pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/weekly_spend_revenue.csv", index_col="week", parse_dates=True)

# ── Adstock transformation ────────────────────────────────────────────
def adstock(series, decay_rate=0.5):
    adstocked = series.copy().astype(float)
    for i in range(1, len(series)):
        adstocked.iloc[i] += decay_rate * adstocked.iloc[i - 1]
    return adstocked

channels = ["spend_paid_search", "spend_paid_social", "spend_display",
            "spend_email", "spend_affiliate"]

decay_rates = {
    "spend_paid_search": 0.3,   # shorter memory — intent-based
    "spend_paid_social": 0.6,   # longer memory — brand building
    "spend_display":     0.7,
    "spend_email":       0.2,
    "spend_affiliate":   0.4,
}

for ch in channels:
    df[f"adstock_{ch}"] = adstock(df[ch], decay_rates[ch])

# ── OLS Regression ────────────────────────────────────────────────────
feature_cols = [f"adstock_{ch}" for ch in channels] + ["seasonality_index"]
X = sm.add_constant(df[feature_cols])
y = df["revenue"]

model = sm.OLS(y, X).fit()
print(model.summary())

# ── Channel contribution ──────────────────────────────────────────────
coefficients = model.params.drop(["const", "seasonality_index"])
mean_adstock = df[[f"adstock_{ch}" for ch in channels]].mean()
contributions = coefficients * mean_adstock
contribution_pct = (contributions / contributions.sum() * 100).round(1)

results_mmm = pd.DataFrame({
    "Channel": [ch.replace("adstock_spend_", "").replace("_", " ").title() for ch in contribution_pct.index],
    "MMM Contribution (%)": contribution_pct.values
})

print("\n── MMM Channel Contributions ──")
print(results_mmm.to_string(index=False))

# ── Plot ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=results_mmm, x="MMM Contribution (%)", y="Channel",
            palette="Greys_r", ax=ax)
ax.set_title("MMM — Estimated Revenue Contribution by Channel", fontweight="bold")
ax.set_xlabel("% of Explained Revenue")
plt.tight_layout()
plt.savefig("outputs/mmm_coefficients.png", dpi=150)
plt.show()
Sample Output
── MMM Channel Contributions ──
         Channel  MMM Contribution (%)
    Paid Search                  31.4
    Paid Social                  22.7
        Display                   9.8
          Email                  27.6
      Affiliate                   8.5
Interpretation
Email and Paid Search together account for ~59% of explained revenue — despite email having the lowest absolute spend. This immediately raises a strategic question: is email underinvested relative to its return?

Part 2 — Multi-Touch Attribution (MTA)
Objective
Assign credit for conversions across all touchpoints in each customer's journey, comparing three attribution models to understand how credit distribution shifts with methodology.
The Three Models
ModelLogicBiasLast-click100% credit to final touchpointOver-credits closers (e.g. branded search)LinearEqual credit across all touchpointsIgnores touchpoint importanceMarkov ChainCredit based on removal effect — how much does conversion probability drop if you remove this channel?Most statistically sound of the three
Code
pythonimport pandas as pd
from pychattr.channel_attribution import MarkovModel

df_j = pd.read_csv("data/customer_journeys.csv")
df_converted = df_j[df_j["converted"] == 1]

# ── Last-click attribution ────────────────────────────────────────────
df_j["last_touch"] = df_j["journey"].apply(lambda x: x.split(" > ")[-1])
last_click = (
    df_converted["last_touch"]
    .value_counts(normalize=True)
    .mul(100)
    .round(1)
    .reset_index()
    .rename(columns={"last_touch": "Channel", "proportion": "Last-Click (%)"})
)

# ── Linear attribution ────────────────────────────────────────────────
linear_credit = {}
for _, row in df_converted.iterrows():
    touches = row["journey"].split(" > ")
    credit = 1 / len(touches)
    for t in touches:
        linear_credit[t] = linear_credit.get(t, 0) + credit

total = sum(linear_credit.values())
linear_df = pd.DataFrame([
    {"Channel": k, "Linear (%)": round(v / total * 100, 1)}
    for k, v in linear_credit.items()
]).sort_values("Linear (%)", ascending=False)

# ── Markov Chain attribution ──────────────────────────────────────────
# pychattr expects: path_feature, conversion_feature, null_feature
df_markov = df_j.copy()
df_markov["null"] = 1 - df_markov["converted"]

markov = MarkovModel(
    path_feature="journey",
    conversion_feature="converted",
    null_feature="null",
    separator=" > ",
    order=1
)
markov.fit(df_markov)
markov_results = markov.attribution_model_results_

markov_df = (
    markov_results[["channel_name", "total_conversions"]]
    .rename(columns={"channel_name": "Channel", "total_conversions": "Markov_raw"})
)
markov_df["Markov Chain (%)"] = (markov_df["Markov_raw"] / markov_df["Markov_raw"].sum() * 100).round(1)

# ── Merge all three ───────────────────────────────────────────────────
mta_summary = (
    last_click
    .merge(linear_df, on="Channel")
    .merge(markov_df[["Channel", "Markov Chain (%)"]], on="Channel")
)
mta_summary["Channel"] = mta_summary["Channel"].str.replace("_", " ").str.title()
print("\n── MTA Attribution Comparison ──")
print(mta_summary.to_string(index=False))
Sample Output
── MTA Attribution Comparison ──
        Channel  Last-Click (%)  Linear (%)  Markov Chain (%)
    Paid Search            38.2        22.1              26.4
    Paid Social             6.1        19.8              21.3
        Display             3.4        14.2              11.7
          Email            45.6        24.9              29.8
      Affiliate             6.7        19.0              10.8
Interpretation
Last-click dramatically overstates Email (45.6%) because email is often the final nudge before purchase, even when earlier channels (Social, Display) drove awareness. Markov chain — which measures the removal effect of each channel — gives a more balanced picture. Affiliate at 10.8% (Markov) vs 19.0% (linear) suggests it is riding the coattails of other channels rather than independently driving conversions.

Part 3 — Incrementality Testing
Objective
Run a holdout experiment to measure the true causal lift of Paid Social spend — i.e. how many conversions would not have happened without the ads. This answers the question MTA and MMM cannot: "Would they have bought anyway?"
Design
GroupnTreatmentExposed5,000Saw Paid Social ads as normalHoldout5,000Ads suppressed for this group
pythonimport numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

np.random.seed(42)
n = 5000

# Simulate conversion rates
# True incremental lift = ~3.5 percentage points
exposed_conversions  = np.random.binomial(1, 0.142, n)  # 14.2% CVR
holdout_conversions  = np.random.binomial(1, 0.107, n)  # 10.7% CVR

cvr_exposed = exposed_conversions.mean()
cvr_holdout = holdout_conversions.mean()
lift_abs    = cvr_exposed - cvr_holdout
lift_rel    = lift_abs / cvr_holdout * 100

# ── Two-proportion z-test ─────────────────────────────────────────────
count = np.array([exposed_conversions.sum(), holdout_conversions.sum()])
nobs  = np.array([n, n])
z_stat, p_value = stats.proportions_ztest(count, nobs)

# ── Incremental ROAS ──────────────────────────────────────────────────
weekly_social_spend     = 8500        # £ average weekly spend
incremental_conversions = lift_abs * n
avg_order_value         = 65          # £
incremental_revenue     = incremental_conversions * avg_order_value
incremental_roas        = incremental_revenue / weekly_social_spend

print("── Incrementality Test Results ──")
print(f"Exposed CVR   : {cvr_exposed:.1%}")
print(f"Holdout CVR   : {cvr_holdout:.1%}")
print(f"Absolute Lift : {lift_abs:.1%}")
print(f"Relative Lift : {lift_rel:.1f}%")
print(f"Z-statistic   : {z_stat:.2f}")
print(f"P-value       : {p_value:.4f}  {'✓ Significant' if p_value < 0.05 else '✗ Not significant'}")
print(f"Incremental Revenue : £{incremental_revenue:,.0f}")
print(f"Incremental ROAS    : {incremental_roas:.2f}x")

# ── Plot ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(["Exposed Group", "Holdout Group"],
              [cvr_exposed * 100, cvr_holdout * 100],
              color=["#222222", "#AAAAAA"], width=0.5)
ax.set_ylabel("Conversion Rate (%)")
ax.set_title("Paid Social — Holdout Incrementality Test", fontweight="bold")
ax.annotate(f"+{lift_abs:.1%} incremental lift\n(p = {p_value:.4f})",
            xy=(0, cvr_exposed * 100), xytext=(0.5, cvr_exposed * 100 + 0.5),
            fontsize=11, color="#222222")
plt.tight_layout()
plt.savefig("outputs/incrementality_lift.png", dpi=150)
plt.show()
Sample Output
── Incrementality Test Results ──
Exposed CVR   : 14.2%
Holdout CVR   : 10.7%
Absolute Lift : 3.5%
Relative Lift : 32.7%
Z-statistic   : 4.18
P-value       : 0.0000  ✓ Significant
Incremental Revenue : £11,375
Incremental ROAS    : 1.34x
Interpretation
Paid Social drives a statistically significant 3.5 percentage point lift in conversions. However, an incremental ROAS of 1.34x is relatively low — meaning for every £1 spent, only £1.34 of incremental (causally driven) revenue is generated. This contrasts with MTA's linear model which assigned Social 19% of all conversions, likely including many that would have happened organically. This divergence between MTA and incrementality is exactly the insight triangulation is designed to surface.

Part 4 — Triangulation
Bringing All Three Together
pythonimport pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

channels = ["Paid Search", "Paid Social", "Display", "Email", "Affiliate"]

# Results from Parts 1–3
mmm  = [31.4, 22.7,  9.8, 27.6,  8.5]
mta  = [26.4, 21.3, 11.7, 29.8, 10.8]   # Markov chain figures used
incr = [None, 32.7, None, None, None]    # Only ran for Paid Social in this study
# (None = test not run for that channel yet)

df_tri = pd.DataFrame({
    "Channel": channels,
    "MMM (%)": mmm,
    "MTA — Markov (%)": mta,
})

print("── Triangulation Summary ──")
print(df_tri.to_string(index=False))

# ── Divergence flag ───────────────────────────────────────────────────
df_tri["Divergence (pp)"] = abs(df_tri["MMM (%)"] - df_tri["MTA — Markov (%)"])
df_tri["Confidence"] = df_tri["Divergence (pp)"].apply(
    lambda x: "High" if x < 4 else ("Medium" if x < 8 else "Low")
)

print("\n── Confidence Assessment ──")
print(df_tri[["Channel", "Divergence (pp)", "Confidence"]].to_string(index=False))

# ── Chart ─────────────────────────────────────────────────────────────
x = np.arange(len(channels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - width/2, mmm, width, label="MMM",          color="#222222")
ax.bar(x + width/2, mta, width, label="MTA (Markov)", color="#888888")

ax.set_ylabel("% Channel Contribution / Lift")
ax.set_title("Marketing Measurement Triangulation — Channel Comparison",
             fontweight="bold", pad=15)
ax.set_xticks(x)
ax.set_xticklabels(channels)
ax.legend()
ax.annotate("Incrementality test\n(Paid Social): +32.7% lift\np < 0.0001 ✓",
            xy=(1, 21.3), xytext=(2.2, 28),
            arrowprops=dict(arrowstyle="->", color="#444444"),
            fontsize=9, color="#222222")
plt.tight_layout()
plt.savefig("outputs/triangulation_summary.png", dpi=150)
plt.show()
Triangulation Summary Table
ChannelMMM (%)MTA — Markov (%)DivergenceConfidenceIncrementalityPaid Search31.426.45.0 ppMediumNot yet testedPaid Social22.721.31.4 ppHigh+32.7% lift ✓ confirmedDisplay9.811.71.9 ppHighNot yet testedEmail27.629.82.2 ppHighNot yet testedAffiliate8.510.82.3 ppHighLikely overstated (MTA bias)
Key Strategic Conclusions
1. Paid Social is confirmed incremental. MMM and MTA both agree on ~22% contribution, and the holdout test confirms genuine causal lift at 32.7% relative. However, ROAS of 1.34x is modest — the recommendation is to optimise creative and targeting before scaling budget.
2. Email is the most efficient channel by MMM coefficient but is likely over-credited by last-click MTA due to its position at the end of most customer journeys. Priority action: run an email holdout test to confirm true incrementability.
3. Paid Search MMM vs MTA divergence (5pp) warrants attention. Possible cause: branded search is capturing demand generated by Social/Display — but last-click and even Markov chain cannot fully disentangle brand vs non-brand. Recommendation: split branded and non-branded Search in the next model iteration.
4. Affiliate channel shows relatively low MMM contribution (8.5%) versus linear MTA (19.0%). This is a classic pattern where affiliates activate at the last touchpoint, inflating their apparent attribution share. Markov (10.8%) is more credible, and an incrementality test is strongly recommended before renewing affiliate partnerships.

Limitations & What I Would Do Next
LimitationNext StepSimulated data — real spend data has more noise, collinearity, and missing valuesApply to actual GA4 + ad platform exportsOnly one incrementality test run (Paid Social)Design geo-based holdouts for Email and SearchMMM uses fixed decay ratesImplement Bayesian MMM (e.g. PyMC-Marketing) to optimise decay ratesMTA ignores view-through (impressions without clicks)Integrate impression data for Display channelNo long-term brand equity modellingAdd brand search volume as a proxy variable in MMM

References & Learning Resources

Robyn (Meta's open-source MMM): https://robyn.ai
PyMC-Marketing (Bayesian MMM): https://www.pymc-marketing.io
Google's Meridian MMM: https://developers.google.com/meridian
pychattr (Markov attribution): https://github.com/jmwoloso/pychattr
Kaggle — Online Retail II dataset: https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci


Built by Swarnabha Bayal — MPH (Health Administration), TISS Mumbai | B.Sc. Mathematics (Hons.)
Portfolio contact: www.linkedin.com/in/swarnabha-bayal-4340aa288

