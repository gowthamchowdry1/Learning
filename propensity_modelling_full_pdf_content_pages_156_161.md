# Propensity Modelling — Architecture, Pipeline & Tuned Models

*Source: Pages 156–158*

## Business Scenario & Pipeline Architecture

* **Reference Article:** `https://medium.com/artefact-engineering-and-data-science/scoring-customer-propensity-using-machine-learning-models-on-google-analytics-data-ba1126469c1f`
* **The Scenario:**
  * **Target Location:** Chicago Hotel & Convention Center (A flagship property of a major hotel group).
  * **The Goal:** Predict Acme Corp's probability of booking their upcoming Q3 corporate retreat at the Chicago property within the next 30 days, allowing the sales team to prioritize high-value leads.

### Customer Base Pipeline Steps

| Step | Stage Name | Description |
| :--- | :--- | :--- |
| **1a** | `Source_data_prep` — Customer Base creation | Pull full customer data (e.g., Jan 2025 – Dec 2025) to generate the initial list of Unique Customer Identifiers (`UCID`s) for the needed timeframe (mostly one year). Update this window quarterly. |
| **1b** | `Source_data_prep` — Minitable creation | Across a continuous 3-year lookback period (e.g., Jan 2023 – Dec 2025), qualify customers if they either logged at least one activity or enrolled in the program during that 12-month period to get the perspective. |
| **1c** | `Source_data_prep` — Perspective calculation | Attach the latest activity date (`MAX(Activity_Date)`) to each qualified `UCID` to serve as the baseline timestamp for feature engineering and modeling for non-eventers. |
| **2** | `Datareporting` | Numerical and categorical statistical analysis. |
| **3** | `Datacleaning` | Perform validation checks on inclusion logic and run data quality audits to fix duplicate `UCID`s, missing values, and date anomalies before feeding data into the model pipeline. |

### Classification Model Accelerator Pipeline Steps

| Step | Stage Name | Description |
| :--- | :--- | :--- |
| **1a** | `Sampling_data_prep` — Eventer / Non-Eventer | Ingest the `UCID`s and perspective dates from the customer pipeline, then define the binary classification target (`1` for Eventers, `0` for Non-Eventers) based upon the model use case. |
| **1b** | `Sampling_data_prep` — Bucket creation | Select 10–15 primary features and apply `NTILE(4)` feature-wise for eventers and Zero bucket for non-eventers to create bucket values, combining them into a stratum ID for each `UCID`. |
| **2** | `Multistage_stratified_sampling` | Create a **6M training dataset** consisting of **20% eventers** and **80% non-eventers**. First, include every available eventer, then stratified random sampling selects enough non-eventers to fill out the remaining 80%. |
| **3** | `Feature_engineering` | Generate new predictive variables (features with activity before perspective) and remove redundant, highly correlated attributes to streamline the feature set. |
| **4** | `Feature_reduction` | To remove redundant, highly correlated attributes to streamline the feature set. |
| **5** | `Feature_selection` | Extract feature importance rankings using LightGBM, Random Forest, and XGBoost, selecting the top 30 features from each algorithm. |
| **6** | `Model Training & Iterative Benchmarking` | Train a baseline RF, LGBM, XGB model and check if the top 2 deciles achieve $\ge 75\%$ cumulative event capture rate; if not, re-tune feature sets for superior yield. |
| **7** | `Out-of-Time (OOT) Validation` | Validate the best-performing model candidate on a 1-month Out-of-Time (OOT) holdout dataset to ensure initial generalization. |
| **8** | `Stability Auditing` | Evaluate performance consistency across other months within the quarter; verify the cumulative event yield in the top 10 million volume. |

---

## End-to-End Propensity Modeling Workflow (9-Stage Overview)

1. **Data Acquisition & Target Definition:**
   * Raw feature segments: App, Demography, Email, Member, Points, Product, Promotion, Stay, Accrual, Customer Tier.
   * Target variable: `Eventer = 1`, `Non-Eventer = 0`.
2. **Stratified Sampling:**
   * Stratified across geography and stay buckets.
   * Non-Eventer preprocessing: feature bucketing + concatenation, nulls defaulted to `0`, outliers capped at `0.995` quantile.
   * **Why Stratified Random Sampling:** Probability sampling method where a population is divided into smaller, mutually exclusive, homogeneous subgroups (strata) based on shared characteristics (age, income, purchase history) before drawing a random sample from each subgroup:
     * Prevents Missing Small or Niche Segments
     * Reduces Sampling Error and Bias
     * Ensures Fair Representation
     * Improves Subgroup Analysis
   * **6M records** sampled with **20:80 Eventer : Non-Eventer** ratio.
3. **Feature Engineering & Controls:**
   * 700 behavioral features generated.
   * Automated fallback logic for missing values.
   * Pre-processing: drop non-numerical columns, correct data types, remove unresolved nulls.
4. **Feature Selection & Reduction Funnel:**
   * **Prioritized Trio for Capture Rate:**
     1. Intercorrelation filtering (remove redundant features, $r > 0.6$).
     2. Mean Absolute Difference (MAD) filtering (drop features with poor spread).
     3. Algorithmic selectors (Lasso, RF, XGB, DT) to confirm predictive importance.
   * **Supporting Filters:** Variance thresholding, target correlation, parametric testing.
   * **Final Output:** Top 30 features retained.
5. **Model Training & Validation (Tuned Hyperparameters):**
   * **`RandomForestClassifier` Parameters:**
     * `criterion='gini'` $\rightarrow$ Splits chosen based on Gini impurity (class purity).
     * `max_depth=8` $\rightarrow$ Limits tree depth to prevent overfitting.
     * `min_samples_leaf=6` $\rightarrow$ Minimum samples required at a leaf node ensures stability.
     * `min_samples_split=9` $\rightarrow$ Minimum samples required to split a node.
     * `n_estimators=230` $\rightarrow$ Number of trees in the forest (start around 100–500; higher numbers increase computation time).
     * `class_weight='balanced_subsample'` $\rightarrow$ Adjusts weights to handle class imbalance.
     * `n_jobs=-1` $\rightarrow$ Uses all CPU cores for parallel training.
     * `random_state=7155` $\rightarrow$ Ensures reproducibility.
   * **`XGBClassifier` Parameters:**
     * `booster='gbtree'` $\rightarrow$ Gradient boosted decision trees.
     * `colsample_bytree=0.7` $\rightarrow$ Uses 70% of features per tree for diversity.
     * `max_depth=5` $\rightarrow$ Shallow trees to avoid overfitting.
     * `learning_rate=0.3` $\rightarrow$ Step size shrinkage for boosting.
     * `min_child_weight=3` $\rightarrow$ Minimum sum of instance weight in a child node.
     * `n_estimators=25` $\rightarrow$ Number of boosting rounds.
     * `subsample=0.9` $\rightarrow$ Uses 90% of training data per iteration.
     * `scale_pos_weight=45.3` $\rightarrow$ Balances Eventer vs. Non-Eventer classes.
     * `reg_alpha=0.4`, `reg_lambda=0.0005` $\rightarrow$ L1 and L2 regularization.
     * `objective='binary:logistic'` $\rightarrow$ Logistic regression for binary classification.
     * `importance_type='gain'` $\rightarrow$ Feature importance measured by predictive gain.
     * `random_state=916` $\rightarrow$ Reproducibility.
   * **`LGBMClassifier` Parameters:**
     * `boosting_type='gbdt'` $\rightarrow$ Gradient boosting decision trees.
     * `objective='binary'` $\rightarrow$ Binary classification.
     * `metric='recall'` $\rightarrow$ Optimizes recall (eventer capture).
     * `num_leaves=35` $\rightarrow$ Maximum leaves per tree.
     * `max_depth=7` $\rightarrow$ Tree depth limit.
     * `learning_rate=0.1` $\rightarrow$ Step size shrinkage.
     * `n_estimators=100` $\rightarrow$ Number of boosting iterations.
     * `bagging_fraction=0.8`, `feature_fraction=0.8` $\rightarrow$ Random subsampling of rows and features.
     * `min_data_in_leaf=20` $\rightarrow$ Minimum samples per leaf.
     * `max_bin=400` $\rightarrow$ Max bins for discretizing continuous features.
     * `reg_alpha=0.1`, `reg_lambda=0.1` $\rightarrow$ Regularization to prevent overfitting.
     * `random_state=10` $\rightarrow$ Reproducibility.
6. **Evaluation Metrics:**
   * **Main Metric:** Capture Rate (In-sample & OOT).
   * **Secondary Metrics:** Accuracy, Precision, Recall, F1 (diagnostics only).
   * **Feature Importance & Permutation Importance:** Identify top drivers and validate stability.
   * **Avg Value of Variables Across Deciles (OOT Validation):** Shows behavioral differences for Eventers across deciles (e.g., higher avg nights stayed and folio spend in top deciles).
   * **Portfolio:** 30+ models built, majority achieving **$>80\%$ capture rate in top 2 deciles**.
7. **Marketing Execution:**
   * Propensity scoring (`0–100%`).
   * Decile segmentation (10 equal groups).
   * Target Decile 1 & 2 $\rightarrow$ capture **70–80% of Eventers** while cutting costs **~80%**.
   * **Miline (Gain/Lift) summary** demonstrates ROI impact.
8. **Campaign Personalization:**
   * Feature averages tracked in top deciles (OOT validation).
   * SHAP analysis for explainable AI insights.
   * Personalized offers based on drivers (location, spend, loyalty tier).
9. **Production Deliverables:**
   * **Core artifacts:** Model pickle (`.pkl`), JSON configs.
   * **Statistical records:** ROC curve, correlation matrix, feature importance plots, permutation importance charts.
   * **Business deliverables:** Capture rate in top 2 deciles, decile summary tables, Miline (Gain/Lift) summaries, Avg variable values across deciles (OOT), SHAP interpretability plots.

---

# Propensity Modelling — End-to-End Workflow (India Stay Use Case) & Metrics

*Source: Pages 160–161*

## Pipeline Flow Diagram

```
Data -> Sampling -> Features -> Selection -> Models -> Evaluation -> Insights -> Execution -> Deliverables
```

## Step-by-Step End-to-End Propensity Model Workflow (India Stay Use Case)

* **Step 1: Source Data Creation**
  * Collect raw features $\rightarrow$ App, Customer, Email, Member, Points, Product, Promotion, Stay, Accrual, CustomerTier + CustomerID.
  * Define Target ($Y$) $\rightarrow$ `Eventer = 1` if likely to stay in India in next 30 days, else `Non-Eventer = 0`.
* **Step 2: Eventer vs. Non-Eventer Split**
  * Eventers $\rightarrow$ Keep all records.
  * Non-Eventers $\rightarrow$ Very large $\rightarrow$ need sampling.
* **Step 3: Multi-Stage Stratified Sampling (Non-Eventers Only)**
  * Bucket by key features (e.g., nights stayed, points earned, income).
  * Stratified sampling within buckets $\rightarrow$ preserve distribution.
  * Target `~4.8M Non-Eventers` $\rightarrow$ Concatenate Eventers + sampled Non-Eventers $\rightarrow$ Training Table (`6M` total at `20:80`).
* **Step 4: Feature Engineering**
  * Derived features $\rightarrow$ ratios, aggregates, interactions.
  * Null handling $\rightarrow$ default to `0`.
  * Outlier capping $\rightarrow$ `0.995` quantile.
  * Encode categorical variables.
* **Step 5: Feature Reduction & Selection**
  * Variance thresholding $\rightarrow$ drop low-variance features.
  * Intercorrelation filtering $\rightarrow$ remove redundant features ($r > 0.6$).
  * Mean Absolute Difference (MAD) filtering.
  * Algorithmic selectors (Lasso, RF, XGB, DT) $\rightarrow$ Final **Top 30 features** retained.
* **Step 6: Model Training & Hyperparameter Tuning**
  * Train multiple models:
    * `RandomForestClassifier` (balanced subsample, `depth=8`, `230` trees)
    * `XGBClassifier` (`depth=5`, `learning_rate=0.3`, `subsample=0.9`, `scale_pos_weight` tuned)
    * `LGBMClassifier` (`num_leaves=35`, `depth=7`, `n_estimators=100`, `recall` metric)
  * Hyperparameter tuning $\rightarrow$ grid/random search $\rightarrow$ Train on sampled dataset, validate on OOT.
* **Step 7: Evaluation**
  * **Main metric:** Capture Rate (In-sample & OOT).
  * **Supporting outputs:**
    * ROC curve (AUC)
    * Correlation matrix
    * Feature importance (RF, XGB, LGBM)
    * Permutation importance
    * Decile summary (Eventer concentration)
    * Capture rate in top 2 deciles
    * Miline (Gain/Lift) summary
    * Avg variable values across deciles (OOT validation, `Target=1`)
* **Step 8: SHAP Feature Insights**
  * Global insights $\rightarrow$ summary plots (top drivers).
  * Local insights $\rightarrow$ force plots (individual customers).
  * Decile-wise SHAP $\rightarrow$ compare drivers in top vs. bottom deciles.
* **Step 9: Marketing Execution**
  * Propensity scoring (`0–100%`).
  * Decile segmentation (10 equal groups).
  * Target Decile 1 & 2 $\rightarrow$ capture **70–80% of Eventers**, cut costs **~80%**.
  * Campaign personalization $\rightarrow$ SHAP + avg values in top deciles.
* **Step 10: Deliverables**
  * **Technical artifacts:** model pickle files, JSON configs.
  * **Statistical outputs:** ROC, correlation, importance plots, permutation charts.
  * **Business deliverables:** capture rate, decile tables, Miline summaries, avg values, SHAP plots.

## Classification Evaluation Metrics Reference

* **Precision:** Measures the proportion of true positives among all predicted positives ($\frac{TP}{TP + FP}$). Particularly important when false positives are costly, such as marking important emails as spam.
* **Recall (Sensitivity):** Indicates the proportion of actual positives that the model successfully identifies ($\frac{TP}{TP + FN}$). Crucial when false negatives are costly, like missing a cancer diagnosis.
* **F1 Score:** The harmonic mean of Precision and Recall, balancing both metrics ($2 \times \frac{P \times R}{P + R}$). Ideal for imbalanced datasets where accuracy can be misleading.
* **Cohen's Kappa:** Measures the agreement between model predictions and actual outcomes, correcting for chance agreement. Ranges from `-1` (total disagreement) to `1` (perfect agreement), offering a more robust measure than accuracy by accounting for random chance.
* **PR Curve (Precision-Recall Curve):** Plots Precision against Recall across different thresholds, showcasing performance on the positive class and proving excellent for imbalanced data.
* **AUC-ROC (Area Under the Receiver Operating Characteristic Curve):** Plots True Positive Rate against False Positive Rate at various thresholds, measuring the overall ability to distinguish classes, useful for balanced datasets.

## Decile Output Table Columns

| Column Name | Description |
| :--- | :--- |
| `Decile` | Decile rank bucket (1 to 10) |
| `min_prob` | Minimum predicted propensity probability in the decile |
| `max_prob` | Maximum predicted propensity probability in the decile |
| `stddev_prob` | Standard deviation of predicted probabilities in the decile |
| `mean_prob` | Average predicted propensity probability in the decile |
| `Events` | Count of positive targets (`Target = 1`) in the decile |
| `Nonevents` | Count of negative targets (`Target = 0`) in the decile |
| `Customers` | Total customers in the decile (`Events + Nonevents`) |
| `event_rate` | Proportion of eventers within the decile (`Events / Customers`) |
| `nonevent_rate` | Proportion of non-eventers within the decile (`Nonevents / Customers`) |
| `cum_eventrate` | Cumulative capture rate of total eventers up to this decile |
| `cum_noneventrate` | Cumulative rate of total non-eventers up to this decile |
| `KS` | Kolmogorov-Smirnov statistic (`cum_eventrate - cum_noneventrate`) |

---

# Propensity Modelling — Complete Python Implementation (India Stay Use Case)

*Source: Pages 158–160*

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Lasso
from sklearn.metrics import roc_curve, auc
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# 1. Source Data Creation (India stay use case)
np.random.seed(42)
n_samples = 100000
customer_ids = [f"CUST_{i+1:06d}" for i in range(n_samples)]
data = {
    "customer_id": customer_ids,
    "app_logins": np.random.poisson(lam=5, size=n_samples),
    "app_click_rate": np.random.uniform(0, 1, n_samples),
    "age": np.random.randint(18, 70, n_samples),
    "income": np.random.normal(50000, 15000, n_samples),
    "email_opens": np.random.poisson(lam=3, size=n_samples),
    "email_clicks": np.random.poisson(lam=1, size=n_samples),
    "membership_years": np.random.randint(0, 15, n_samples),
    "membership_tier": np.random.choice(["Silver", "Gold", "Platinum"], size=n_samples, p=[0.6, 0.3, 0.1]),
    "points_earned": np.random.randint(0, 5000, n_samples),
    "points_redeemed": np.random.randint(0, 3000, n_samples),
    "products_viewed": np.random.randint(0, 50, n_samples),
    "products_purchased": np.random.randint(0, 10, n_samples),
    "promo_received": np.random.randint(0, 5, n_samples),
    "promo_redeemed": np.random.randint(0, 3, n_samples),
    "nights_stayed": np.random.randint(0, 20, n_samples),
    "avg_spend_per_stay": np.random.normal(200, 50, n_samples),
    "stay_country": np.random.choice(["India", "US", "UK", "Singapore"], size=n_samples, p=[0.4, 0.3, 0.2, 0.1]),
    "accrual_rate": np.random.uniform(0.1, 1.0, n_samples),
    "customer_tier": np.random.choice([1, 2, 3], size=n_samples, p=[0.6, 0.3, 0.1])
}
df = pd.DataFrame(data)

# Target: propensity to stay in India in next 30 days
df['target'] = (
    ((df['stay_country'] == "India").astype(int)) +
    (df['app_logins'] > 7).astype(int) +
    (df['promo_redeemed'] > 1).astype(int)
)
df['target'] = (df['target'] >= 2).astype(int)
print("Target distribution:\n", df['target'].value_counts(normalize=True))

# 2. Eventer vs Non-Eventer Split
eventers = df[df['target'] == 1]
noneventers = df[df['target'] == 0].copy()

# 3. Feature Bucketing Sampling for Non-Eventers
noneventers['stay_bucket'] = pd.cut(
    noneventers['nights_stayed'],
    bins=[-1, 2, 5, 10, 20],
    labels=['0-2', '3-5', '6-10', '11-20']
)
sampled_noneventers = noneventers.groupby('stay_bucket', group_keys=False).apply(
    lambda x: x.sample(frac=0.2, random_state=42)
)

# Concatenate Eventers + Sampled Non-Eventers
train_df = pd.concat([eventers, sampled_noneventers], axis=0).reset_index(drop=True)
X = train_df.drop(['target', 'customer_id', 'stay_bucket'], axis=1, errors='ignore')
y = train_df['target']

# 4. Feature Engineering
X['points_ratio'] = X['points_redeemed'] / (X['points_earned'] + 1)
X = pd.get_dummies(X, columns=['membership_tier', 'stay_country'], drop_first=True)

# 5. Feature Reduction & Selection
selector = VarianceThreshold(threshold=0.01)
X_sel = selector.fit_transform(X)
selected_features = X.columns[selector.get_support()]

lasso = Lasso(alpha=0.001, random_state=42)
lasso.fit(X_sel, y)
lasso_selected = np.where(lasso.coef_ != 0)[0]
selected_features = selected_features[lasso_selected]
X_sel = pd.DataFrame(X_sel[:, lasso_selected], columns=selected_features)

# 6. Scale Features & Stratified Split
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sel)

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
for train_idx, test_idx in sss.split(X_scaled, y):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 7. Train RF, XGBoost & LightGBM
rf_model = RandomForestClassifier(
    criterion='gini', max_depth=8, min_samples_leaf=6, min_samples_split=9,
    n_estimators=230, class_weight='balanced_subsample', n_jobs=-1, random_state=7155
)
xgb_model = XGBClassifier(
    booster='gbtree', colsample_bytree=0.7, max_depth=5, learning_rate=0.3,
    min_child_weight=3, n_estimators=25, subsample=0.9, scale_pos_weight=45.3,
    reg_alpha=0.4, reg_lambda=0.0005, objective='binary:logistic',
    importance_type='gain', random_state=916, use_label_encoder=False, eval_metric='logloss'
)
lgbm_model = LGBMClassifier(
    boosting_type='gbdt', objective='binary', metric='recall', num_leaves=35,
    max_depth=7, learning_rate=0.1, n_estimators=100, bagging_fraction=0.8,
    feature_fraction=0.8, min_data_in_leaf=20, max_bin=400,
    reg_alpha=0.1, reg_lambda=0.1, random_state=10
)

rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)
lgbm_model.fit(X_train, y_train)

# 8. ROC Curve
y_score = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"RandomForest (AUC={roc_auc:.2f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# 9. Decile Summary & Capture Rate
def decile_summary(model, X, y):
    scores = model.predict_proba(X)[:, 1]
    df_scores = pd.DataFrame({"score": scores, "target": y})
    df_scores['decile'] = pd.qcut(df_scores['score'], 10, labels=False, duplicates='drop')
    summary = df_scores.groupby('decile').agg(
        events=('target', 'sum'),
        customers=('target', 'count')
    )
    summary['event_rate'] = summary['events'] / summary['customers']
    summary['cum_eventrate'] = summary['events'].cumsum() / summary['events'].sum()
    return summary.sort_index(ascending=False)

decile_rf = decile_summary(rf_model, X_test, y_test)
print("Decile Summary (RandomForest):\n", decile_rf)
top2_capture = decile_rf.head(2)['events'].sum() / decile_rf['events'].sum()
print(f"Capture Rate in Top 2 Deciles: {top2_capture:.2%}")

# 10. Miline (Gain/Lift) Summary
def miline_summary(model, X, y):
    scores = model.predict_proba(X)[:, 1]
    df_scores = pd.DataFrame({"score": scores, "target": y})
    df_scores = df_scores.sort_values("score", ascending=False).reset_index(drop=True)
    df_scores['cum_events'] = df_scores['target'].cumsum()
    df_scores['cum_eventrate'] = df_scores['cum_events'] / df_scores['target'].sum()
    df_scores['customers'] = df_scores.index + 1
    df_scores['million_customers'] = df_scores['customers'] / 1e6
    return df_scores[['million_customers', 'cum_events', 'cum_eventrate']].head(20)

miline_rf = miline_summary(rf_model, X_test, y_test)
print("Miline Summary (RandomForest):\n", miline_rf)

# 11. SHAP Feature Insights
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values[1], X_test, feature_names=selected_features)
shap.summary_plot(shap_values[1], X_test, feature_names=selected_features, plot_type="bar")

sample_idx = 0
shap.initjs()
shap.force_plot(
    explainer.expected_value[1],
    shap_values[1][sample_idx, :],
    pd.DataFrame(X_test, columns=selected_features).iloc[sample_idx, :]
)
```