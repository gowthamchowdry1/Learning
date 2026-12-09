# ML Models — Linear & Logistic Regression, Statistical Tests & Core Algorithms

*Source: Pages 21–23*

## Loss Function vs. Cost Function
* **Loss Function:** The penalty/error calculated for a single data point.
* **Cost Function:** The average (or aggregate) penalty across the entire dataset.

---

## 1. Linear Regression (Predicting a Continuous Number)

Linear Regression models the linear relationship between input features ($X$) and a continuous output variable ($Y$) by fitting a straight line (or hyperplane) through the data.

* **Intercept (Statistics):** The value of $y$ when all input features ($x$) are zero—geometrically where the regression line crosses the vertical $Y$-axis.
* **Bias (Machine Learning):** An anchoring adjustment allowing predictions to shift up or down so the line is not forced through the origin $(0,0)$.
* **Slope / Coefficients:** The rate of change in $Y$ for a one-unit change in an input feature.
* **Confidence Interval:** A plausible range around an estimate (e.g., 95% confidence interval).

### Core Mechanics
1. **Linear Combination:**
   $$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$
2. **Loss & Cost Functions:** Squared Error (loss function) and **Mean Squared Error (MSE)** (cost function).
3. **OLS Geometric Goal:** Find the line that minimizes MSE.
4. **Gradient Descent:** Computes the gradient of MSE and iteratively adjusts weights and bias downhill until reaching minimum MSE.

### Four Basic Assumptions of Linear Regression
1. **Linearity:** The relationship between $X$ and the mean of $Y$ is linear.
2. **Homoscedasticity:** The variance of residuals is constant across all values of $X$.
3. **Independence:** Observations are independent of each other.
4. **Normality:** For any fixed value of $X$, $Y$ (and the residuals) is normally distributed.

### Hypothesis & Group Comparison Tests
* **T-test:** Checks statistical significance of individual features ($p < 0.05$).
* **F-test & ANOVA (Analysis of Variance):** Checks overall model significance or compares means across 3 or more groups ($p < 0.05$ rejects the null hypothesis that all group means are equal).
  * **Post-Hoc Tests (when ANOVA is significant):**
    * **Tukey's HSD:** Compare every pair of groups (requires equal group sizes).
    * **Bonferroni Correction:** Strict adjustment for a few planned comparisons to prevent false positives.
    * **Dunnett's Test:** Compare every treatment group against a single control group.
    * **Games-Howell:** Use when groups have unequal sample sizes and unequal variances.
* **Chi-Square Test:** Tests dependence between two categorical variables using contingency tables of counts.

---

## 2. Logistic Regression (Predicting a Category)

Used for binary classification ($0$ or $1$) by estimating class probability:
$$\text{Linear Combination} \rightarrow \text{Sigmoid Function} \rightarrow \text{Log Loss} \rightarrow \text{Gradient Descent}$$

* **Linear Combination:** $z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$
* **Sigmoid Function:** Squashes raw scores $z$ into probabilities in $[0, 1]$:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
* **Loss & Cost Functions:** **Binary Cross-Entropy (Log Loss)** penalizes confident wrong predictions heavily; **Maximum Likelihood Estimation (MLE)** minimizes total Log Loss via Gradient Descent.

---

## 3. Decision Trees

An automated flowchart of **Internal Nodes** (feature + threshold tests), **Branches** (outcomes), and **Leaf Nodes** (final predictions). Decision trees are non-sequential (row order does not affect splits) and use top-down greedy recursive partitioning (CART / ID3).

### Classification Split Metrics

| Feature | Gini Impurity | Entropy |
| :--- | :--- | :--- |
| **What it Measures** | Probability of mislabeling a randomly chosen element | Disorder / uncertainty in the node |
| **Range** | $0$ to $0.5$ (binary) | $0$ to $1$ (binary) |
| **Computation** | Fast (squaring probabilities: $1 - \sum p_i^2$) | Slower (logarithms: $-\sum p_i \log_2 p_i$) |
| **Default In** | CART, `scikit-learn` | ID3, C4.5 |
| **Split Style** | Favors isolating large dominant classes | Tends toward more balanced splits |

### Regression Split Metrics & Pruning
* **Variance Reduction / MSE ($L_2$ Loss):** Outputs node mean; sensitive to extreme outliers.
* **Mean Absolute Error / MAE ($L_1$ Loss):** Outputs node median; robust to outliers but slower to compute due to sorting.
* **Pruning Strategies:**
  * **Pre-Pruning:** Early stopping via `max_depth`, `min_samples_leaf`, or `min_impurity_decrease`.
  * **Post-Pruning:** Trims full trees after growth—e.g., **Cost-Complexity Pruning (CCP)** or **XGBoost $\gamma$ pruning**.

---

## 4. Ensemble & Time Series Models

| Concept / Algorithm | Core Mechanism | Best Used For |
| :--- | :--- | :--- |
| **Decision Tree** | Splits data step-by-step using Information Gain / MSE | Simple, highly interpretable rules |
| **Random Forest** | **Bagging:** Parallel independent trees on bootstrap samples + random feature subsets (`sqrt`); aggregates via majority vote / mean; provides Out-of-Bag (OOB) validation | Robust tabular predictions; reduces variance without increasing bias |
| **XGBoost** | **Boosting:** Sequential level-wise trees fit on residuals using 2nd-order gradient/hessian gain, learning rate ($\eta$), L1/L2 penalties, and backward $\gamma$ pruning | Complex tabular datasets needing high accuracy and strict regularization |
| **LightGBM** | **Boosting:** Sequential leaf-wise growth with `max_depth`, **GOSS** (Gradient-based One-Side Sampling), **EFB** (Exclusive Feature Bundling), and histogram binning | Very large datasets requiring high speed and accuracy |
| **Prophet** | Additive curve-fitting decomposition: $\hat{y}(t) = g(t) + s(t) + h(t) + \epsilon_t$ (trend changepoints + Fourier seasonality + holidays) | Business forecasting with missing dates, trend shifts, and holiday spikes |
| **SARIMAX** | Statistical time series $(p,d,q)(P,D,Q)_s$ combining AR, Differencing, MA, seasonal lags, and exogenous regressors ($X$) | Stationary/structured series needing statistical intervals and short-term autocorrelation |
| **Truncated SVD** | Low-rank matrix factorization $A_{m \times n} \approx U_{m \times k}\Sigma_{k \times k}V^T_{k \times n}$ keeping top $k$ singular values | Dimensionality reduction, sparse matrices, latent trend extraction |
| **K-Means** | Unsupervised centroid clustering minimizing within-cluster distance; tuned via **Elbow (WCSS/SSE)** and **Silhouette Score** | Fast, scalable clustering of spherical groups when $K$ is known |

---

# ML Implementation — Statsmodels, Skewness, Scaling & Multicollinearity

*Source: Pages 24–33*

## 1. OLS, WLS & GLM in `statsmodels`

```python
import numpy as np
import statsmodels.api as sm

X = df[['experience', 'leave_days']]
y = df['salary']
X_with_constant = sm.add_constant(X, prepend=False)
weights = np.where(df['experience'] > 10, 3.0, 1.0)

# 1. Ordinary Least Squares (OLS)
ols_results = sm.OLS(y, X_with_constant).fit()
print(ols_results.summary())

# 2. Weighted Least Squares (WLS)
wls_results = sm.WLS(y, X_with_constant, weights=weights).fit()

# 3. Generalized Linear Model (GLM) - Regression (Gaussian + Identity link)
glm_results = sm.GLM(y, X_with_constant, family=sm.families.Gaussian(), freq_weights=weights).fit()

# 4. GLM - Binary Classification (Binomial + Logit link)
y_binary = df['will_leave']
logistic_res = sm.GLM(y_binary, X_with_constant, family=sm.families.Binomial(), freq_weights=weights).fit()
```

| Feature | `sklearn.linear_model.LinearRegression` | `sklearn.linear_model.LogisticRegression` | OLS / WLS / GLM Concepts |
| :--- | :--- | :--- | :--- |
| **What it is** | Specific Python estimator for continuous targets | Specific Python estimator for classification | Theoretical statistical frameworks |
| **Default Math** | OLS minimizing squared error | MLE optimizing log-odds | Full linear modeling spectrum |
| **Weighting** | Supported via `sample_weight` in `.fit()` | Supported via `sample_weight` in `.fit()` | WLS / `freq_weights` |
| **GLM Support** | No (assumes Gaussian/continuous errors) | Dedicated Binomial/Logit GLM | Covers Gaussian, Binomial, Poisson, Gamma, etc. |

---

## 2. Skewed Distributions, Normality Tests & Transformations

* **Symmetrical:** $\text{Mean} \approx \text{Median} \approx \text{Mode}$ (Skewness between $-0.5$ and $+0.5$).
* **Right-Skewed (Positive):** Long tail on the right; $\text{Mean} > \text{Median} > \text{Mode}$.
* **Left-Skewed (Negative):** Long tail on the left; $\text{Mean} < \text{Median} < \text{Mode}$.
* **Diagnostics:** Histograms, Box plots, **Q-Q Plots**, `Series.skew()`, and **Shapiro-Wilk Test** (`scipy.stats.shapiro` — $p < 0.05$ rejects normality).

| Transformation | Formula / Method | Target Skewness | Notes |
| :--- | :--- | :--- | :--- |
| **Square** | $x^2$ | Left skew (negative) | Pulls lower tail inward |
| **Square Root** | $\sqrt{x}$ | Mild right skew | Gentle compression for count data |
| **Logarithm** | $\ln(x)$ or `np.log1p(x)` | Moderate right skew | Compresses large upper values ($x > 0$) |
| **Reciprocal** | $1/x$ | Severe right skew | Strong compression; reverses order |
| **Box-Cox** | $(x^\lambda - 1)/\lambda$ | Any skew ($x > 0$ only) | Optimizes $\lambda$ automatically |
| **Yeo-Johnson** | Piecewise power transform | Any skew ($x < 0, 0, > 0$) | Supports zero and negative numbers |
| **Quantile** | `QuantileTransformer` | Extreme / multimodal | Maps rank order to normal or uniform distribution |

---

## 3. Multicollinearity Detection & Resolution

Multicollinearity occurs when independent features are highly correlated with each other. It does not necessarily hurt overall prediction accuracy, but it causes **unstable coefficients**, **inflated standard errors / misleading $p$-values**, and **unexpected sign flips**.

* **Detection:**
  * **Correlation Matrix:** Pairwise Pearson correlation $|r| > 0.8$ or $0.9$.
  * **Variance Inflation Factor (VIF):** $VIF = 1$ (none), $1 < VIF < 5$ (moderate), $VIF \ge 5$ or $10$ (severe multicollinearity). *Always include a constant column (`add_constant`) when computing VIF.*

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import pandas as pd

df_with_const = add_constant(df_X)
vif_data = pd.DataFrame({
    "Variable": df_X.columns,
    "VIF": [variance_inflation_factor(df_with_const.values, i) for i in range(1, df_with_const.shape[1])]
})
print(vif_data)
```

| Fix Technique | Best Used When... | Outcome |
| :--- | :--- | :--- |
| **PCA** | You want orthogonal uncorrelated features and don't need original column names | New components ($PC_1, PC_2, \dots$) |
| **Ridge Regression ($L_2$)** | You want to keep all original features with stable predictions | Shrinks correlated coefficients smoothly |
| **Lasso Regression ($L_1$)** | You want automatic feature selection | Drives redundant feature weights to exact `0` |

---

## 4. Feature Scaling & Regression Error Metrics

* **Standardization (`StandardScaler`):** $X_{\text{new}} = \frac{X - \mu}{\sigma}$ ($\mu = 0, \sigma = 1$). Best for bell-shaped features and linear/gradient models.
* **Min-Max Scaling (`MinMaxScaler`):** $X_{\text{new}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}$ (range $[0, 1]$). Sensitive to outliers; great for KNN and neural nets.
* **Robust Scaling (`RobustScaler`):** Uses median and IQR ($Q_3 - Q_1$). Resistant to extreme outliers.
* **Regression Metrics:**
  * **MAE:** Average absolute error; robust to outliers and easy to interpret in native units.
  * **MSE:** Average squared error; heavily penalizes large blunders.
  * **RMSE:** $\sqrt{\text{MSE}}$; returns error to native units while still penalizing outliers heavily.
  * **MAPE:** Percentage error; breaks down if actual values are near zero.

---

## 5. Clustering & Time Series Comparison

* **K-Means vs. DBSCAN:** Use **K-Means** when $K$ is known, clusters are spherical/well-separated, and datasets are large. Use **DBSCAN** (`eps`, `MinPts`) when $K$ is unknown, clusters have arbitrary shapes, or noise/outliers must be isolated.
* **ACF vs. PACF:** **ACF** (direct + indirect lag correlations) helps identify Moving Average ($q$) order; **PACF** (direct lag correlation after removing intermediate lags) helps identify AutoRegressive ($p$) order.

| Model | Seasonality | Exogenous Vars | Best Use Case |
| :--- | :--- | :--- | :--- |
| **ARIMA** | No | No | Non-seasonal, stationary short series |
| **SARIMA** | Yes (single period) | No | Seasonal data without external drivers |
| **SARIMAX** | Yes | Yes | Seasonal series driven by external features (ads, price) |
| **Prophet** | Yes (multiple) | Limited | Daily/weekly data with trend changepoints, missing dates, and holidays |

---

# ML Interview Playbook — Bias-Variance, Feature Engineering & Imbalance

*Source: Pages 34–37*

## 1. Statistical Modelling vs. Machine Learning vs. Deep Learning

* **Statistical Modelling:** Focuses on inference, distributional assumptions, $p$-values, and small datasets (e.g., OLS, ANOVA, ARIMA).
* **Machine Learning:** Focuses on predictive accuracy on tabular data with manual feature engineering (e.g., Random Forest, LightGBM, SVM).
* **Deep Learning:** Uses multi-layered neural networks to learn representations automatically from raw unstructured data (images, text, audio); requires large data and GPUs.

## 2. Underfitting vs. Overfitting (Bias-Variance Tradeoff)

| Problem | Associated Error | Root Cause | Remedies |
| :--- | :--- | :--- | :--- |
| **Underfitting** | **High Bias** | Model is too simple to capture patterns (high train & test error) | Add features, use a more complex model, reduce regularization |
| **Overfitting** | **High Variance** | Model memorizes training noise (low train error, high test error) | Gather more data, select/reduce features, add L1/L2 regularization, prune trees, use Bagging |

## 3. Feature Engineering Checklist

1. **Missing Values:** Mean/median/mode imputation, arbitrary value (`-999`), KNN imputation, or missingness indicators.
2. **Categorical Encoding:** Ordinal/Label encoding (ordered categories or targets), One-Hot encoding (low-cardinality nominal), Target encoding (high-cardinality).
3. **Numerical Scaling & Transforms:** `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `np.log1p`, Box-Cox / Yeo-Johnson.
4. **Outlier Handling:** Trimming or **Winsorization** (capping at 1st / 99th percentiles).
5. **Feature Creation & Selection:** Interaction ratios, date/time parts, binning, variance threshold, correlation filtering, and tree-based feature importance.

## 4. Handling Class Imbalance & Small Datasets

* **Never rely on raw Accuracy** when classes are skewed (e.g., 99:1). Use **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, or **PR-AUC** (preferred when the positive class is very rare, e.g., 1%).
* **Resampling & Class Weights:**
  * **SMOTE:** Synthesizes new minority examples along line segments between $k$-nearest minority neighbors.
  * **Random Over/Undersampling & `BalancedBaggingClassifier`:** Rebalances class counts per batch/bootstrap.
  * **Algorithmic Weights:** `class_weight='balanced'` (RF/Logistic/SVM) or `scale_pos_weight = Neg / Pos` (XGBoost/LightGBM).
* **Small Classification Datasets (< 1,000 rows):** Use simpler models (Logistic Regression, Naive Bayes, linear SVM), **Stratified K-Fold CV** ($K=5$ or $10$), aggressive feature reduction (PCA), or transfer learning.

---

# Tree-Based Models Deep Dive — RF vs. XGBoost vs. LightGBM

*Source: Pages 38–53*

## 1. Architectural & Algorithmic Comparison

| Feature | Single Decision Tree | Random Forest (Bagging) | XGBoost (Boosting) | LightGBM (Boosting) |
| :--- | :--- | :--- | :--- | :--- |
| **Training Architecture** | Single tree | Parallel independent trees | Sequential trees fixing residuals | Sequential trees fixing residuals |
| **Tree Growth Method** | Level-wise (symmetric) | Level-wise (symmetric) | Level-wise (depth-wise) | **Leaf-wise (asymmetric / best-first)** |
| **Row Sampling** | 100% rows | Bootstrap with replacement (~63.2% in-bag, ~36.8% OOB) | Uniform random `subsample` | **GOSS** (keeps 100% large gradients + samples small gradients) |
| **Column Sampling** | 100% columns | Random subset per split (`max_features='sqrt'`) | `colsample_bytree` / `bylevel` / `bynode` | `feature_fraction` + **EFB** (Exclusive Feature Bundling) |
| **Split Scoring** | Gini / Entropy / MSE | Aggregated Gini / Entropy / MSE | 2nd-order Taylor Gain: $\frac{(\sum g)^2}{\sum h + \lambda} - \gamma$ | 2nd-order Gain over discrete **Histogram Bins** |
| **Regularization** | `max_depth`, `min_samples_leaf` | Ensemble averaging + depth/leaf caps | Built-in L1 (`reg_alpha`), L2 (`reg_lambda`), backward `gamma` pruning | L1/L2 + strict `num_leaves` & `min_data_in_leaf` |

### Why XGBoost Excels on Imbalanced + Noisy Data
* Combining `scale_pos_weight` with **L2 regularization (`reg_lambda`)** prevents minority leaf weights from exploding, while bottom-up **$\gamma$ pruning** removes splits that only memorize isolated minority noise.

---

## 2. Anti-Overfitting & Imbalance Hyperparameter Cheat Sheet

| Objective | Random Forest | XGBoost | LightGBM | Tuning Direction to Reduce Overfitting |
| :--- | :--- | :--- | :--- | :--- |
| **Tree Depth** | `max_depth` | `max_depth` (def: 6) | `max_depth` (def: -1) | **Decrease** (e.g., `3–8`) |
| **Max Leaves** | `max_leaf_nodes` | `max_leaves` | `num_leaves` (def: 31) | **Decrease** (keep $< 2^{\text{max\_depth}}$, e.g., `15–63`) |
| **Min Leaf Size** | `min_samples_leaf` (def: 1) | `min_child_weight` (def: 1) | `min_data_in_leaf` (def: 20) | **Increase** (e.g., `10–100+`; lower to `1–5` for severe imbalance) |
| **Split Gain Threshold** | `min_impurity_decrease` | `gamma` (def: 0) | `min_gain_to_split` (def: 0) | **Increase** (e.g., `0.1–5.0`) |
| **Row Subsampling** | `max_samples` | `subsample` (def: 1.0) | `bagging_fraction` (def: 1.0) | **Decrease** (e.g., `0.6–0.8`) |
| **Column Subsampling** | `max_features` (`'sqrt'`) | `colsample_bytree` (def: 1.0) | `feature_fraction` (def: 1.0) | **Decrease** (e.g., `0.5–0.8`) |
| **Learning Rate** | N/A | `learning_rate` / `eta` (def: 0.3) | `learning_rate` (def: 0.1) | **Decrease** (`0.01–0.05`) + `early_stopping_rounds` |
| **L1 / L2 Penalties** | N/A | `reg_alpha`, `reg_lambda` | `reg_alpha`, `reg_lambda` | **Increase** (`0.1–10.0`) |
| **Imbalance Weighting** | `class_weight='balanced_subsample'` | `scale_pos_weight = Neg / Pos` | `is_unbalance=True` | Balances minority gradient impact |

---

## 3. Confusion Matrix, Thresholds & ROC-AUC

* **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
* **Precision:** $\frac{TP}{TP + FP}$ (minimizes False Positives)
* **Recall (Sensitivity / TPR):** $\frac{TP}{TP + FN}$ (minimizes False Negatives)
* **Specificity (TNR):** $\frac{TN}{TN + FP} = 1 - FPR$
* **F1-Score:** $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
* **Threshold Tradeoff:** Increasing the classification threshold (e.g., $0.5 \rightarrow 0.8 \rightarrow 0.95$) decreases False Positives (`FP`) and `FPR`, but increases False Negatives (`FN`) and lowers `Recall`.

---

# Feature Importance & Model Evaluation Metrics Reference

*Source: Pages 54–58*

## 1. Feature Importance Methods Compared

| Method / Algorithm | Default Metric | Mechanism & Bias |
| :--- | :--- | :--- |
| **Random Forest** | Gini Importance (MDI) | Total impurity reduction across trees; biased toward high-cardinality continuous features |
| **LightGBM** | Split Count (`'split'`) | Number of times a feature is used in splits; favors features split repeatedly even with small gain |
| **XGBoost** | Gain (`'gain'`) | Average loss reduction per split; more reliable measure of predictive contribution than split count |
| **Permutation Importance** | Score drop on shuffle | Model-agnostic; measures how much validation error rises when a feature's values are randomly shuffled |
| **SHAP** | Mean $|\text{SHAP}|$ | Game-theoretic Shapley values; consistent, unbiased global and local per-prediction attributions |

---

## 2. Master Evaluation Metrics Reference

### Classification Metrics
* `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`, `classification_report`, PR-AUC.

### Regression Metrics
* `mean_squared_error` (MSE), `root_mean_squared_error` (RMSE), `mean_absolute_error` (MAE), `r2_score` ($R^2$), `adjusted_r2_score`, `mean_absolute_percentage_error` (MAPE), `explained_variance_score`.

### Clustering Metrics
* `silhouette_score` ($-1$ to $+1$; cohesion vs. separation), `davies_bouldin_score` (lower is better), `calinski_harabasz_score` (higher is better), `adjusted_rand_score`, `normalized_mutual_info_score`, `inertia_` (WCSS).

### Time Series Forecasting Metrics
* `MASE` (Mean Absolute Scaled Error vs. naive baseline), `sMAPE` (Symmetric MAPE, $0\%–200\%$), `MAE`, `RMSSE`, `MFE` (Mean Forecast Error for directional bias), `MDA` (Mean Directional Accuracy).

### Recommendation & Retrieval Metrics
* `cosine_similarity`, `haversine_distance`, `truncated_svd`, `hit_rate_at_k` (`HitRate@K`), `mean_reciprocal_rank` (`MRR`), `coverage` (catalog utilization %).