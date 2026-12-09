# Recommendation — Collaborative Filtering, SVD & Hybrid Top-7 Destination Architecture

*Source: Pages 140–147*

## End-to-End Architecture Flowchart (Page 141 Diagram)

### Visual Pipeline Flow

```
                       +-------------------------+
                       |      Customer data      |
                       +------------+------------+
                                    |
            +-----------------------+-----------------------+
            v                       v                       v
+-----------------------+ +-------------------+ +-----------------------+
|   Customer features   | |   City features   | |      Interaction      |
|                       | |                   | |   (customer x city)   |
+-----------+-----------+ +---------+---------+ +-----------+-----------+
            |                       |                       |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |              Feature engineering              |
            |       Cleaning -> transformation -> scaling    |
            +-----------------------+-----------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                           Loyalty-tier split                          |
|     [   Blue   ]     [  Silver  ]     [   Gold   ]     [  Diamond ]   |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |          K-means customer clustering          |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |             Test K = 3, 4, 5, 6, 7            |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |                   Evaluate                    |
            |   Silhouette, WCSS, stability, cluster size,  |
            |      separation, business meaning,            |
            |      downstream recommendation quality        |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |                 Select K = 5                  |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |             20 customer segments              |
            |          (4 loyalty tiers x 5 segments)       |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |           Segment x city dataset              |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |            ~700 engineered features           |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |                 Truncated SVD                 |
            |             700 -> 200 dimensions             |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |             Latent representations            |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |               Cosine similarity               |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |          Segment-city affinity score          |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |             SQL scoring / ranking             |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |            Top 25 city candidates             |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |             500 km haversine filter           |
            +-----------------------+-----------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |         Eligible city recommendations         |
            +-----------------------+-----------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                             Final 7 cities                            |
|   +---------------------------------------------------------------+   |
|   |  #1–#2 · Model derived                                        |   |
|   +---------------------------------------------------------------+   |
|   |  #3–#5 · Business rules                                       |   |
|   +---------------------------------------------------------------+   |
|   |  #6–#7 · Customer history                                     |   |
|   +---------------------------------------------------------------+   |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
            +-----------------------------------------------+
            |          Individual customer output           |
            +-----------------------------------------------+

Legend:
  [Input / Output] -> Customer data, Feature engineering, Individual customer output
  [Segmentation]   -> Loyalty-tier split, K-means clustering (K=3..7 -> K=5 -> 20 segments)
  [Scoring]        -> Segment x city dataset, Truncated SVD (700->200), Cosine similarity,
                      SQL scoring, Top 25 candidates, 500 km Haversine filter, Final 7 cities
```

### Mermaid Diagram (For Markdown Viewers)

```mermaid
flowchart TD
    A["Customer data"] --> B1["Customer features"]
    A --> B2["City features"]
    A --> B3["Interaction (customer × city)"]
    B1 & B2 & B3 --> C["Feature engineering<br/>(Cleaning → transformation → scaling)"]
    C --> D["Loyalty-tier split<br/>(Blue | Silver | Gold | Diamond)"]
    D --> E["K-means customer clustering"]
    E --> F["Test K = 3, 4, 5, 6, 7"]
    F --> G["Evaluate<br/>(Silhouette, WCSS, stability, cluster size,<br/>separation, business meaning, downstream quality)"]
    G --> H["Select K = 5"]
    H --> I["20 customer segments<br/>(4 loyalty tiers × 5 segments)"]
    I --> J["Segment × city dataset"]
    J --> K["~700 engineered features"]
    K --> L["Truncated SVD<br/>(700 → 200 dimensions)"]
    L --> M["Latent representations"]
    M --> N["Cosine similarity"]
    N --> O["Segment-city affinity score"]
    O --> P["SQL scoring / ranking"]
    P --> Q["Top 25 city candidates"]
    Q --> R["500 km haversine filter"]
    R --> S["Eligible city recommendations"]
    S --> T["Final 7 cities<br/>#1–#2: Model derived<br/>#3–#5: Business rules<br/>#6–#7: Customer history"]
    T --> U["Individual customer output"]
```

---

## Project Evaluation Measures & Commercial Impact (Page 142 Table)

| Metric | What it measures | Your Project |
| :--- | :--- | :--- |
| **Campaign Email** | Targeting the customer through email campaigns | 1M customers targeting over 6 month waves |
| **Hit Rate** | Recommendation quality | 12% offline |
| **Normalized Discounted Cumulative Gain (NDCG)** | Ranking quality & position preference (`NDCG@20K`) | 0.42 offline |
| **Open Rate** | Email engagement | ~28% |
| **CTR** | Email/content engagement | ~5% |
| **Booking Conversion** | Customer action | ~8% booking hit rate online |
| **Bookings** | Completed customer actions | ~80,000 |
| **Booking Revenue** | Total booking value generated by the campaigns | ~$48M |
| **Estimated Revenue** | Commercial value at 12% commission | ~$5.76M |

### Key Executive Takeaways & Business Uplift (Pages 142–143)
* **Model vs. Campaign Impact:** At the model level, key **Hit Rate (HR)** was **10–12% offline** (`NDCG@20K = 0.42`). At the campaign level, we tracked open rate (~28%) and CTR (~5%), achieving an **~8% online booking hit rate**, **~80,000 bookings**, and **~$48M in GBV** (~$5.76M estimated revenue at 12% commission).
* **Click-Through Rate (CTR) Boost:** Personalized recommendations yield **4.5% to 6.2% CTR** on email marketing campaigns, compared to a **1.5%** baseline for static "Hot Deals" emails.
* **Conversion Rate Elevator:** Travelers presented with tailored destination recommendations show a **22% higher booking conversion rate**, reducing shopping cart abandonment.
* **Cross-Property Revenue Growth:** Cross-sells international sister properties by surfacing high Average Daily Rate (ADR) options (e.g., Tokyo or London) to customers who previously booked domestic premium properties.

---

## Collaborative Filtering & Singular Value Decomposition (SVD)

Collaborative filtering is a recommender system technique that predicts a user's interests by analyzing past interaction patterns and preferences from multiple other users.

### Singular Value Decomposition (SVD) and Truncated SVD

Linear algebra techniques used in collaborative filtering recommender systems to break down a large, sparse user-item interaction matrix (such as ratings or views) into smaller, latent (hidden) factor matrices.

* **Full SVD** decomposes a matrix of size $m \times n$ (where $m$ is customers and $n$ is cities) into the product of three separate matrices:
  $$\text{SVD} = U \Sigma V^T$$
  * **Orthogonal matrix:** A matrix that preserves lengths and angles when it transforms a shape. It changes a shape's position or orientation without stretching, squishing, or deforming it.
  * **Diagonal matrix:** Stretches, squishes, or scales data along the existing axes independently (e.g., if a diagonal matrix has $5$ in the first position and $2$ in the second, it multiplies all $X$-values like Income by $5$ and all $Y$-values like Loyalty Score by $2$).
  * **Geometric steps:** Rotate ($V^T$) $\rightarrow$ Stretch ($\Sigma$) $\rightarrow$ Rotate again ($U$).
  * **$U$ ($m \times m$):** The customer-to-latent-factor orthogonal matrix. Shows how customers relate to hidden concepts, preferences, and demographic profiles.
  * **$\Sigma$ ($m \times n$ diagonal):** Contains singular values in descending order, representing the strength or importance of each latent factor.
  * **$V^T$ ($n \times n$):** The city-to-latent-factor orthogonal matrix (transposed). Shows how cities relate to those same hidden concepts, characteristics, or profiles.
* **Truncated SVD (Sparse Matrix $\rightarrow$ Dense Matrix):**
  * Before Truncated SVD (Sparse): 10,000 columns mostly filled with `0`s.
  * After Truncated SVD (Dense): A compact set of columns (e.g., 50 or 200 columns) representing latent concepts where nearly every cell is a non-zero decimal value (`0.12`, `-0.45`, `1.23`).

### Matrix Factorization Comparison

| Feature | Truncated SVD | Funk SVD (Matrix Factorization) | Implicit ALS (iALS) |
| :--- | :--- | :--- | :--- |
| **Primary Data Type** | Explicit / Co-occurrence | Explicit Feedback (e.g., 1–5 ratings) | Implicit Feedback (e.g., clicks, views) |
| **Mathematical Goal** | Exact low-rank matrix decomposition: $U_k \Sigma_k V_k^T$ | Machine learning optimization (predicts missing cells) | Confidence-based machine learning optimization |
| **How It Treats Unobserved Cells** | Imputes them as hard zeros (`0`) | Completely ignores empty cells; trains only on known ratings | Treats them as `0` preference, but with a low confidence weight |
| **Optimization Method** | Linear Algebra solvers (Eigendecomposition / Lanczos / Randomized) | Stochastic Gradient Descent (SGD) | Alternating Least Squares (ALS) |
| **Scalability to Large Datasets** | Medium (fails on highly sparse, massive matrices) | Medium (SGD can be slow to parallelize) | High (easily parallelized over distributed clusters) |

---

## Hybrid Top-7 Destination Recommender (210M Customers)

* Built a hybrid Top-7 destination recommender for **210M customers**, covering both **stayers** and **non-stayers**.
* Interaction data in travel is sparse and heavy, so training ran on a **28M sample** (**8M stayers**, **20M non-stayers**) to keep iteration fast and infrastructure cost controlled, then productionized in SQL to score all 210M monthly.
* **Stratification:**
  * **Stayers:** Stratified by loyalty tier and by nights stayed (split into 10 buckets, using the top 3 and bottom 3).
  * **Non-stayers:** Stratified by loyalty tier.
* **Stayers Pipeline:**
  * A LightGBM / Random Forest model on 24-month bookings narrowed ~700 features to top drivers, z-scored into a customer matrix, and multiplied by z-scored city attributes to get a **Composite Score**.
  * Combined customer-city interacted table, ~700 customer features, and composite score, running stratified **K-Means** (`4 loyalty tiers × 5 clusters = 20 archetypes`). Converted clusters into SQL rules for production (refreshed every 6 months, or earlier if a cluster's hit rate falls below 6% against the 8% online benchmark).
  * Aggregated and pivoted features so each city is a row and cluster-level features are columns; **Truncated SVD** compressed columns into **200 latent components**, giving every city a dense vector.
  * **Ranking:** Each cluster's vector is the average of the vectors of the cities its customers booked. **Cosine similarity** / correlation between the cluster vector and every city vector ranks cities on preference pattern alone, forming the **Top 25 candidates**.
  * **Personalization to Top-7:**
    * A **Haversine filter** (`500 km` / `1,000 km` limit) enforces regional travel rules.
    * CLV segment and city property classes re-rank the list (high-CLV customers get luxury cities pushed up, with a mid-scale fallback if no luxury city is in the pool).
    * Slot breakdown: **#1–#2 Model derived**, **#3–#5 Business rules**, **#6–#7 Customer history** (if the last booked city isn't in the Top-7 but is in the Top 25, it takes the 7th slot).
    * Deduplicated at the city level, backfilling removed duplicates from the next-best city in the Top 25.
* **Non-Stayers Pipeline:** SQL rules built on destination propensity models (7-level cascade fallback) map customers by top-decile value, region, tier, and product enrollment to matching destinations from 3 years of historical stayer data.

---

## Detailed 5-Stage System Breakdown & Design Rationale

### Stage 1: Dual Score Creation
1. **City-Level Score (`Cmp_Score`):**
   * Features: `property_count`, `metro/airport_count`, `region_count`, `resort_count`, `interstate_count`.
   * Replace `0` raw counts with `1` before normalization $\rightarrow$ apply Z-score normalization $\rightarrow$ shift to positive values (`normalized_df = z_scored - z_scored.min() + 1`) $\rightarrow$ multiply across features to reward balanced strength across all attributes.
   * *Design Note:* Multiplication rewards balanced cities (City A high across all attributes); if one feature is weak (City B), the product drops. Addition/weighted sum rewards overall strength regardless of balance.
2. **Customer-Level Score (`Composite_Score_1`):**
   * Features: `avg_length_of_stay_leisure`, `avg_room_revenue_leisure`, `leisure_stays_p24m`, `recency_leisure` (inverted), `tenure`, `app_launches`.
   * Normalize features $\rightarrow$ multiply by **Random Forest** feature importance weights $\rightarrow$ sum to get `Composite_Score_1`.
   * **Why Random Forest over Boosting for Tier Feature Importance:** RF averages across bootstrapped trees, giving stable, exploratory global importance without over-splitting on dominant features or overfitting small subgroups when hardcoding SQL rules.
3. **Final Composite Score:**
   $$\text{Composite\_Score} = \text{Cmp\_Score} \times \text{Composite\_Score\_1}$$

### Stage 2: Tier Segmentation with K-Means
* Customers split into **4 tiers** (`Blue`, `Silver`, `Gold`, `Diamond`), and **K-Means ($k=5$, tested across $K=3,4,5,6,7$ using Silhouette, WCSS, stability, cluster size, separation & business meaning)** runs independently per tier $\rightarrow$ **20 total categories** (`4 × 5`).
* **Why K-Means & $k=5$:** Fast, scalable, produces distinct non-overlapping clusters whose centroids translate cleanly into SQL `CASE` rules (`WHEN Tier='Blue' AND leisure_stays_p24m < 3 AND tenure < 2 THEN 'Blue_0' ...`). $k=5$ balances behavioral granularity against operational simplicity.

### Stage 3: Three-Level Recommendation Engine
* Evaluated at three granular levels:
  1. `City_ID` level
  2. `City_ID + Country_name`
  3. `City_ID + DMA` (Designated Market Area)
* **Pivot Table $\rightarrow$ Truncated SVD:** Compresses `~3,000 cities × millions of customers` into `~3,000 cities × 200 latent behavioral dimensions`.
* **City Similarity:** Computes Pearson correlation / cosine similarity between 200-D city vectors (`0.9+` = very strong similarity) and selects the **Top 300** similar cities per city.
* **Haversine Distance Filtering:** Computes great-circle distance from `(lat1, lon1)` to `(lat2, lon2)` and filters out cities beyond the distance threshold (e.g., `> 500 km`), then deduplicates and picks **Top 25**.

### Stage 4 & 5: Routing, Cleaning & Delivery
* **Stayers:** Combine SVD city similarity + K-Means subgroup + last booked city $\rightarrow$ Top-25.
* **Non-Stayers:** 7-level cascade fallback matching 3 years of historical stayer popularity by granularity $\rightarrow$ Top-25.
* **Final Delivery:** Concatenate stayers + non-stayers, map `City_ID` to `City_Name`, remove inactive/blacklisted cities, and export Top-25 per customer to AWS S3.

### Limitations & Modern Architecture Upgrades
1. **Static SQL Rules $\rightarrow$ Dynamic Online Clustering:** Replace frozen SQL `CASE` statements with streaming `MiniBatchKMeans` or DBSCAN to prevent segmentation drift.
2. **RF Weights $\rightarrow$ Gradient Boosting:** Upgrade to LightGBM / XGBoost / CatBoost for finer non-linear feature importance.
3. **Linear Multiplication $\rightarrow$ Two-Tower Neural Model:** Learn customer and city embeddings in separate towers and compute dot-product similarity.
4. **Truncated SVD $\rightarrow$ Deep Matrix Factorization:** Use Neural Collaborative Filtering (NCF) or Autoencoders for non-linear latent factors.
5. **Cascade Fallback $\rightarrow$ Meta-Learning:** Initialize cold-start embeddings from demographic/tier features.
6. **Haversine + Correlation $\rightarrow$ Graph Neural Networks (GNN):** Model cities as nodes and similarity + distance as edges.
7. **Monthly Batch $\rightarrow$ Real-Time Vector Search:** Serve embeddings via Pinecone, Weaviate, or FAISS.

---

# Recommendation — Complete Python Implementation (`SVD Recommender system.ipynb`)

*Source: Pages 148–155*

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

# Set seed for reproducibility
np.random.seed(42)

# --- 1. CITY MASTER TABLE (30 Cities with Lat/Long & Infrastructure Features) ---
cities_data = {
    'City_ID': [f'C{i:03d}' for i in range(1, 31)],
    'City_Name': [
        'New York', 'Los Angeles', 'Chicago', 'Miami', 'Las Vegas', 'Orlando', 'San Francisco', 'Chicago-Sub',
        'London', 'Paris', 'Tokyo', 'Sydney', 'Dubai', 'Rome', 'Barcelona', 'Amsterdam', 'Berlin', 'Madrid',
        'Toronto', 'Vancouver', 'Mexico City', 'Cancun', 'Singapore', 'Bangkok', 'Hong Kong', 'Seoul',
        'Mumbai', 'Delhi', 'Cape Town', 'Cairo'
    ],
    'Country_Name': [
        'USA', 'USA', 'USA', 'USA', 'USA', 'USA', 'USA', 'USA', 'UK', 'France', 'Japan', 'Australia', 'UAE',
        'Italy', 'Spain', 'Netherlands', 'Germany', 'Spain', 'Canada', 'Canada', 'Mexico', 'Mexico',
        'Singapore', 'Thailand', 'China', 'South Korea', 'India', 'India', 'South Africa', 'Egypt'
    ],
    'DMA': [
        'DMA-NY', 'DMA-LA', 'DMA-CH', 'DMA-MIA', 'DMA-LV', 'DMA-ORL', 'DMA-SF', 'DMA-CH', 'DMA-LON', 'DMA-PAR',
        'DMA-TYO', 'DMA-SYD', 'DMA-DXB', 'DMA-ROM', 'DMA-BCN', 'DMA-AMS', 'DMA-BER', 'DMA-MAD', 'DMA-TOR',
        'DMA-VAN', 'DMA-MEX', 'DMA-CUN', 'DMA-SIN', 'DMA-BKK', 'DMA-HKG', 'DMA-SEL', 'DMA-BOM', 'DMA-DEL',
        'DMA-CPT', 'DMA-CAI'
    ],
    'Latitude': [
        40.7128, 34.0522, 41.8781, 25.7617, 36.1699, 28.5383, 37.7749, 42.0200, 51.5074, 48.8566,
        35.6762, -33.8688, 25.2048, 41.9028, 41.3851, 52.3676, 52.5200, 40.4168, 43.6532, 49.2827,
        19.4326, 21.1619, 1.3521, 13.7563, 22.3193, 37.5665, 19.0760, 28.6139, -33.9249, 30.0444
    ],
    'Longitude': [
        -74.0060, -118.2437, -87.6298, -80.1918, -115.1398, -81.3792, -122.4194, -88.1000, -0.1278, 2.3522,
        139.6503, 151.2093, 55.2708, 12.4964, 2.1734, 4.9041, 13.4050, -3.7038, -79.3832, -123.1207,
        -99.1332, -86.8515, 103.8198, 100.5018, 114.1694, 126.9780, 72.8777, 77.2090, 18.4241, 31.2357
    ],
    'property_count': np.random.randint(2, 45, size=30),
    'airport_count': np.random.randint(0, 4, size=30),
    'region_count': np.random.randint(1, 8, size=30),
    'resort_count': np.random.randint(0, 15, size=30),
    'interstate_count': np.random.randint(1, 10, size=30)
}
df_cities = pd.DataFrame(cities_data)

# --- 2. CUSTOMER MASTER TABLE (1,000 Profiles + Features + Behavioral Metrics) ---
n_customers = 1000
ucids = [f'UCID_{i:04d}' for i in range(1, n_customers + 1)]
tiers = np.random.choice(['Blue', 'Silver', 'Gold', 'Diamond'], size=n_customers, p=[0.45, 0.30, 0.18, 0.07])
stayer_status = np.random.choice(['Stayer', 'Non-Stayer'], size=n_customers, p=[0.75, 0.25])

customers_data = {
    'UCID': ucids,
    'Tier': tiers,
    'User_Status': stayer_status,
    'tenure_months': np.random.randint(1, 120, size=n_customers),
    'app_launches_p24m': np.random.randint(0, 350, size=n_customers),
    'distinct_dma_visited': np.random.randint(1, 12, size=n_customers),
    'leisure_frequency_p24m': [],
    'leisure_stays_p24m': [],
    'avg_length_of_stay_leisure': [],
    'avg_room_revenue_leisure': [],
    'recency_leisure_days': [],
    'last_booked_city_id': [f'C{np.random.randint(1, 31):03d}' if status == 'Stayer' else 'None' for status in stayer_status]
}

for tier in tiers:
    if tier == 'Blue':
        customers_data['leisure_frequency_p24m'].append(np.random.randint(0, 3))
        customers_data['leisure_stays_p24m'].append(np.random.randint(0, 4))
        customers_data['avg_length_of_stay_leisure'].append(round(np.random.uniform(1.0, 2.5), 2))
        customers_data['avg_room_revenue_leisure'].append(round(np.random.uniform(70, 180), 2))
        customers_data['recency_leisure_days'].append(np.random.randint(180, 720))
    elif tier == 'Silver':
        customers_data['leisure_frequency_p24m'].append(np.random.randint(2, 6))
        customers_data['leisure_stays_p24m'].append(np.random.randint(3, 10))
        customers_data['avg_length_of_stay_leisure'].append(round(np.random.uniform(2.0, 4.0), 2))
        customers_data['avg_room_revenue_leisure'].append(round(np.random.uniform(150, 300), 2))
        customers_data['recency_leisure_days'].append(np.random.randint(60, 360))
    elif tier == 'Gold':
        customers_data['leisure_frequency_p24m'].append(np.random.randint(5, 12))
        customers_data['leisure_stays_p24m'].append(np.random.randint(8, 22))
        customers_data['avg_length_of_stay_leisure'].append(round(np.random.uniform(3.0, 5.5), 2))
        customers_data['avg_room_revenue_leisure'].append(round(np.random.uniform(250, 500), 2))
        customers_data['recency_leisure_days'].append(np.random.randint(15, 180))
    elif tier == 'Diamond':
        customers_data['leisure_frequency_p24m'].append(np.random.randint(10, 25))
        customers_data['leisure_stays_p24m'].append(np.random.randint(20, 50))
        customers_data['avg_length_of_stay_leisure'].append(round(np.random.uniform(4.5, 9.0), 2))
        customers_data['avg_room_revenue_leisure'].append(round(np.random.uniform(450, 1200), 2))
        customers_data['recency_leisure_days'].append(np.random.randint(1, 60))

df_customers = pd.DataFrame(customers_data)

# --- STAGE 1A: CITY-LEVEL SCORE (Cmp_Score) ---
features = ['property_count', 'airport_count', 'region_count', 'resort_count', 'interstate_count']
df_cities[features] = df_cities[features].replace(0, 1)

z_scored = df_cities[features].apply(lambda x: (x - x.mean()) / x.std(ddof=0))
shifted_z = z_scored - z_scored.min() + 1
df_cities['Cmp_Score'] = shifted_z.prod(axis=1)

# --- STAGE 1B: CUSTOMER-LEVEL SCORE (Composite_Score_1) ---
df_customers['total_value_proxy'] = (
    df_customers['leisure_stays_p24m'] * df_customers['avg_room_revenue_leisure'] * df_customers['avg_length_of_stay_leisure']
) - (df_customers['recency_leisure_days'] * 0.1)

features_to_weight = [
    'avg_length_of_stay_leisure',
    'avg_room_revenue_leisure',
    'leisure_stays_p24m',
    'recency_leisure_days',
    'tenure_months',
    'app_launches_p24m'
]
X = df_customers[features_to_weight]
y = df_customers['total_value_proxy']

rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8)
rf.fit(X, y)
weights_dict = dict(zip(features_to_weight, rf.feature_importances_))

normalized_cust_df = pd.DataFrame({'UCID': df_customers['UCID']})
for feature in features_to_weight:
    f_min, f_max = df_customers[feature].min(), df_customers[feature].max()
    if f_max == f_min:
        normalized_cust_df[feature] = 1.0
    elif feature == 'recency_leisure_days':
        normalized_cust_df[feature] = (f_max - df_customers[feature]) / (f_max - f_min)
    else:
        normalized_cust_df[feature] = (df_customers[feature] - f_min) / (f_max - f_min)

weighted_features_df = pd.DataFrame({
    feature: normalized_cust_df[feature] * weights_dict[feature] for feature in features_to_weight
})
df_customers['Composite_Score_1'] = weighted_features_df.sum(axis=1)

# Cross-join customers x cities for final interaction matrix
df_customers['key'] = 1
df_cities['key'] = 1
df_final_matrix = pd.merge(
    df_customers[['UCID', 'Composite_Score_1', 'key']],
    df_cities[['City_ID', 'City_Name', 'Country_Name', 'DMA', 'Cmp_Score', 'key']],
    on='key'
).drop('key', axis=1)

df_customers.drop('key', axis=1, inplace=True)
df_cities.drop('key', axis=1, inplace=True)
df_final_matrix['Composite_Score'] = df_final_matrix['Cmp_Score'] * df_final_matrix['Composite_Score_1']

# --- STAGE 2: TIER SEGMENTATION WITH K-MEANS (k=5 per tier -> 20 segments) ---
clustering_features = [
    'leisure_frequency_p24m',
    'leisure_stays_p24m',
    'tenure_months',
    'distinct_dma_visited',
    'avg_room_revenue_leisure',
    'app_launches_p24m'
]
target_tiers = ['Blue', 'Silver', 'Gold', 'Diamond']
all_segmented_cohorts = []
sql_case_statements = []

for tier in target_tiers:
    df_tier = df_customers[df_customers['Tier'] == tier].copy()
    if len(df_tier) < 5:
        continue
    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(df_tier[clustering_features])

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df_tier['Sub_Cluster_ID'] = kmeans.fit_predict(scaled_matrix)
    df_tier['Category'] = df_tier['Tier'] + "_" + df_tier['Sub_Cluster_ID'].astype(str)
    all_segmented_cohorts.append(df_tier)

    raw_centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    for cluster_idx in range(5):
        c_means = raw_centroids[cluster_idx]
        sql_rule = (
            f"  WHEN Tier = '{tier}' "
            f"AND leisure_stays_p24m >= {max(0, round(c_means[1], 1))} "
            f"AND tenure_months >= {max(0, round(c_means[2], 1))} "
            f"THEN '{tier}_{cluster_idx}'"
        )
        sql_case_statements.append(sql_rule)

df_customers_segmented = pd.concat(all_segmented_cohorts, axis=0)

# --- STAGE 3: TRUNCATED SVD + SIMILARITY + HAVERSINE FILTER ---
pivot_matrix = df_final_matrix.pivot(index='City_ID', columns='UCID', values='Composite_Score').fillna(0)
n_themes = min(5, pivot_matrix.shape[0] - 1)
svd = TruncatedSVD(n_components=n_themes, random_state=42)
compressed_city_vectors = svd.fit_transform(pivot_matrix)
df_city_vectors = pd.DataFrame(compressed_city_vectors, index=pivot_matrix.index)
similarity_matrix = df_city_vectors.T.corr(method='pearson')

def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

geo_map = df_cities.set_index('City_ID')[['Latitude', 'Longitude', 'City_Name', 'Country_Name', 'DMA']].to_dict('index')
recommendation_pool = []
distance_threshold_km = 5000.0

for target_city in similarity_matrix.index:
    similar_candidates = similarity_matrix[target_city].sort_values(ascending=False).drop(labels=[target_city], errors='ignore')
    lat1, lon1 = geo_map[target_city]['Latitude'], geo_map[target_city]['Longitude']
    unique_counter = 0
    seen_countries, seen_dmas = set(), set()

    for candidate_city, correlation in similar_candidates.items():
        if unique_counter >= 25:
            break
        lat2, lon2 = geo_map[candidate_city]['Latitude'], geo_map[candidate_city]['Longitude']
        distance = haversine_distance(lat1, lon1, lat2, lon2)
        if distance > distance_threshold_km:
            continue
        candidate_country = geo_map[candidate_city]['Country_Name']
        candidate_dma = geo_map[candidate_city]['DMA']
        if candidate_country in seen_countries or candidate_dma in seen_dmas:
            continue
        seen_countries.add(candidate_country)
        seen_dmas.add(candidate_dma)
        unique_counter += 1
        recommendation_pool.append({
            'Source_City_ID': target_city,
            'Source_City_Name': geo_map[target_city]['City_Name'],
            'Rec_City_ID': candidate_city,
            'Rec_City_Name': geo_map[candidate_city]['City_Name'],
            'Behavioral_Correlation': round(correlation, 4),
            'Geo_Distance_KM': round(distance, 1),
            'Rec_Country': candidate_country,
            'Rec_DMA': candidate_dma
        })

df_recommendations = pd.DataFrame(recommendation_pool)

# --- STAGE 4 & 5: STAYERS VS. NON-STAYERS ROUTING, BLACKLIST FILTER & FINAL OUTPUT ---
stayer_lookup = df_recommendations.groupby('Source_City_ID')['Rec_City_ID'].apply(list).to_dict()
global_popular = df_cities.sort_values(by='Cmp_Score', ascending=False)['City_ID'].tolist()[:25]
tier_popular = df_customers_segmented.groupby('Tier')['last_booked_city_id'].apply(lambda x: list(x.value_counts().index)[:25]).to_dict()
category_popular = df_customers_segmented.groupby('Category')['last_booked_city_id'].apply(lambda x: list(x.value_counts().index)[:25]).to_dict()

final_recommendation_records = []
for _, customer in df_customers_segmented.iterrows():
    ucid = customer['UCID']
    status = customer['User_Status']
    last_city = customer['last_booked_city_id']
    tier = customer['Tier']
    category = customer['Category']

    if status == 'Stayer' and last_city in stayer_lookup:
        assigned_recs = stayer_lookup[last_city][:25]
    else:
        if category in category_popular and len(category_popular[category]) >= 5:
            assigned_recs = category_popular[category][:25]
        elif tier in tier_popular and len(tier_popular[tier]) >= 5:
            assigned_recs = tier_popular[tier][:25]
        else:
            assigned_recs = global_popular[:25]

    if len(assigned_recs) < 25:
        padding = [c for c in global_popular if c not in assigned_recs]
        assigned_recs.extend(padding[:(25 - len(assigned_recs))])

    final_recommendation_records.append({
        'UCID': ucid,
        'User_Status': status,
        'Category_Segment': category,
        'Recommended_City_IDs': assigned_recs[:25]
    })

df_stage4_output = pd.DataFrame(final_recommendation_records)

city_blacklist = ['C013', 'C027']
city_id_to_name = df_cities.set_index('City_ID')['City_Name'].to_dict()
cleaned_delivery_records = []

for _, row in df_stage4_output.iterrows():
    filtered_ids = [cid for cid in row['Recommended_City_IDs'] if cid not in city_blacklist]
    named_recommendations = [city_id_to_name.get(cid, "Unknown Destination") for cid in filtered_ids]
    record = {
        'UCID': row['UCID'],
        'User_Status': row['User_Status'],
        'Category_Segment': row['Category_Segment']
    }
    for rank in range(1, 26):
        record[f'Rec_{rank}'] = named_recommendations[rank - 1] if rank <= len(named_recommendations) else "None"
    cleaned_delivery_records.append(record)

df_delivery_final = pd.DataFrame(cleaned_delivery_records)
print(df_delivery_final[['UCID', 'User_Status', 'Category_Segment', 'Rec_1', 'Rec_2', 'Rec_3', 'Rec_25']].head(10).to_string(index=False))
```