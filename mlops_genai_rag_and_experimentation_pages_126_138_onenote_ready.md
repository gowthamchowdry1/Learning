# MLOps — Pipeline Orchestration, CI/CD & AWS SageMaker Deployment

*Source: Pages 126–127, 131–133*

## 1. Modular ML Pipeline Architecture (Code Separation)

1. **Orchestration Layer (`driver.py` & `job_framework.py`):**
   * `driver.py` acts as the single entry point, reading CLI arguments (`operation`), environment variables (`MODEL_NAME`, `ENVIRONMENT`), and YAML configs into an immutable `JobContext` object.
   * Dynamically instantiates the required `Joblet` subclass based on `module_class_name`.
2. **Configuration & Data Layer (YAML Files):**
   * `path_config.yml`: Defines S3 and local file paths per operation (`train`, `serve`).
   * `model-specific-config.yml`: Maps pipeline phases to Python classes and stores hyperparameters.
   * `sql.yml`: Stores parameterized SQL query templates for enrichment and archiving.
   * `inf_props.yml`: Stores environment-specific database credentials (e.g., Redshift UAT/Prod).
3. **Utility Layer (`Utils.py`):**
   * Argument validation (`mandatory_args_check_helper`), secure DB execution (`execute_redshift` + credential decryption), dynamic class import (`get_class`), and SQL placeholder templating (`replace_sql_params`).
4. **Business Logic Layer (`train.py`, `process.py`, `serve.py`, `serve_app.py`):**
   * `train.py`: Loads training data from S3, fits model (e.g., `LightGBMClassifier`), evaluates test metrics, and registers model pickle + metrics JSON to S3.
   * `process.py`: Executes SQL preprocessing/postprocessing against Redshift and unloads enriched scores to S3.
   * `serve.py` & `serve_app.py`: Launches **Nginx** + **Gunicorn** + **Flask** using a singleton `ScoringService` exposing `/ping` (health check) and `/invocations` (real-time inference).

## 2. End-to-End CI/CD & SageMaker Production Workflow

| Component | Primary Role | Why It Matters for ML |
| :--- | :--- | :--- |
| **GitLab / Stash** | Version control for ML & Terraform IaC code | Triggers CI build plans on push/merge via webhooks |
| **Atlassian Bamboo** | CI/CD orchestrator | Runs linting/tests, builds Docker images, pushes to **AWS ECR**, and executes Terraform deployments with approval gates |
| **Terraform** | Infrastructure as Code (IaC) | Provisions SageMaker Models, Endpoint Configs, Endpoints (Blue/Green), VPC/Subnets, and IAM roles |
| **AWS SageMaker** | Managed training & inference compute | Runs ephemeral training containers (`fit()`), registers artifacts in **Model Registry**, and hosts autoscaling endpoints (`deploy()`) |
| **Nginx** | Reverse proxy on port `8080` | Handles SSL/TLS, buffers slow client uploads, and protects Gunicorn from traffic spikes |
| **Gunicorn** | Python WSGI process manager | Spawns worker processes (`(2 × CPU cores) + 1`) listening on `/tmp/gunicorn.sock` so heavy requests don't block concurrent traffic |

### 5-Phase MLOps Lifecycle

1. **Phase 1 — Code to Container (CI):** Push code (`train.py`, `server.py`, `nginx.conf`, `serve`, `Dockerfile`) $\rightarrow$ Bamboo runs tests, builds Docker image, tags with `Commit_SHA`, pushes to **AWS ECR**.
2. **Phase 2 — Automated Model Training & Registry:** SageMaker provisions ephemeral compute, mounts S3 data (`/opt/ml/input/data/train`), runs `train.py`, saves `model.tar.gz` to `/opt/ml/model` $\rightarrow$ S3, logs metrics, and registers passing models in **SageMaker Model Registry** (`PendingManualApproval`).
3. **Phase 3 — Governance & Event-Driven CD:** Lead approves model (`Approved`) $\rightarrow$ **Amazon EventBridge** triggers Bamboo Deployment Plan $\rightarrow$ **Terraform** executes Blue/Green zero-downtime rollout.
4. **Phase 4 — Real-Time Inference Flow:** `Client HTTPS POST` $\rightarrow$ `SageMaker Endpoint (/invocations)` $\rightarrow$ `Nginx (:8080)` $\rightarrow$ `Unix Socket (/tmp/gunicorn.sock)` $\rightarrow$ `Gunicorn + server.py (predict)` $\rightarrow$ `Response`.
5. **Phase 5 — Continuous Monitoring & Feedback Loop:** **SageMaker Model Monitor** captures payloads to S3, checks Data/Concept Drift against baseline, fires **CloudWatch Alarms** $\rightarrow$ **SNS** triggers automated retraining. Also tracks 30-day forward conversion outcomes and **Out-of-Time (OOT) Top-2 Decile capture rate** against baseline.

---

# GenAI & Retrieval-Augmented Generation (RAG)

*Source: Pages 128–130*

## 1. Core RAG Concepts & Pipeline

* **What is RAG:** Grounding an LLM in an external, up-to-date private knowledge base to reduce hallucinations and cite verifiable sources.
* **RAG vs. Fine-Tuning:** Use **RAG** for dynamic, factual, domain-specific knowledge; use **Fine-Tuning** to adapt model behavior, style, or output formatting.
* **Four Core Stages:**
  1. **Indexing (Offline):** Parse documents (PDF, HTML, tables, code) $\rightarrow$ split into chunks $\rightarrow$ generate dense embeddings $\rightarrow$ store in a Vector Database (**Pinecone**, **Chroma**, **FAISS**, **Weaviate**).
  2. **Retrieval (Online):** Embed user query and search via similarity metrics (**Cosine Similarity**, **Dot Product**, **Euclidean Distance**) or **Hybrid Search** (Dense vectors + Sparse keyword **BM25**).
  3. **Ranking (Optional):** Re-order top-$K$ retrieved chunks using a **Cross-Encoder reranker** to filter out noise.
  4. **Generation:** Augment prompt with top chunks and instructions (cite sources, answer only from context) and generate response.

## 2. RAG Architectures & Chunking Strategies

* **Types of RAG:**
  * **Naive RAG:** Basic chunk $\rightarrow$ embed $\rightarrow$ retrieve $\rightarrow$ generate.
  * **Advanced RAG (aRAG):** Adds query expansion/rewriting, hierarchical chunking, metadata filtering, hybrid search, and cross-encoder reranking.
  * **Modular RAG (mRAG):** Composable, interchangeable retrieval/routing modules.
  * **Adaptive RAG (AdRAG):** Dynamically decides whether retrieval is needed and how many hops to execute based on query complexity.
* **Chunking Strategies:**
  * **Fixed-Size Chunking:** e.g., 500 tokens with 100-token overlap (best for homogeneous text).
  * **Semantic Chunking:** Splits at topic/embedding similarity boundaries.
  * **Document Structure-Aware:** Splits by Markdown/HTML headers, sections, or PDF layout.
  * *Trade-off:* Small chunks capture granular details but lose broader context; large chunks keep context but introduce retrieval noise.

## 3. Embeddings, Frameworks & Evaluation

* **Embedding Models:** `text-embedding-3-large` (3072-d), `text-embedding-3-small` (1536-d), `all-mpnet-base-v2` (768-d, fast local), `bge-large-en-v1.5` (1024-d), `voyage-2`, `cohere-embed-v3`.
* **Frameworks:** **LangChain** (chains, loaders, memory, agents), **LlamaIndex** (hierarchical document indexing & query fusion), **LangGraph / CrewAI / AutoGen** (multi-agent workflows), **Semantic Kernel**, **Flowise** (low-code).
* **Evaluation Metrics (RAGAS / TruLens):**
  * **Retrieval:** `Recall@K`, `Precision@K`, `NDCG@K`, `MRR` (Mean Reciprocal Rank), `MAP`.
  * **Generation:** Faithfulness / Factuality (% claims grounded in context), Answer Relevance, Context Precision, `BERTScore`, `ROUGE`, `BLEU`, plus human evaluation.

| Troubleshooting Issue | Recommended Fixes |
| :--- | :--- |
| **Low Retrieval Quality** | Upgrade embedding model, tune chunk size/overlap, add hybrid search (BM25 + dense), add cross-encoder reranking |
| **Hallucinations** | Strict context-only prompt instructions, require source citations, set `temperature=0`, add automated fact-checking |
| **High Latency / Cost** | Reduce retrieved `k`, enable semantic caching, use smaller/quantized models |
| **Context Window Overflow** | Reduce `k`, apply contextual compression or chunk summarization |

---

# Model Explainability & A/B Hypothesis Testing

*Source: Pages 134–138*

## 1. Model Explainability Methods Compared

| Method | Scope | Mechanism & Key Characteristic |
| :--- | :--- | :--- |
| **SHAP (Shapley Additive Explanations)** | Local & Global | Cooperative game theory; computes exact, additive feature contributions relative to the baseline prediction |
| **LIME** | Local | Trains a simple interpretable surrogate model (e.g., linear regression) on synthetic perturbations around a single instance; approximates local decision boundary |
| **Permutation Importance** | Global | Randomly shuffles one feature column at a time on validation data and measures the drop in overall model score |
| **Tree Gini / Split Importance** | Global | Tallies impurity reduction across training tree splits; fast but biased toward high-cardinality continuous features and lacks directionality |

## 2. A/B Testing & Hypothesis Testing Lifecycle

* **Null Hypothesis ($H_0$):** Variant B has no statistically significant difference from Control A ($p \ge 0.05 \rightarrow$ fail to reject $H_0$).
* **Alternative Hypothesis ($H_1$):** Variant B produces a real change ($p < 0.05 \rightarrow$ reject $H_0$). *Note: A low $p$-value confirms statistical reliability, not business direction—if revenue drops 5% with $p < 0.05$, the test is a statistically significant loss.*
* **Multiple Comparisons Problem:** Testing 20 metrics at $\alpha = 0.05$ expects $20 \times 0.05 = 1$ false positive by pure chance. Fix by pre-registering **one Primary Metric** or applying the **Bonferroni Correction** ($\alpha_{\text{new}} = \frac{0.05}{20} = 0.0025$).

### 4-Phase A/B Experimentation Sequence

1. **Phase 1 — Pre-Test Setup:** Define $H_0 / H_1$ and metric hierarchy (**Primary Metric**, **Secondary Metrics**, and **Guardrail Metrics** like latency or crash rate).
2. **Phase 2 — Power Analysis & Sample Size:** Calculate required sample size using Significance Level ($\alpha = 0.05$), Statistical Power ($1 - \beta = 0.80$ or $0.90$), and **Minimum Detectable Effect (MDE)**.
3. **Phase 3 — Execution & Monitoring:** Randomize deterministically (e.g., hash of `user_id`) and run a **Sample Ratio Mismatch (SRM)** Chi-Square test to verify traffic split integrity (e.g., 50/50).
4. **Phase 4 — Post-Test Readout:** Avoid "peeking" early; run for full sample size across 1–2 complete weekly cycles (7–14 days), then compute test statistics.

## 3. Choosing the Right Statistical Test

| Statistical Test | Data Comparison | Groups | Python (`scipy.stats`) |
| :--- | :--- | :--- | :--- |
| **Chi-Square Test** | Categorical vs. Categorical | 2 or more groups | `scipy.stats.chi2_contingency(crosstab)` |
| **Two-Sample T-Test** | Categorical vs. Numerical (parametric) | Exactly 2 groups | `scipy.stats.ttest_ind(group_a, group_b)` |
| **ANOVA (F-Test)** | Categorical vs. Numerical (parametric) | 3 or more groups | `scipy.stats.f_oneway(g1, g2, g3)` |
| **Mann-Whitney U Test** | Categorical vs. Numerical (non-parametric / skewed) | 2 groups (fails Shapiro-Wilk / Levene) | `scipy.stats.mannwhitneyu(group_a, group_b)` |