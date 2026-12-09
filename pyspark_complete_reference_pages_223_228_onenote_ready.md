# PySpark — Architecture, DataFrames, Expressions & Null Handling

*Source: Pages 223–225, 227–228*

## 1. Execution Architecture & Core Abstractions

* **SparkSession & SparkContext:** `SparkSession` is the unified entry point for DataFrame and SQL operations; `SparkContext` manages low-level cluster connection and RDD execution.
* **RDD vs. DataFrame vs. Dataset:**
  * **RDD:** Low-level, schema-less distributed collection of objects with fine-grained control but no Catalyst optimization.
  * **DataFrame:** Distributed table of named columns optimized by the **Catalyst Optimizer** and Tungsten execution engine.
  * **Dataset:** Strongly-typed API (Scala/Java) combining RDD type safety with DataFrame Catalyst optimizations.
* **DAG (Directed Acyclic Graph):** Logical execution plan of sequential transformations without cycles.
* **Stage:** Group of tasks that run in parallel without crossing a network shuffle boundary.
* **Task:** Smallest unit of execution sent to one executor core to process one data partition.
* **Lazy Evaluation:** Transformations build the DAG without executing until an **Action** triggers computation.

| Category | Operations | Execution Behavior |
| :--- | :--- | :--- |
| **Narrow Transformations** | `map()`, `filter()`, `select()`, `withColumn()`, `drop()`, `coalesce()` | Processed within each partition independently; **no network shuffle** |
| **Wide Transformations** | `groupBy()`, `join()`, `distinct()`, `orderBy()`, `repartition()` | Redistributes data across cluster nodes by key; **triggers a shuffle** |
| **Actions** | `collect()`, `count()`, `show()`, `take()`, `first()`, `write.parquet()` | Eagerly triggers DAG execution and returns results or writes to storage |

## 2. DataFrame Operations & Column Expressions

```python
from pyspark.sql import SparkSession, functions as F, types as T

spark = SparkSession.builder \
    .appName("MySparkApp") \
    .master("local[*]") \
    .getOrCreate()

# Create & Read DataFrames
df = spark.createDataFrame([("Alice", 25), ("Bob", 17)], ["name", "age"])
df_csv = spark.read.csv("my_file.csv", header=True)
df_parquet = spark.read.parquet("my_file.parquet")
df_json = spark.read.json("my_file.json")

# Select, withColumn, Drop, Filter, Distinct, OrderBy, GroupBy
df.select("name", F.col("age"))
df.withColumn("double_age", F.col("age") * 2).drop("double_age")
df.filter(F.col("age") > 20)
df.select("name").distinct()
df.orderBy(F.col("age").desc())
df.groupBy("age").count()

# Conditional Expressions (when / otherwise & expr)
df = df.withColumn("status", F.when(F.col("age") >= 18, "Adult").otherwise("Minor"))
df = df.withColumn("age_group", F.expr("CASE WHEN age >= 18 THEN 'Adult' ELSE 'Minor' END"))
```

## 3. Null Handling, Imputation & Schemas

* **Schema Inference (`inferSchema=True`) vs. Manual Schema (`StructType`):** Manual schemas avoid an extra full data scan on read and enforce strict data types upfront.

```python
from pyspark.ml.feature import Imputer

# Replace nulls with defaults
df.fillna({"age": 0, "name": "Unknown"})

# Drop rows with nulls
df.dropna(how="any", subset=["age"])

# Filter null / non-null rows
df.filter(F.col("age").isNull())
df.filter(F.col("age").isNotNull())

# Statistical imputation (median)
imputer = Imputer(strategy="median", inputCols=["price", "rooms"], outputCols=["price_imp", "rooms_imp"])
df_imputed = imputer.fit(df_json).transform(df_json)
```

---

# PySpark — Window Functions, Joins, Performance Tuning & Extensions

*Source: Pages 225–228*

## 1. Window Functions & Approximate Aggregations

```python
from pyspark.sql.window import Window

w = Window.partitionBy("dept").orderBy(F.col("salary").desc())

df_ranked = df.withColumn("rank", F.row_number().over(w)) \
    .withColumn("next_sal", F.lead("salary", 1).over(w)) \
    .withColumn("prev_sal", F.lag("salary", 1).over(w))

# Aggregations: countDistinct (exact, heavy shuffle) vs. approx_count_distinct (HyperLogLog, fast)
df.agg(F.countDistinct("user_id"), F.approx_count_distinct("user_id"))
```

## 2. Joins, Data Skew & Storage Layout

* **Broadcast Join:** Broadcasts a small table (default `< 10 MB`, `F.broadcast(small_df)`) to every executor node, converting a wide shuffle join into a fast map-side join.
* **Skew Join Problem & Salting Technique:** When one join key holds a disproportionate share of rows, a single executor bottlenecks. **Salting** appends a random integer suffix (`0..N`) to the skewed key in the large table and explodes the small table's keys across `0..N` so partitions balance evenly.
* **Partitioning vs. Bucketing vs. Salting:**
  * **Partitioning:** Splits files into physical subdirectories by low-cardinality columns (e.g., `year`, `month`).
  * **Bucketing:** Hashes and pre-sorts high-cardinality join keys into a fixed number of bucket files within partitions to eliminate join shuffles.
  * **Salting:** Runtime key-splitting technique to fix skewed joins.

## 3. Repartition vs. Coalesce & Memory Management

| Operation | Behavior | When to Use |
| :--- | :--- | :--- |
| **`repartition(N)`** | Full network shuffle to increase or decrease partitions evenly | Increasing parallelism or balancing skewed partitions |
| **`coalesce(N)`** | Merges existing local partitions **without a full shuffle** | Fast reduction of partition count before writing output files |
| **`df.cache()`** | Persists DataFrame in `MEMORY_AND_DISK` while retaining DAG lineage | Reusing an intermediate DataFrame multiple times |
| **`df.persist(level)`** | Persists with explicit `StorageLevel` (`MEMORY_ONLY`, `DISK_ONLY`, etc.) | Custom memory vs. disk footprint control |
| **`df.checkpoint()`** | Materializes DataFrame to reliable storage (S3/HDFS) and **truncates DAG lineage** | Very long iterative pipelines (MLlib / graph loops) to prevent lineage stack overflow |

## 4. Mapping, Query Explain Plans, Higher-Order Functions & UDFs

* **`map()` vs. `mapPartitions()`:** `map()` runs per row; `mapPartitions()` runs once per partition iterator, amortizing expensive setup costs (e.g., database connections).
* **Query Optimization (`df.explain(True)`):** Displays **Parsed Logical Plan** $\rightarrow$ **Analyzed Logical Plan** $\rightarrow$ **Optimized Logical Plan (Catalyst)** $\rightarrow$ **Physical Plan**.

```python
# Date, String, and Regex Functions
df.select(
    F.current_date(),
    F.date_add("date", 7),
    F.datediff("end", "start"),
    F.concat_ws("-", "first_name", "last_name"),
    F.regexp_extract("email", r"@(\w+)\.", 1),
    F.regexp_replace("text", "bad", "good")
)

# Higher-Order Functions (native array/map operations without UDF overhead)
df.select(
    F.filter("numbers_array", lambda x: x % 2 == 0),
    F.transform("numbers_array", lambda x: x * 2)
)

# User-Defined Functions (UDFs) — prefer native SQL functions or @pandas_udf to avoid JVM-Python serialization overhead
@F.udf(returnType=T.StringType())
def upper_case(s):
    return s.upper() if s else None

df.withColumn("name_upper", upper_case(F.col("name")))
```