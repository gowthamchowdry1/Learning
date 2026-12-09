# SQL: Window Functions & Analytical Queries

*Source: Pages 1*

## Setup & Sample Data

```sql
CREATE TABLE sales (
    employee_id INT,
    sales_date DATE,
    amount INT
);

INSERT INTO sales VALUES
    (1, '2026-01-01', 1000),
    (2, '2026-01-01', 1500),
    (3, '2026-01-01', 1500),
    (4, '2026-01-01', 2000),
    (1, '2026-01-02', 1200),
    (2, '2026-01-02', 1300);
```

## Complete Window Functions Query

```sql
SELECT
    employee_id,
    sales_date,
    amount,
    ROW_NUMBER() OVER (PARTITION BY employee_id ORDER BY amount DESC) AS row_num,
    RANK() OVER (PARTITION BY employee_id ORDER BY amount DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY employee_id ORDER BY amount DESC) AS dense_rnk,
    LAG(amount, 1) OVER (PARTITION BY employee_id ORDER BY sales_date) AS prev_amount,
    LEAD(amount, 1) OVER (PARTITION BY employee_id ORDER BY sales_date) AS next_amount,
    SUM(amount) OVER (PARTITION BY employee_id ORDER BY sales_date) AS cum_sum,
    AVG(amount) OVER (PARTITION BY employee_id ORDER BY sales_date) AS cum_avg,
    -- 1 row before and 1 row after
    SUM(amount) OVER (
        PARTITION BY employee_id
        ORDER BY sales_date
        ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING
    ) AS rolling_sum,
    -- All preceding rows up to the current row
    SUM(amount) OVER (
        PARTITION BY employee_id
        ORDER BY sales_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total,
    -- From current row through all remaining rows in the partition
    SUM(amount) OVER (
        PARTITION BY employee_id
        ORDER BY sales_date
        ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING
    ) AS remaining_total,
    -- Sum of all other rows in the partition excluding the current row
    SUM(amount) OVER (
        PARTITION BY employee_id
        ORDER BY sales_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) +
    SUM(amount) OVER (
        PARTITION BY employee_id
        ORDER BY sales_date
        ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
    ) AS sum_excluding_current
FROM sales;
```

## Query Result Output

| employee_id | sales_date | amount | row_num | rnk | dense_rnk | prev_amount | next_amount | cum_sum |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 2026-01-01 | 1000 | 2 | 2 | 2 | `NULL` | 1200 | 1000 |
| 1 | 2026-01-02 | 1200 | 1 | 1 | 1 | 1000 | `NULL` | 2200 |
| 2 | 2026-01-01 | 1500 | 1 | 1 | 1 | `NULL` | 1300 | 1500 |
| 2 | 2026-01-02 | 1300 | 2 | 2 | 2 | 1500 | `NULL` | 2800 |
| 3 | 2026-01-01 | 1500 | 1 | 1 | 1 | `NULL` | `NULL` | 1500 |
| 4 | 2026-01-01 | 2000 | 1 | 1 | 1 | `NULL` | `NULL` | 2000 |

## Window Function Reference

| Function | Key Behaviour | Tie / Null Handling |
| :--- | :--- | :--- |
| `ROW_NUMBER` | Sequential integer per row (`1, 2, 3`) | Unique ranks for duplicates; no gaps |
| `RANK` | Rank by order with gaps | Identical ranks for ties; skips next ranks (`1, 2, 2, 4`) |
| `DENSE_RANK` | Rank by order without gaps | Identical ranks for ties; no skipped ranks (`1, 2, 2, 3`) |
| `LAG` | Fetches value from previous row | Returns `NULL` if no preceding row |
| `LEAD` | Fetches value from next row | Returns `NULL` if no following row |
| `CUM_SUM` | Running total via `SUM() OVER (ORDER BY ...)` | Adds current row to sum of previous rows |

---

# SQL: Joins with Duplicates

*Source: Pages 1–2*

## Input Tables (With Duplicates)

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 6 |
| 6 | 6 |
| 7 | 8 |
| 8 | 9 *(in Right / Full Outer examples)* |
| 8 | |

## 1. Inner Join with Duplicates

Shows all matched rows based on common values in both tables (Cartesian product for matching duplicate keys: e.g., two `5`s in A $\times$ one `5` in B = 2 rows; one `6` in A $\times$ two `6`s in B = 2 rows; two `8`s in A $\times$ one `8` in B = 2 rows).

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 8 | 8 |
| 8 | 8 |

## 2. Left Join with Duplicates

All left table rows $\rightarrow$ plus matching right table rows $\rightarrow$ or `NULL` if there is no match (e.g., `7` in Table A has no match in Table B).

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 7 | `NULL` |
| 8 | 8 |
| 8 | 8 |

## 3. Right Join with Duplicates

All right table rows $\rightarrow$ plus matching left table rows $\rightarrow$ if no match in the left table, show `NULL` for the left side (e.g., `9` in Table B has no match in Table A).

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 8 | 8 |
| 8 | 8 |
| `NULL` | 9 |

## 4. Full Outer Join with Duplicates

Combines all matched rows plus unmatched rows from both Table A (`7`) and Table B (`9`).

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 7 | `NULL` |
| 8 | 8 |
| 8 | 8 |
| `NULL` | 9 |

---

# SQL: Joins with NULLs

*Source: Pages 2–3*

## Key Rule for `NULL` in SQL Joins

In SQL, `NULL` is never equal to `NULL` (`NULL = NULL` evaluates to `UNKNOWN`, not `TRUE`). Therefore:
* **`INNER JOIN`** drops all `NULL` rows from both sides.
* **`LEFT JOIN`** preserves `NULL` rows from Table A and pairs them with `NULL` on the right side (it does **not** match them with `NULL` rows in Table B).
* **`RIGHT JOIN`** preserves `NULL` rows from Table B and pairs them with `NULL` on the left side.
* **`FULL OUTER JOIN`** preserves `NULL` rows from both Table A and Table B separately as unmatched rows.

## Input Tables (With NULLs)

* **TABLE A (`id`):** `5, 5, 6, 7, 8, 8, NULL`
* **TABLE B (`id`):** `5, 6, 6, 8, 9, NULL, NULL`

## 1. Inner Join with NULLs

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 8 | 8 |
| 8 | 8 |

## 2. Left Join with NULLs

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 7 | `NULL` |
| 8 | 8 |
| 8 | 8 |
| `NULL` | `NULL` |

## 3. Right Join with NULLs

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 8 | 8 |
| 8 | 8 |
| `NULL` | 9 |
| `NULL` | `NULL` |
| `NULL` | `NULL` |

## 4. Full Outer Join with NULLs

| TABLE A (`id`) | TABLE B (`id`) |
| :--- | :--- |
| 5 | 5 |
| 5 | 5 |
| 6 | 6 |
| 6 | 6 |
| 7 | `NULL` |
| 8 | 8 |
| 8 | 8 |
| `NULL` | 9 |
| `NULL` | `NULL` *(from Table A)* |
| `NULL` | `NULL` *(from Table B - row 1)* |
| `NULL` | `NULL` *(from Table B - row 2)* |