# Project 02 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### Data Science: NumPy, Pandas, Cleaning, SQL, Visualization

> Companions: `README.md`, `REFERENCES.md`, `analysis.py`.

---

## 1. CONCEPT MAP
```
Data Science workflow
 ├── 1. Acquisition: CSV/Excel/JSON/SQL/API, data types, tidy data
 ├── 2. Cleaning: missing, duplicates, outliers, types, text normalization
 ├── 3. EDA: univariate -> bivariate -> multivariate, groupby, crosstab, correlation
 ├── 4. Feature Engineering: derived, datetime, binning, aggregation, encoding, scaling
 ├── 5. Querying: SQL (SELECT, JOIN, GROUP BY, window functions, CTE)
 ├── 6. Visualization: chart selection, matplotlib, narrative
 └── 7. Insight + communication: reproducibility, reports, caveats
```

---

## 2. DATA CONCEPTS
| Concept | What to know |
|---|---|
| Tidy data | 1 row = 1 observation, 1 column = 1 variable, 1 table = 1 unit |
| Data types | numeric (discrete/continuous), categorical (nominal/ordinal), text, datetime, boolean |
| Structured vs unstructured | tables / text-images-audio |
| Missing data mechanisms | MCAR (random), MAR (depends on other cols), MNAR (depends on missing value itself) |
| Selection & sampling bias | data does not represent the target population |
| Data leakage | using information at train time that won't be available at prediction time |
| Cardinality | number of unique values in a categorical column (high cardinality = hard) |

---

## 3. CLEANING TECHNIQUES
| Technique | When to use | How (pandas) |
|---|---|---|
| Drop missing rows | few missing, MCAR | `df.dropna()` |
| Fill numeric | median (robust) / mean | `df[col].fillna(df[col].median())` |
| Fill categorical | mode / "Unknown" | `fillna("Unknown")` |
| Forward/backward fill | time series | `ffill()` / `bfill()` |
| Drop duplicates | duplicate records | `df.drop_duplicates()` |
| Type conversion | numbers stored as text | `pd.to_numeric(errors="coerce")`, `astype(int)` |
| Datetime parsing | date strings | `pd.to_datetime(df["date"])` |
| Text cleaning | casing, whitespace, punctuation | `.str.lower()`, `.str.strip()`, `.str.replace(regex)` |
| Outlier detection (IQR) | skewed data | `< Q1−1.5IQR` or `> Q3+1.5IQR` |
| Outlier detection (z-score) | ~normal data | `\|z\| > 3` |
| Outlier treatment | keep / cap / remove / transform (log) | `df[col].clip(lower, upper)`, `np.log1p` |
| Rename columns | consistency | `df.rename(columns={...})` |
| Memory optimization | big data | `category` dtype, downcast ints |

---

## 4. NUMPY - CONCEPTS & TECHNIQUES
| Concept | Note |
|---|---|
| `ndarray` | homogeneous n-dim array, `dtype`, `shape`, `ndim`, `size` |
| Creation | `np.array`, `zeros`, `ones`, `arange`, `linspace`, `random.default_rng()` |
| Indexing/slicing | `a[0]`, `a[1:3]`, `a[:, 0]`, step `a[::-1]` |
| Boolean masking | `a[a > 5]`, `np.where(cond, x, y)` |
| Fancy indexing | `a[[0, 2, 4]]` |
| **Broadcasting** | `(n,1) * (1,m)` -> `(n,m)` without loops |
| Aggregation + axis | `sum(axis=0)` column-wise, `axis=1` row-wise |
| Vectorization | whole-array ops in C -> much faster than Python loops |
| Sorting | `np.sort`, `np.argsort` (indices), `np.unique` |
| Stacking | `np.vstack`, `np.hstack`, `np.concatenate` |
| Random | `rng.random`, `rng.normal`, `rng.integers`, `rng.permutation`, `rng.choice` |
| Linear algebra | `@`, `np.dot`, `np.linalg.norm`, `solve`, `svd` |

---

## 5. PANDAS - CONCEPTS & TECHNIQUES
| Area | Methods |
|---|---|
| Inspection | `head`, `tail`, `info`, `describe`, `shape`, `columns`, `dtypes`, `isna().sum()`, `nunique`, `value_counts` |
| Selection | `df["col"]`, `df[["a","b"]]`, `df.loc[label_mask, cols]`, `df.iloc[rows, cols]`, boolean filter `df[df.x > 5]` |
| Transformation | `assign`, `astype`, `replace`, `map`, `apply`, `rename`, `drop` |
| Sorting/ranking | `sort_values`, `rank`, `nlargest`, `nsmallest` |
| Grouping | `groupby(...).agg(...)`, named agg `agg(avg=("col","mean"))`, `transform`, `filter`, `size`, `count` |
| Reshaping | `pivot_table`, `crosstab`, `melt`, `stack/unstack`, `explode` |
| Combining | `merge` (SQL-like: inner/left/right/outer), `join`, `concat(axis=0/1)` |
| Missing | `isna`, `notna`, `fillna`, `dropna`, `interpolate` |
| Duplicates | `duplicated`, `drop_duplicates(subset=...)` |
| Strings | `.str.lower/contains/replace/split/extract/len` |
| Datetime | `pd.to_datetime`, `.dt.year/month/dayofweek`, `resample("M")`, `rolling(window).mean()` |
| Apply/window | `rolling`, `expanding`, `ewm`, `diff`, `shift`, `cumsum` |
| Stats | `mean/median/std/var/quantile/corr/cov`, `corr(method="spearman")` |

**Important pandas ideas:** copy-on-write & SettingWithCopy, `.copy()` after filtering, index alignment in operations, `inplace` is usually avoidable.

---

## 6. SQL - CONCEPTS & QUERY PATTERNS
| Clause | Purpose | Example |
|---|---|---|
| `SELECT` | columns / expressions / aliases | `SELECT winner, COUNT(*) AS wins` |
| `WHERE` | row filter | `WHERE season = 2023` |
| `GROUP BY` + aggregates | per-group summary (`COUNT, SUM, AVG, MIN, MAX`) | `GROUP BY winner` |
| `HAVING` | filter groups (after aggregation) | `HAVING COUNT(*) > 2` |
| `ORDER BY` | sort (`ASC/DESC`) | `ORDER BY wins DESC` |
| `LIMIT` | top-N | `LIMIT 5` |
| `JOIN` | combine tables (`INNER, LEFT, RIGHT, FULL`) | `ON a.id = b.id` |
| Subquery / CTE | nested query / `WITH x AS (...)` | readable multi-step SQL |
| `CASE WHEN` | conditional column | `CASE WHEN margin <= 10 THEN 'close' ELSE 'normal' END` |
| Window functions | running totals, rank per group | `RANK() OVER (PARTITION BY season ORDER BY runs DESC)` |
| `DISTINCT` / `NULL` | unique values / missing handling (`IS NULL`, `COALESCE`) | `COALESCE(venue, 'Unknown')` |

Execution order (logical): `FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT`.

---

## 7. FEATURE ENGINEERING TECHNIQUES
| Technique | Example |
|---|---|
| Derived columns | `total_runs = runs_team1 + runs_team2`, `margin = abs(a−b)` |
| Binary flags | `close_match`, `toss_winner_won` |
| Ratios | win %, strike rate |
| Binning | `pd.cut(age, bins=[0,18,35,60,100])` |
| Datetime features | year, month, day of week, hour, is_weekend |
| Aggregation features | team's average score, player's total wins |
| Encoding | one-hot `pd.get_dummies`, ordinal mapping, target encoding (careful: leakage) |
| Scaling | standardization / min-max (needed for distance-based models) |

---

## 8. VISUALIZATION - TECHNIQUES
| Chart | Use for | Avoid when |
|---|---|---|
| Bar / barh | compare categories | many categories (>15) |
| Line | trend over time | unordered categories |
| Histogram / KDE | distribution of one numeric var | tiny data |
| Box / violin | distribution + outliers by group | too many groups |
| Scatter | relation between 2 numeric vars | overplotting (use alpha/sample) |
| Heatmap | correlation matrix, matrix data | unlabeled cells |
| Pie / donut | part-to-whole (≤5 slices) | many slices, comparison |
| Stacked area | composition over time | hard to read exact values |

Matplotlib essentials: `fig, ax = plt.subplots()`, `ax.plot/bar/scatter/hist`, `set_title/xlabel/ylabel`, `legend`, `grid`, `tight_layout`, `savefig(dpi=)`, `matplotlib.use("Agg")` for headless.

---

## 9. STATISTICS FOR DATA SCIENCE
- Mean vs median (outlier sensitivity), mode for categories.
- Variance/std, IQR, percentiles.
- **Pearson** correlation (linear) vs **Spearman** (monotonic, rank-based).
- Group comparison: averages, win rates, crosstabs.
- Beware: small sample sizes, confounding variables, Simpson's paradox.

---

## 10. OTHER TOOLS (know the names)
Spark (big data), Polars (fast DataFrame), DuckDB (in-process SQL analytics), Dask (parallel pandas), Power BI / Tableau (dashboards), Great Expectations (data validation).

---

## 11. COMMON MISTAKES
1. Dropping missing values without checking how many / why.
2. Using `.fillna(mean)` on skewed data (median is safer).
3. Chaining assignments without `.copy()` (SettingWithCopyWarning).
4. Aggregating before cleaning duplicates.
5. Confusing `loc` (labels) and `iloc` (positions).
6. Pie charts with 12 slices.
7. Correlation -> "causes" conclusion.
8. Not documenting data source / filters for reproducibility.

---

## 12. SELF-TEST
1. When do you use `HAVING` vs `WHERE`?
2. Difference between `loc` and `iloc`? Give an example.
3. How do you detect duplicates and missing values in pandas?
4. What is broadcasting? Give a `(n,1)+(m,)` example.
5. Name 3 outlier detection methods and when each fits.
6. Which chart for: (a) monthly sales trend (b) top 5 teams (c) distribution of runs?
7. What is the logical order of SQL clauses?
8. Where does data leakage happen in feature engineering?

## 13. MASTERY CHECKLIST
- [ ] I can build a full pandas pipeline: load → inspect → clean → feature engineer → groupby → visualize → insights
- [ ] I can write NumPy vectorized code (no Python loops for math)
- [ ] I can write 10+ SQL query patterns incl. GROUP BY, JOIN, subquery
- [ ] I can choose the right chart for a given question
- [ ] I know how to detect and treat missing values, duplicates, outliers
- [ ] I can load real IPL data and reproduce/expand `analysis.py`
- [ ] I completed all "Your Turn" tasks
