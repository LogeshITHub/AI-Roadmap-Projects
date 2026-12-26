# Project 02 - REFERENCES: Concept-by-Concept (Data Science / Pandas / SQL / IPL)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> link-ஐ திறந்து docs/notebooks-ல பாருங்க -> `analysis.py`-ல அதே technique-ஐ real IPL data-வுல apply பண்ணுங்க -> Study Guide checklist tick பண்ணுங்க.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Data Concepts (Study Guide section 2)

| Concept | Code / GitHub | Docs / course / notebook |
|---|---|---|
| Tidy data (1 row = 1 observation), data types, structured vs unstructured | [wesm/pydata-book](https://github.com/wesm/pydata-book) | [pandas 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html), [Python for Data Analysis](https://wesmckinney.com/book) |
| Missing data mechanisms (MCAR / MAR / MNAR), selection bias, data leakage, cardinality | [KeithGalli/Pandas-Data-Science-Tasks](https://github.com/KeithGalli/Pandas-Data-Science-Tasks) | [pandas Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html), [scikit-learn Imputation](https://scikit-learn.org/stable/modules/impute.html) |

### 1.2 Cleaning Techniques (Study Guide section 3)

| Technique | Code / GitHub | Docs / course |
|---|---|---|
| Drop/fill missing (median, mode, "Unknown", ffill/bfill) | [KeithGalli/Pandas-Data-Science-Tasks](https://github.com/KeithGalli/Pandas-Data-Science-Tasks), [Deepak-L-coder/YBI_IPL_Data_Analysis](https://github.com/Deepak-L-coder/YBI_IPL_Data_Analysis) | [pandas missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html), [Kaggle Learn - Data Cleaning](https://www.kaggle.com/learn/data-cleaning) |
| Drop duplicates, type conversion (`to_numeric(errors="coerce")`), rename, memory optimization (`category` dtype) | [pandas-dev/pandas](https://github.com/pandas-dev/pandas) (`doc/source/user_guide`) | [pandas 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html), [Kaggle Learn - Data Cleaning](https://www.kaggle.com/learn/data-cleaning) |
| Datetime parsing & string cleaning (`.str.*`, `pd.to_datetime`) | [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | [pandas Working with text](https://pandas.pydata.org/docs/user_guide/text.html), [pandas Time series](https://pandas.pydata.org/docs/user_guide/timeseries.html) |
| Outlier detection: IQR rule, z-score; treatment: keep/cap/remove/log transform | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html), [pandas Cookbook](https://pandas.pydata.org/docs/user_guide/cookbook.html) |

### 1.3 NumPy (Study Guide section 4)

| Concept / Technique | Code / GitHub | Docs / tutorial |
|---|---|---|
| `ndarray`, creation, `dtype`, `shape`, `ndim`, `size` | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy: Absolute Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) |
| Indexing, slicing, boolean masking, `np.where`, fancy indexing | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy: Absolute Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) |
| **Broadcasting**, aggregation + axis, vectorization | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) |
| Sorting / `argsort` / `unique`, stacking, random (`default_rng`), linear algebra | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy linalg](https://numpy.org/doc/stable/reference/routines.linalg.html) |

### 1.4 Pandas (Study Guide section 5)

| Area | Code / GitHub | Docs / guide |
|---|---|---|
| Inspection (`head`, `info`, `describe`, `isna`, `nunique`, `value_counts`) | [KeithGalli/Pandas-Data-Science-Tasks](https://github.com/KeithGalli/Pandas-Data-Science-Tasks) | [pandas 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html) |
| Selection: `[]`, `.loc`, `.iloc`, boolean filters | [wesm/pydata-book](https://github.com/wesm/pydata-book) | [pandas Indexing and selecting data](https://pandas.pydata.org/docs/user_guide/indexing.html) |
| Transformation: `assign`, `astype`, `map`, `apply`, `rename`, `drop`, `sort_values`, `rank`, `nlargest` | [KeithGalli/Pandas-Data-Science-Tasks](https://github.com/KeithGalli/Pandas-Data-Science-Tasks) | [pandas 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html) |
| Grouping: `groupby().agg()`, named agg, `transform`, `filter` | [thedatatribune/IPL-Analysis](https://github.com/thedatatribune/IPL-Analysis), [yashoda-krishna/Data-Analysis-in-IPL-Matches](https://github.com/yashoda-krishna/Data-Analysis-in-IPL-Matches) | [pandas Group by](https://pandas.pydata.org/docs/user_guide/groupby.html) |
| Reshaping: `pivot_table`, `crosstab`, `melt`, `stack/unstack`, `explode` | [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | [pandas Reshaping](https://pandas.pydata.org/docs/user_guide/reshaping.html) |
| Combining: `merge` (inner/left/right/outer), `join`, `concat` | [Deepak-L-coder/YBI_IPL_Data_Analysis](https://github.com/Deepak-L-coder/YBI_IPL_Data_Analysis) | [pandas Merge, join, concatenate](https://pandas.pydata.org/docs/user_guide/merging.html) |
| Missing & duplicate handling, `.str` methods, `.dt` accessor, `resample`, `rolling`, `ewm`, `diff`, `shift`, `cumsum` | [wesm/pydata-book](https://github.com/wesm/pydata-book) | [missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html), [text](https://pandas.pydata.org/docs/user_guide/text.html), [timeseries](https://pandas.pydata.org/docs/user_guide/timeseries.html) |
| Stats: `mean/median/std/var/quantile/corr/cov`, Spearman | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [pandas 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html), [SciPy Stats](https://docs.scipy.org/doc/scipy/reference/stats.html) |
| Copy-on-write, SettingWithCopy, index alignment | [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | [pandas Indexing guide](https://pandas.pydata.org/docs/user_guide/indexing.html) |

### 1.5 SQL (Study Guide section 6)

| Clause / Pattern | Practice (runnable) | Docs / tutorial |
|---|---|---|
| `SELECT`, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT` | [SQLBolt interactive tutorial](https://sqlbolt.com), [Mode SQL Tutorial](https://mode.com/sql-tutorial/) | [SQLite SELECT](https://www.sqlite.org/lang_select.html) |
| `JOIN` (INNER/LEFT/RIGHT/FULL), subquery, CTE (`WITH`), `CASE WHEN`, `DISTINCT`/`NULL`/`COALESCE` | [Mode SQL Tutorial](https://mode.com/sql-tutorial/), [SQLBolt](https://sqlbolt.com) | [SQLite SELECT](https://www.sqlite.org/lang_select.html) |
| Window functions (`RANK() OVER (PARTITION BY ... ORDER BY ...)`, running totals) | [Mode SQL Tutorial](https://mode.com/sql-tutorial/) | [SQLite Window Functions](https://www.sqlite.org/windowfunctions.html) |
| SQL logical execution order (`FROM -> WHERE -> GROUP BY -> HAVING -> SELECT -> ORDER BY -> LIMIT`) | - | [SQLite SELECT](https://www.sqlite.org/lang_select.html), [Mode SQL Tutorial](https://mode.com/sql-tutorial/) |

### 1.6 Feature Engineering (Study Guide section 7)

| Technique | Code / GitHub | Docs / course |
|---|---|---|
| Derived columns, binary flags, ratios, binning (`pd.cut`), datetime features, aggregation features | [beingpratheek/IPL-win-probability-predictor](https://github.com/beingpratheek/IPL-win-probability-predictor), [ImmortalShubham/IPL-Intelligence-Engine](https://github.com/ImmortalShubham/IPL-Intelligence-Engine) | [Kaggle Learn - Feature Engineering](https://www.kaggle.com/learn/feature-engineering), [pandas Cookbook](https://pandas.pydata.org/docs/user_guide/cookbook.html) |
| Encoding (one-hot, ordinal, target encoding + leakage risk), scaling (standardization, min-max) | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html), [scikit-learn Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html), [scikit-learn Pipelines](https://scikit-learn.org/stable/modules/compose.html) |

### 1.7 Visualization (Study Guide section 8)

| Chart / Technique | Code / GitHub | Docs / gallery |
|---|---|---|
| Bar / barh, line, histogram / KDE, box / violin, scatter, heatmap, pie / donut, stacked area | [KeithGalli/Pandas-Data-Science-Tasks](https://github.com/KeithGalli/Pandas-Data-Science-Tasks) | [Kaggle Learn - Data Visualization](https://www.kaggle.com/learn/data-visualization), [Matplotlib galleries](https://matplotlib.org/stable/gallery/index.html) |
| Matplotlib essentials: `subplots`, titles/labels, legend, grid, `tight_layout`, `savefig(dpi=)`, headless `Agg` | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | [Matplotlib tutorials](https://matplotlib.org/stable/tutorials/index.html), [pandas Visualization](https://pandas.pydata.org/docs/user_guide/visualization.html) |
| Statistical plots (distributions, pairplots, correlation heatmaps) | [Deepak-L-coder/YBI_IPL_Data_Analysis](https://github.com/Deepak-L-coder/YBI_IPL_Data_Analysis) | [Seaborn example gallery](https://seaborn.pydata.org/examples/index.html) |

### 1.8 Statistics for Data Science + Other Tools (Study Guide sections 9-10)

| Concept / Tool | Code / GitHub | Docs / tutorial |
|---|---|---|
| Mean vs median, variance/std, IQR, percentiles, Pearson vs Spearman, confounders, Simpson's paradox | [wesm/pydata-book](https://github.com/wesm/pydata-book) | [SciPy Stats](https://docs.scipy.org/doc/scipy/reference/stats.html), [Seeing Theory](https://seeing-theory.brown.edu), [pandas 10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html) |
| Spark (big data) | [apache/spark](https://github.com/apache/spark), [darshilparmar/ipl-data-analysis-apache-spark-project](https://github.com/darshilparmar/ipl-data-analysis-apache-spark-project) | [PySpark docs](https://spark.apache.org/docs/latest/api/python/) |
| Polars (fast DataFrame) | [pola-rs/polars](https://github.com/pola-rs/polars) | [Polars docs](https://pola.rs) |
| DuckDB (in-process SQL analytics) | [duckdb/duckdb](https://github.com/duckdb/duckdb) | [DuckDB docs](https://duckdb.org/docs/) |
| Data validation (Great Expectations) | [fivetran/great_expectations](https://github.com/fivetran/great_expectations) | [Great Expectations docs](https://docs.greatexpectations.io/docs/) |
| Dashboards (Power BI / Tableau) | - | [Kaggle Learn - Data Visualization](https://www.kaggle.com/learn/data-visualization) |

> **Common mistakes & Self-test** (Study Guide sections 11-12): answer them, then verify with the docs above (especially `loc` vs `iloc`, `WHERE` vs `HAVING`, leakage in scaling/encoding).

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [KeithGalli/Pandas-Data-Science-Tasks](https://github.com/KeithGalli/Pandas-Data-Science-Tasks) | 3 real Pandas tasks: load, clean, groupby, merge, sales analysis |
| Beginner | [wesm/pydata-book](https://github.com/wesm/pydata-book) | "Python for Data Analysis" code: pandas, missing data, aggregation |
| Beginner | [mrdbourke/zero-to-mastery-ml](https://github.com/mrdbourke/zero-to-mastery-ml) | NumPy, Pandas, Matplotlib, EDA workflow |
| Beginner | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | Data preparation, EDA, visualization lessons |
| Intermediate | [thedatatribune/IPL-Analysis](https://github.com/thedatatribune/IPL-Analysis) | IPL EDA: team/player/season insights |
| Intermediate | [Deepak-L-coder/YBI_IPL_Data_Analysis](https://github.com/Deepak-L-coder/YBI_IPL_Data_Analysis) | IPL data cleaning + charts + insights |
| Intermediate | [yashoda-krishna/Data-Analysis-in-IPL-Matches](https://github.com/yashoda-krishna/Data-Analysis-in-IPL-Matches) | IPL match analysis using pandas |
| Intermediate | [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | Official repo: `doc/source/user_guide` for real API patterns/performance |
| Advanced | [darshilparmar/ipl-data-analysis-apache-spark-project](https://github.com/darshilparmar/ipl-data-analysis-apache-spark-project) | Same IPL analysis scaled with Apache Spark |
| Advanced | [beingpratheek/IPL-win-probability-predictor](https://github.com/beingpratheek/IPL-win-probability-predictor) | IPL analysis extended to ML prediction + web app |
| Advanced | [ImmortalShubham/IPL-Intelligence-Engine](https://github.com/ImmortalShubham/IPL-Intelligence-Engine) | IPL intelligence/analytics project (community) |

---

## 3. OTHER SOURCES

- **Dataset:** IPL Complete Dataset 2008-2020 - https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020 (open the **Notebooks** tab -> hundreds of real IPL analysis notebooks)
- **Kaggle Learn:** [Pandas](https://www.kaggle.com/learn/pandas) | [Data Cleaning](https://www.kaggle.com/learn/data-cleaning) | [Data Visualization](https://www.kaggle.com/learn/data-visualization) | [Feature Engineering](https://www.kaggle.com/learn/feature-engineering)
- **pandas user guide:** [10 minutes](https://pandas.pydata.org/docs/user_guide/10min.html) | [Indexing](https://pandas.pydata.org/docs/user_guide/indexing.html) | [GroupBy](https://pandas.pydata.org/docs/user_guide/groupby.html) | [Merging](https://pandas.pydata.org/docs/user_guide/merging.html) | [Reshaping](https://pandas.pydata.org/docs/user_guide/reshaping.html) | [Missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html) | [Text](https://pandas.pydata.org/docs/user_guide/text.html) | [Time series](https://pandas.pydata.org/docs/user_guide/timeseries.html) | [Visualization](https://pandas.pydata.org/docs/user_guide/visualization.html) | [Cookbook](https://pandas.pydata.org/docs/user_guide/cookbook.html)
- **NumPy:** [Absolute Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) | [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) | [linalg](https://numpy.org/doc/stable/reference/routines.linalg.html)
- **SQL:** [SQLBolt](https://sqlbolt.com) | [Mode SQL Tutorial](https://mode.com/sql-tutorial/) | [SQLite SELECT](https://www.sqlite.org/lang_select.html) | [SQLite Window Functions](https://www.sqlite.org/windowfunctions.html)
- **Matplotlib:** [Galleries](https://matplotlib.org/stable/gallery/index.html) | [Tutorials](https://matplotlib.org/stable/tutorials/index.html) | **Seaborn:** https://seaborn.pydata.org/examples/index.html
- **YouTube:** Keith Galli - https://www.youtube.com/@KeithGalli | StatQuest - https://www.youtube.com/@statquest
- **Book:** *Python for Data Analysis* (Wes McKinney) - https://wesmckinney.com/book

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Function-based pipeline structure (`df.pipe()` / small helper functions).
2. Missing-value handling per column (drop vs median vs "Unknown").
3. SQL queries run on pandas DataFrames via `sqlite3`.
4. Chart choice: bar for categories, line for time, histogram for distribution, scatter for relationship.
5. How insights are written: number + reason + caveat (not just "nice chart").

## 5. FIND MORE YOURSELF
- Kaggle search: `IPL analysis`, `IPL 2023 EDA`, `cricket data analysis`, `pandas data cleaning`
- GitHub search: `ipl data analysis python`, `cricket analytics pandas`, `exploratory data analysis notebook`
