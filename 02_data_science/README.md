# Project 02 - IPL Match Analysis Pipeline (Data Science)

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Take a messy CSV and turn it into a clean, queryable, visualized analysis - covering the full data-science workflow.

## Concepts covered
- **NumPy:** arrays, vectorized math, `np.where`, sorting/argsort
- **Pandas:** `read_csv`, `DataFrame`, `Series`, `head/info/describe`, selection, filtering, `groupby.agg`, `value_counts`, `sort_values`, `pd.crosstab`
- **Data cleaning:** missing values (`isna`, `fillna`), duplicates (`drop_duplicates`), type conversion (`pd.to_numeric`)
- **Feature engineering:** new columns (`total_runs`, `margin`, `close_match`, `toss_winner_won`)
- **SQL:** create a `sqlite3` DB from the DataFrame, run `GROUP BY`, `ORDER BY`, `JOIN`-style logic, read back with `pd.read_sql_query`
- **Statistics:** averages, win percentages, correlation (`corr`)
- **Visualization:** bar chart, line chart, pie chart (`matplotlib`, saved as PNG)
- **Insights:** automatic top-team / top-player / close-match / toss analysis
- **Workflow:** reproducible script, saved outputs, printed report

## Files
- `data/ipl_matches.csv` - intentionally messy sample data (1 duplicate row + 1 missing venue)
- `analysis.py` - the complete pipeline
- `requirements.txt`
- `outputs/` - charts created when you run it

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python analysis.py
```

## Pipeline steps in `analysis.py`
1. Load + inspect (`shape`, `info`, `describe`, missing counts)
2. Clean (drop duplicate, fill missing, fix dtypes)
3. Feature engineering
4. SQL analysis with `sqlite3`
5. Pandas groupby analysis
6. Charts saved into `outputs/`
7. Printed insights summary

## Your Turn
1. Replace the CSV with the real IPL dataset (Kaggle) and rerun - does the code still work?
2. Add: "Which team wins most when chasing?" and "Top 5 venues by average total runs".
3. Add a chart: home-team vs away-team win comparison (pick a home venue per team).
4. Add a `--team MI` argument that prints only that team's summary.
5. Write your own 3 insights from the output.

## Interview questions
- How do you handle missing values? When to drop vs fill?
- Difference between SQL `GROUP BY` and Pandas `groupby`?
- What is feature engineering? Give an example from this project.
