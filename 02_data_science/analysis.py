"""Project 02 - IPL Match Analysis Pipeline (Data Science)
======================================================
Covers: pandas, numpy, cleaning, feature engineering, SQL (sqlite3),
groupby, correlation, matplotlib charts, automated insights.

Run: python analysis.py
Outputs: outputs/*.png
"""

import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend: save plots to files, do not open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "ipl_matches.csv"
OUT_DIR = ROOT / "outputs"


def section(title: str):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


# ------------------------------------------------------------
# 1. LOAD + INSPECT
# ------------------------------------------------------------
def load_data() -> pd.DataFrame:
    section("1. LOAD + INSPECT")
    df = pd.read_csv(DATA_FILE)
    print(f"shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nfirst 3 rows:")
    print(df.head(3).to_string(index=False))
    print("\ncolumn types:")
    print(df.dtypes.to_string())
    print("\nmissing values per column (before cleaning):")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())
    return df


# ------------------------------------------------------------
# 2. CLEAN
# ------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    section("2. CLEAN")
    before = len(df)

    # duplicates
    df = df.drop_duplicates().copy()
    print(f"removed duplicate rows: {before - len(df)}")

    # missing values
    df["venue"] = df["venue"].fillna("Unknown")
    df["player_of_match"] = df["player_of_match"].fillna("Not Awarded")

    # type conversion (strings -> numbers), bad values become NaN then filled
    for col in ["season", "runs_team1", "runs_team2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["runs_team1"] = df["runs_team1"].fillna(df["runs_team1"].median())
    df["runs_team2"] = df["runs_team2"].fillna(df["runs_team2"].median())
    df["season"] = df["season"].astype(int)

    print(f"clean shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("missing values left:", int(df.isna().sum().sum()))
    return df


# ------------------------------------------------------------
# 3. FEATURE ENGINEERING (vectorized with numpy/pandas)
# ------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    section("3. FEATURE ENGINEERING")
    df["total_runs"] = df["runs_team1"] + df["runs_team2"]
    df["margin"] = (df["runs_team1"] - df["runs_team2"]).abs()
    df["close_match"] = np.where(df["margin"] <= 10, "Yes", "No")
    df["toss_winner_won"] = np.where(df["toss_winner"] == df["winner"], "Yes", "No")
    print("new columns added: total_runs, margin, close_match, toss_winner_won")
    print(df[["match_id", "winner", "total_runs", "margin", "close_match", "toss_winner_won"]]
          .head(5).to_string(index=False))
    return df


# ------------------------------------------------------------
# 4. SQL ANALYSIS (sqlite3 in-memory database)
# ------------------------------------------------------------
def sql_analysis(df: pd.DataFrame):
    section("4. SQL ANALYSIS (sqlite3)")
    conn = sqlite3.connect(":memory:")
    df.to_sql("matches", conn, index=False, if_exists="replace")

    queries = {
        "Most wins": """
            SELECT winner, COUNT(*) AS wins
            FROM matches
            GROUP BY winner
            ORDER BY wins DESC
            LIMIT 5
        """,
        "Wins by toss decision (when toss winner also won)": """
            SELECT toss_decision, COUNT(*) AS wins
            FROM matches
            WHERE toss_winner_won = 'Yes'
            GROUP BY toss_decision
            ORDER BY wins DESC
        """,
        "Average total runs by venue": """
            SELECT venue, ROUND(AVG(total_runs), 1) AS avg_total_runs, COUNT(*) AS matches
            FROM matches
            GROUP BY venue
            ORDER BY avg_total_runs DESC
        """,
    }

    results = {}
    for name, sql in queries.items():
        result = pd.read_sql_query(sql, conn)
        results[name] = result
        print(f"\n-- {name} --")
        print(result.to_string(index=False))

    conn.close()
    return results


# ------------------------------------------------------------
# 5. PANDAS GROUPBY + STATISTICS
# ------------------------------------------------------------
def pandas_analysis(df: pd.DataFrame):
    section("5. PANDAS GROUPBY + STATISTICS")
    wins = df["winner"].value_counts()
    print("wins per team:")
    print(wins.to_string())

    top_players = df["player_of_match"].value_counts().head(5)
    print("\ntop 5 Player-of-the-Match winners:")
    print(top_players.to_string())

    season_stats = df.groupby("season").agg(
        matches=("match_id", "count"),
        avg_total_runs=("total_runs", "mean"),
        close_matches=("close_match", lambda s: (s == "Yes").sum()),
    )
    season_stats["avg_total_runs"] = season_stats["avg_total_runs"].round(1)
    print("\nseason summary:")
    print(season_stats.to_string())

    toss_table = pd.crosstab(df["toss_decision"], df["toss_winner_won"])
    print("\ntoss decision vs toss winner won:")
    print(toss_table.to_string())

    # correlation: does a bigger first-innings score mean a bigger win margin?
    corr = df["runs_team1"].corr(df["margin"])
    print(f"\ncorrelation between runs_team1 and margin: {corr:.3f}")

    return wins, top_players, season_stats


# ------------------------------------------------------------
# 6. VISUALIZATION
# ------------------------------------------------------------
def make_charts(df: pd.DataFrame, wins: pd.Series, season_stats: pd.DataFrame):
    section("6. CHARTS (saved to outputs/)")
    OUT_DIR.mkdir(exist_ok=True)

    # chart 1: bar chart - wins per team
    fig, ax = plt.subplots(figsize=(8, 4))
    wins_sorted = wins.sort_values(ascending=True)
    ax.barh(wins_sorted.index, wins_sorted.values, color="#4C72B0")
    ax.set_title("Wins per Team")
    ax.set_xlabel("Wins")
    for i, v in enumerate(wins_sorted.values):
        ax.text(v + 0.05, i, str(v), va="center")
    fig.tight_layout()
    path1 = OUT_DIR / "wins_per_team.png"
    fig.savefig(path1, dpi=120)
    plt.close(fig)
    print("saved", path1.name)

    # chart 2: line chart - average total runs per season
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(season_stats.index.astype(str), season_stats["avg_total_runs"],
            marker="o", color="#DD8452")
    ax.set_title("Average Total Runs per Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Average total runs")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path2 = OUT_DIR / "avg_runs_per_season.png"
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    print("saved", path2.name)

    # chart 3: pie chart - toss decision share
    fig, ax = plt.subplots(figsize=(5, 5))
    counts = df["toss_decision"].value_counts()
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
           colors=["#55A868", "#C44E52"])
    ax.set_title("Toss Decision Share")
    fig.tight_layout()
    path3 = OUT_DIR / "toss_decision.png"
    fig.savefig(path3, dpi=120)
    plt.close(fig)
    print("saved", path3.name)


# ------------------------------------------------------------
# 7. AUTOMATED INSIGHTS
# ------------------------------------------------------------
def print_insights(df: pd.DataFrame, wins: pd.Series, top_players: pd.Series):
    section("7. INSIGHTS")
    best_team = wins.idxmax()
    best_player = top_players.idxmax()
    close_share = (df["close_match"] == "Yes").mean() * 100
    toss_win_share = (df["toss_winner_won"] == "Yes").mean() * 100
    print(f"- Team with most wins: {best_team} ({wins.max()} wins)")
    print(f"- Most Player-of-the-Match awards: {best_player} ({top_players.max()})")
    print(f"- Close matches (margin <= 10 runs): {close_share:.1f}% of matches")
    print(f"- Toss winner also won the match: {toss_win_share:.1f}% of matches")
    print(f"- Highest scoring match: {df['total_runs'].max()} runs "
          f"(match_id {df.loc[df['total_runs'].idxmax(), 'match_id']})")


def main():
    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    sql_analysis(df)
    wins, top_players, season_stats = pandas_analysis(df)
    make_charts(df, wins, season_stats)
    print_insights(df, wins, top_players)
    print("\nDone. Next: Project 03 - Machine Learning.")


if __name__ == "__main__":
    main()
