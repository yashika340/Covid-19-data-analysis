"""
============================================================
COVID-19 DATA ANALYSIS PROJECT
============================================================
Author : (Your Name)
Purpose: End-to-end analysis of COVID-19 case data covering
         data cleaning, exploratory data analysis (EDA),
         trend analysis, and visualization.

Run:     python analysis.py
Output:  Charts saved to ./output/  and a summary report
         printed to the console + saved as output/summary_report.txt
============================================================
"""

import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
DATA_PATH = os.path.join("data", "covid_data.csv")
OUTPUT_DIR = "output"
TOP_N = 10

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------------
# 1. DATA LOADING
# ------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    print(f"[1/6] Loading data from '{path}' ...")
    df = pd.read_csv(path, parse_dates=["Date"])
    print(f"      Loaded {len(df):,} rows and {df.shape[1]} columns.")
    return df


# ------------------------------------------------------------------
# 2. DATA CLEANING
# ------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Cleaning data ...")
    before = len(df)

    # Drop exact duplicate rows
    df = df.drop_duplicates()

    # Sort for correct interpolation order
    df = df.sort_values(["Country", "Date"])

    # Fill missing daily new-case values via country-wise interpolation
    df["New_Cases"] = (
        df.groupby("Country")["New_Cases"]
        .apply(lambda s: s.interpolate(method="linear").fillna(0))
        .reset_index(drop=True)
    )

    # Clip any negative values that can occur from data corrections
    numeric_cols = ["Confirmed", "Deaths", "Recovered", "Active", "New_Cases", "New_Deaths"]
    for col in numeric_cols:
        df[col] = df[col].clip(lower=0)

    df = df.reset_index(drop=True)
    print(f"      Rows before: {before:,} | after: {len(df):,} | duplicates removed: {before - len(df):,}")
    return df


# ------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ------------------------------------------------------------------
def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    print("[3/6] Engineering derived metrics (death rate, recovery rate, 7-day averages) ...")
    df["Death_Rate_%"] = (df["Deaths"] / df["Confirmed"].replace(0, pd.NA) * 100).fillna(0).round(2)
    df["Recovery_Rate_%"] = (df["Recovered"] / df["Confirmed"].replace(0, pd.NA) * 100).fillna(0).round(2)
    df["Cases_per_Million"] = (df["Confirmed"] / df["Population"] * 1_000_000).round(2)

    df["New_Cases_7d_avg"] = (
        df.groupby("Country")["New_Cases"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
        .round(1)
    )
    df["New_Deaths_7d_avg"] = (
        df.groupby("Country")["New_Deaths"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
        .round(1)
    )
    return df


# ------------------------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS / SUMMARY STATS
# ------------------------------------------------------------------
def generate_summary(df: pd.DataFrame) -> str:
    print("[4/6] Generating summary statistics ...")
    latest_date = df["Date"].max()
    latest = df[df["Date"] == latest_date]

    total_confirmed = latest["Confirmed"].sum()
    total_deaths = latest["Deaths"].sum()
    total_recovered = latest["Recovered"].sum()
    global_death_rate = round(total_deaths / total_confirmed * 100, 2)

    top_confirmed = latest.nlargest(TOP_N, "Confirmed")[["Country", "Confirmed"]]
    top_deaths = latest.nlargest(TOP_N, "Deaths")[["Country", "Deaths"]]
    top_death_rate = latest.nlargest(TOP_N, "Death_Rate_%")[["Country", "Death_Rate_%"]]

    lines = []
    lines.append("=" * 60)
    lines.append("COVID-19 DATA ANALYSIS - SUMMARY REPORT")
    lines.append("=" * 60)
    lines.append(f"Data range      : {df['Date'].min().date()} to {df['Date'].max().date()}")
    lines.append(f"Countries covered: {df['Country'].nunique()}")
    lines.append("")
    lines.append(f"GLOBAL TOTALS (as of {latest_date.date()})")
    lines.append(f"  Confirmed cases : {total_confirmed:,}")
    lines.append(f"  Deaths          : {total_deaths:,}")
    lines.append(f"  Recovered       : {total_recovered:,}")
    lines.append(f"  Global death rate: {global_death_rate}%")
    lines.append("")
    lines.append(f"TOP {TOP_N} COUNTRIES BY CONFIRMED CASES")
    lines.append(top_confirmed.to_string(index=False))
    lines.append("")
    lines.append(f"TOP {TOP_N} COUNTRIES BY DEATHS")
    lines.append(top_deaths.to_string(index=False))
    lines.append("")
    lines.append(f"TOP {TOP_N} COUNTRIES BY DEATH RATE (%)")
    lines.append(top_death_rate.to_string(index=False))
    lines.append("=" * 60)

    report = "\n".join(lines)
    print(report)
    return report


# ------------------------------------------------------------------
# 5. VISUALIZATIONS
# ------------------------------------------------------------------
def plot_global_trend(df: pd.DataFrame):
    global_daily = df.groupby("Date")[["New_Cases", "New_Deaths"]].sum().reset_index()
    global_daily["New_Cases_7d"] = global_daily["New_Cases"].rolling(7).mean()
    global_daily["New_Deaths_7d"] = global_daily["New_Deaths"].rolling(7).mean()

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(global_daily["Date"], global_daily["New_Cases"], alpha=0.3, color="steelblue", label="Daily new cases")
    axes[0].plot(global_daily["Date"], global_daily["New_Cases_7d"], color="steelblue", linewidth=2, label="7-day average")
    axes[0].set_title("Global Daily New COVID-19 Cases")
    axes[0].set_ylabel("New Cases")
    axes[0].legend()

    axes[1].plot(global_daily["Date"], global_daily["New_Deaths"], alpha=0.3, color="firebrick", label="Daily new deaths")
    axes[1].plot(global_daily["Date"], global_daily["New_Deaths_7d"], color="firebrick", linewidth=2, label="7-day average")
    axes[1].set_title("Global Daily New COVID-19 Deaths")
    axes[1].set_ylabel("New Deaths")
    axes[1].set_xlabel("Date")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "01_global_daily_trend.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved: {path}")


def plot_top_countries_bar(df: pd.DataFrame):
    latest = df[df["Date"] == df["Date"].max()]
    top = latest.nlargest(TOP_N, "Confirmed").sort_values("Confirmed")

    plt.figure(figsize=(11, 7))
    bars = plt.barh(top["Country"], top["Confirmed"], color=sns.color_palette("Blues_r", len(top)))
    plt.title(f"Top {TOP_N} Countries by Total Confirmed Cases")
    plt.xlabel("Confirmed Cases")
    for bar, value in zip(bars, top["Confirmed"]):
        plt.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value:,.0f}", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "02_top_countries_confirmed.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved: {path}")


def plot_country_trends(df: pd.DataFrame, countries=None):
    if countries is None:
        latest = df[df["Date"] == df["Date"].max()]
        countries = latest.nlargest(5, "Confirmed")["Country"].tolist()

    plt.figure(figsize=(13, 7))
    for country in countries:
        subset = df[df["Country"] == country]
        plt.plot(subset["Date"], subset["New_Cases_7d_avg"], label=country, linewidth=2)

    plt.title("7-Day Average of New Cases — Top 5 Countries")
    plt.xlabel("Date")
    plt.ylabel("New Cases (7-day avg)")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_country_case_trends.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved: {path}")


def plot_death_rate_comparison(df: pd.DataFrame):
    latest = df[df["Date"] == df["Date"].max()]
    ordered = latest.sort_values("Death_Rate_%", ascending=False)

    plt.figure(figsize=(12, 7))
    sns.barplot(data=ordered, y="Country", x="Death_Rate_%", hue="Country", palette="Reds_r", legend=False)
    plt.title("Death Rate (%) by Country — Latest Snapshot")
    plt.xlabel("Death Rate (%)")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04_death_rate_by_country.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved: {path}")


def plot_correlation_heatmap(df: pd.DataFrame):
    cols = ["Confirmed", "Deaths", "Recovered", "Active", "New_Cases", "New_Deaths",
            "Death_Rate_%", "Recovery_Rate_%", "Cases_per_Million"]
    corr = df[cols].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Heatmap of COVID-19 Metrics")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05_correlation_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved: {path}")


def plot_cases_per_million(df: pd.DataFrame):
    latest = df[df["Date"] == df["Date"].max()]
    top = latest.nlargest(TOP_N, "Cases_per_Million").sort_values("Cases_per_Million")

    plt.figure(figsize=(11, 7))
    bars = plt.barh(top["Country"], top["Cases_per_Million"], color=sns.color_palette("Purples_r", len(top)))
    plt.title(f"Top {TOP_N} Countries by Cases per Million Population")
    plt.xlabel("Cases per Million")
    for bar, value in zip(bars, top["Cases_per_Million"]):
        plt.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value:,.0f}", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "06_cases_per_million.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved: {path}")


def create_visualizations(df: pd.DataFrame):
    print("[5/6] Creating visualizations ...")
    plot_global_trend(df)
    plot_top_countries_bar(df)
    plot_country_trends(df)
    plot_death_rate_comparison(df)
    plot_correlation_heatmap(df)
    plot_cases_per_million(df)


# ------------------------------------------------------------------
# 6. EXPORT CLEANED DATA + REPORT
# ------------------------------------------------------------------
def export_results(df: pd.DataFrame, report: str):
    print("[6/6] Exporting cleaned dataset and report ...")
    cleaned_path = os.path.join(OUTPUT_DIR, "cleaned_covid_data.csv")
    df.to_csv(cleaned_path, index=False)
    print(f"      Saved: {cleaned_path}")

    report_path = os.path.join(OUTPUT_DIR, "summary_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"      Saved: {report_path}")


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    ensure_output_dir()
    df = load_data(DATA_PATH)
    df = clean_data(df)
    df = add_derived_metrics(df)
    report = generate_summary(df)
    create_visualizations(df)
    export_results(df, report)
    print("\n✅ Analysis complete. Check the 'output/' folder for charts, the summary report, and cleaned data.")


if __name__ == "__main__":
    main()
