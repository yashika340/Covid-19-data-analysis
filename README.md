# COVID-19 Data Analysis (Python)

A complete, beginner-friendly data analysis project that cleans, explores, and
visualizes COVID-19 case data for 15 countries (Mar 2020 – Dec 2021) using
**pandas**, **numpy**, **matplotlib**, and **seaborn**.

> **Note on the dataset:** `data/covid_data.csv` is a realistic, simulated
> dataset (daily confirmed cases, deaths, recovered, active cases per country)
> built to mirror the structure and patterns of real-world COVID-19 dashboards
> (e.g. Johns Hopkins / Our World in Data), including multiple pandemic
> "waves" and a small amount of intentionally missing data so the cleaning
> step has something real to do. Swap it out for a live dataset any time —
> see [Using Your Own Data](#using-your-own-data) below.

---

## 📁 Project Structure

```
covid19_data_analysis/
├── data/
│   └── covid_data.csv          # Raw input dataset
├── output/                     # Generated on run: charts, cleaned CSV, report
├── analysis.py                 # Main analysis script (run this)
├── requirements.txt            # Python dependencies
└── README.md                   # You are here
```

## 📊 Dataset Columns

| Column          | Description                                  |
|-----------------|-----------------------------------------------|
| Date            | Date of the record (YYYY-MM-DD)               |
| Country         | Country name                                  |
| Population      | Country population                            |
| Confirmed       | Cumulative confirmed cases                    |
| Deaths          | Cumulative deaths                             |
| Recovered       | Cumulative recovered cases                    |
| Active          | Currently active cases                        |
| New_Cases       | New cases reported that day                   |
| New_Deaths      | New deaths reported that day                  |

## ⚙️ Setup

**Requirements:** Python 3.9+

```bash
# 1. Unzip the project and move into it
cd covid19_data_analysis

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## ▶️ Run the Analysis

```bash
python analysis.py
```

The script runs end-to-end and prints progress for each stage. When it
finishes, check the `output/` folder for:

- **6 chart images (PNG)** — global trends, top countries, death rates,
  correlation heatmap, cases per million
- **`cleaned_covid_data.csv`** — the cleaned dataset with derived metrics
- **`summary_report.txt`** — a plain-text summary of key statistics

## 🔍 What the Script Does

1. **Load** — reads the raw CSV into a pandas DataFrame with parsed dates.
2. **Clean** — removes duplicates, interpolates missing `New_Cases` values
   per country, and clips any invalid negative values.
3. **Feature Engineering** — computes death rate %, recovery rate %,
   cases-per-million, and 7-day rolling averages for cases and deaths.
4. **Summary Statistics** — global totals, and top 10 countries by confirmed
   cases, deaths, and death rate.
5. **Visualization** — generates 6 publication-ready charts using matplotlib
   and seaborn.
6. **Export** — saves the cleaned dataset and a text summary report to
   `output/`.

## 📈 Charts Generated

| File                              | Description                                  |
|------------------------------------|-----------------------------------------------|
| `01_global_daily_trend.png`        | Global daily new cases & deaths (with 7-day avg) |
| `02_top_countries_confirmed.png`   | Top 10 countries by total confirmed cases     |
| `03_country_case_trends.png`       | 7-day average case trend for top 5 countries  |
| `04_death_rate_by_country.png`     | Death rate (%) comparison across countries    |
| `05_correlation_heatmap.png`       | Correlation between key COVID-19 metrics      |
| `06_cases_per_million.png`         | Top 10 countries by cases per million people  |

## 🔁 Using Your Own Data

To plug in a real dataset (e.g. from Our World in Data or Johns Hopkins),
replace `data/covid_data.csv` with your file, keeping the same column names
listed above — or adjust the column names at the top of `analysis.py`. No
other code changes are required as long as the schema matches.

## 🛠 Tech Stack

- **pandas** — data loading, cleaning, aggregation
- **numpy** — numerical operations
- **matplotlib / seaborn** — data visualization
- Pure Python standard library for file/report handling

## 📌 Possible Extensions

- Add a Jupyter notebook version for step-by-step exploration
- Build an interactive dashboard with Plotly Dash or Streamlit
- Add forecasting (e.g. Prophet or ARIMA) for future case predictions
- Pull live data automatically from a public COVID-19 API

---

**License:** Free to use and modify for learning, portfolio, or academic purposes.
