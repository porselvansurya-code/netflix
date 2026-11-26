# %% Section 1: Imports and configuration
"""
Netflix Content Explorer - Interactive Data Analysis Using Python
Minor Project (Artificial Intelligence)
Libraries: Pandas, NumPy, Matplotlib
Dataset  : netflix_titles.csv (Kaggle - Netflix Movies and TV Shows)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Path to the dataset. Keep the CSV in the same folder as this file/notebook.
DATA_PATH = "netflix_titles.csv"

# Set to False if you only want text output (no chart windows).
SHOW_PLOTS = True


# %% Section 2: Helper functions (charts and text formatting)
def print_header(text):
    """Print a neat heading in the console."""
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def bar_chart(series, title, xlabel, ylabel, horizontal=False):
    """Draw a simple bar chart from a Pandas Series (index = labels)."""
    if not SHOW_PLOTS or series.empty:
        return
    plt.figure(figsize=(9, 5))
    if horizontal:
        series.sort_values().plot(kind="barh", color="#e50914")
    else:
        series.plot(kind="bar", color="#e50914")
        plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def split_multi_values(df, column):
    """
    Some columns (country, listed_in) hold several values in one cell,
    e.g. "India, United States". This splits them so each value is counted
    separately. 'Unknown' (our placeholder for missing data) is removed.
    """
    items = df[column].astype(str).str.split(",").explode().str.strip()
    return items[(items != "") & (items != "Unknown")]


# %% Section 3: Loading the dataset
def load_data(path=DATA_PATH):
    """Read the CSV file into a DataFrame, with a friendly error if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found. Download netflix_titles.csv from Kaggle and "
            "place it in the same folder as this program."
        )
    return pd.read_csv(path)


# %% Section 4: Cleaning the dataset
def clean_data(df):
    """
    Cleaning steps:
      1. Drop rows with missing date_added.
      2. Convert date_added to a real date and extract year_added.
      3. Fill missing country/director/cast with 'Unknown'.
      4. Fill missing rating with 'Not Rated'.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    # 1. Remove rows without date_added
    df = df.dropna(subset=["date_added"])

    # 2. Dates look like "September 25, 2021" (some have leading spaces)
    text_dates = df["date_added"].astype(str).str.strip()
    parsed = pd.to_datetime(text_dates, format="%B %d, %Y", errors="coerce")
    leftover = parsed.isna()
    if leftover.any():  # try a flexible parser for any odd formats
        parsed[leftover] = pd.to_datetime(text_dates[leftover], errors="coerce")
    df["date_added"] = parsed
    df = df.dropna(subset=["date_added"])          # drop unreadable dates
    df["year_added"] = df["date_added"].dt.year.astype(int)

    # 3 & 4. Fill missing values
    for col in ["country", "director", "cast"]:
        df[col] = df[col].fillna("Unknown")
    df["rating"] = df["rating"].fillna("Not Rated")

    return df.reset_index(drop=True)


def show_cleaning_report(raw_df, clean_df):
    """Print how many rows were removed and the missing values before/after."""
    print_header("DATA CLEANING REPORT")
    print(f"Rows before cleaning : {len(raw_df)}")
    print(f"Rows after cleaning  : {len(clean_df)}")
    print(f"Rows dropped         : {len(raw_df) - len(clean_df)}")
    cols = ["country", "director", "cast", "rating", "date_added"]
    report = pd.DataFrame({
        "missing_before": raw_df[cols].isna().sum(),
        "missing_after": clean_df[cols].isna().sum(),
    })
    print("\nMissing values:")
    print(report)


# %% Section 5: Menu option functions (1-5)
def count_movies_vs_tv(df):
    """Option 1: Count Movies vs TV Shows."""
    print_header("MOVIES vs TV SHOWS")
    counts = df["type"].value_counts()
    print(counts.to_string())
    if SHOW_PLOTS:
        plt.figure(figsize=(5, 5))
        plt.pie(counts, labels=counts.index, autopct="%1.1f%%",
                colors=["#e50914", "#221f1f"], startangle=90)
        plt.title("Movies vs TV Shows")
        plt.show()


def titles_per_year(df):
    """Option 2: Number of titles added each year."""
    print_header("TITLES ADDED EACH YEAR")
    counts = df["year_added"].value_counts().sort_index()
    print(counts.to_string())
    if SHOW_PLOTS:
        plt.figure(figsize=(9, 5))
        plt.plot(counts.index, counts.values, marker="o", color="#e50914")
        plt.title("Titles Added to Netflix per Year")
        plt.xlabel("Year added")
        plt.ylabel("Number of titles")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


def top_countries(df, n=10):
    """Option 3: Top N producing countries (missing values excluded)."""
    print_header(f"TOP {n} PRODUCING COUNTRIES")
    counts = split_multi_values(df, "country").value_counts().head(n)
    print(counts.to_string())
    bar_chart(counts, f"Top {n} Producing Countries",
              "Number of titles", "Country", horizontal=True)


def top_genres(df, n=5):
    """Option 4: Top N most common genres (from the listed_in column)."""
    print_header(f"TOP {n} MOST COMMON GENRES")
    counts = split_multi_values(df, "listed_in").value_counts().head(n)
    print(counts.to_string())
    bar_chart(counts, f"Top {n} Genres", "Genre", "Number of titles")


def rating_distribution(df):
    """Option 5: Distribution of content ratings."""
    print_header("RATING DISTRIBUTION")
    counts = df["rating"].value_counts()
    print(counts.to_string())
    bar_chart(counts, "Rating Distribution", "Rating", "Number of titles")


# %% Section 6: Menu option functions (6-10)
def release_year_range(df):
    """Option 6: Oldest and newest release years (with example titles)."""
    print_header("OLDEST AND NEWEST RELEASE YEARS")
    oldest, newest = df["release_year"].min(), df["release_year"].max()
    print(f"Oldest release year: {oldest}")
    print(f"  Example: {df.loc[df['release_year'] == oldest, 'title'].iloc[0]}")
    print(f"Newest release year: {newest}")
    print(f"  Example: {df.loc[df['release_year'] == newest, 'title'].iloc[0]}")


def search_titles(df, keyword):
    """Option 7: Search titles by keyword (case-insensitive)."""
    print_header(f"SEARCH RESULTS FOR '{keyword}'")
    keyword = keyword.strip()
    if not keyword:
        print("Please enter a non-empty keyword.")
        return
    mask = df["title"].astype(str).str.contains(keyword, case=False, regex=False)
    results = df.loc[mask, ["title", "type", "release_year", "year_added"]]
    print(f"{len(results)} title(s) found.")
    if len(results) > 0:
        print(results.head(20).to_string(index=False))
        if len(results) > 20:
            print(f"... showing first 20 of {len(results)}.")


def content_added_in_year(df, year):
    """Option 8: Titles added in a specific year."""
    print_header(f"CONTENT ADDED IN {year}")
    results = df.loc[df["year_added"] == year, ["title", "type", "release_year"]]
    if results.empty:
        valid = f"{df['year_added'].min()} to {df['year_added'].max()}"
        print(f"No titles found. Data covers years {valid}.")
        return
    print(f"{len(results)} title(s) added in {year}.")
    print(results["type"].value_counts().to_string())
    print("\nFirst 15 titles:")
    print(results.head(15).to_string(index=False))


def count_unique_countries(df):
    """Option 9: Total number of unique countries."""
    print_header("UNIQUE COUNTRIES")
    unique = split_multi_values(df, "country").nunique()
    print(f"Total unique countries: {unique}")


def numpy_summary(df):
    """Option 10: Summary statistics computed with NumPy."""
    print_header("SUMMARY STATISTICS (NumPy)")
    years = df["release_year"].to_numpy(dtype=float)
    added = df["year_added"].to_numpy(dtype=float)
    # Movie duration looks like "90 min" -> keep only the number
    minutes = pd.to_numeric(
        df.loc[df["type"] == "Movie", "duration"].astype(str).str.extract(r"(\d+)")[0],
        errors="coerce").dropna().to_numpy(dtype=float)

    def describe(name, arr):
        print(f"\n{name}  (n = {arr.size})")
        print(f"  Mean               : {np.mean(arr):.2f}")
        print(f"  Median             : {np.median(arr):.2f}")
        print(f"  Standard deviation : {np.std(arr):.2f}")
        print(f"  Minimum / Maximum  : {np.min(arr):.0f} / {np.max(arr):.0f}")
        print(f"  25th / 75th pctile : {np.percentile(arr, 25):.2f} / "
              f"{np.percentile(arr, 75):.2f}")

    describe("Release year", years)
    describe("Year added to Netflix", added)
    if minutes.size > 0:
        describe("Movie duration (minutes)", minutes)


# %% Section 7: Insights and full demo
def show_insights(df):
    """Compute facts from the data that support the three project insights."""
    print_header("DATA-DRIVEN INSIGHTS")
    # Insight 1: content mix
    share = df["type"].value_counts(normalize=True) * 100
    print("Insight 1 - Content mix (%):")
    print(share.round(1).to_string())
    # Insight 2: growth over time
    per_year = df["year_added"].value_counts().sort_index()
    print(f"\nInsight 2 - Peak year for additions: {per_year.idxmax()} "
          f"({per_year.max()} titles)")
    print(f"            First year in data: {per_year.index[0]} "
          f"({per_year.iloc[0]} titles)")
    # Insight 3: geography
    countries = split_multi_values(df, "country").value_counts()
    top = countries.index[0]
    print(f"\nInsight 3 - Leading country: {top} "
          f"({countries.iloc[0]} titles, {countries.iloc[0] / len(df) * 100:.1f}% "
          "of all titles)")
    print(f"            Titles with unknown country: "
          f"{(df['country'] == 'Unknown').sum()}")


def run_all_options(df, keyword="love", year=None):
    """Run every menu option once without typing (used for sample outputs)."""
    if year is None:
        year = int(df["year_added"].max())
    count_movies_vs_tv(df)
    titles_per_year(df)
    top_countries(df)
    top_genres(df)
    rating_distribution(df)
    release_year_range(df)
    search_titles(df, keyword)
    content_added_in_year(df, year)
    count_unique_countries(df)
    numpy_summary(df)


# %% Section 8: Interactive menu
MENU = """
============ NETFLIX CONTENT EXPLORER ============
 1. Count Movies vs TV Shows
 2. Number of titles added each year
 3. Top 10 producing countries
 4. Top 5 most common genres
 5. Rating distribution
 6. Oldest and newest release years
 7. Search titles by keyword
 8. Find content added in a specific year
 9. Count total unique countries
10. Summary statistics using NumPy
11. Quit
==================================================
"""


def main():
    """Load, clean and run the menu loop until the user chooses Quit."""
    try:
        raw = load_data()
    except FileNotFoundError as error:
        print(error)
        return
    df = clean_data(raw)
    show_cleaning_report(raw, df)

    while True:
        print(MENU)
        try:
            choice = input("Enter your choice (1-11): ").strip()
        except EOFError:           # input stream closed
            break

        if choice == "1":
            count_movies_vs_tv(df)
        elif choice == "2":
            titles_per_year(df)
        elif choice == "3":
            top_countries(df)
        elif choice == "4":
            top_genres(df)
        elif choice == "5":
            rating_distribution(df)
        elif choice == "6":
            release_year_range(df)
        elif choice == "7":
            search_titles(df, input("Enter a keyword: "))
        elif choice == "8":
            text = input("Enter a year (e.g. 2019): ").strip()
            if text.isdigit():
                content_added_in_year(df, int(text))
            else:
                print("Invalid year. Please enter digits only, e.g. 2019.")
        elif choice == "9":
            count_unique_countries(df)
        elif choice == "10":
            numpy_summary(df)
        elif choice == "11":
            print("Thank you for using Netflix Content Explorer. Goodbye!")
            break
        else:
            print("Invalid choice. Please enter a number from 1 to 11.")


# %% Section 9: Run the program
if __name__ == "__main__":
    main()
