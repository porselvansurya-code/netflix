"""Streamlit website for the Netflix Content Explorer.
Keep this file in the same folder as netflix_explorer.py and netflix_titles.csv.
Run:  streamlit run netflix_app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from netflix_explorer import load_data, clean_data, split_multi_values


@st.cache_data
def get_data():
    return clean_data(load_data())


df = get_data()
st.title("Netflix Content Explorer")
st.caption(f"{len(df):,} titles after cleaning")

OPTIONS = [
    "1. Movies vs TV Shows",
    "2. Titles added each year",
    "3. Top 10 producing countries",
    "4. Top 5 genres",
    "5. Rating distribution",
    "6. Oldest and newest release years",
    "7. Search titles by keyword",
    "8. Content added in a year",
    "9. Unique countries",
    "10. NumPy summary statistics",
]
choice = st.sidebar.radio("Choose an analysis", OPTIONS)

if choice == OPTIONS[0]:
    st.bar_chart(df["type"].value_counts())
elif choice == OPTIONS[1]:
    st.line_chart(df["year_added"].value_counts().sort_index())
elif choice == OPTIONS[2]:
    st.bar_chart(split_multi_values(df, "country").value_counts().head(10))
elif choice == OPTIONS[3]:
    st.bar_chart(split_multi_values(df, "listed_in").value_counts().head(5))
elif choice == OPTIONS[4]:
    st.bar_chart(df["rating"].value_counts())
elif choice == OPTIONS[5]:
    oldest, newest = df["release_year"].min(), df["release_year"].max()
    st.write(f"Oldest release year: {oldest} ({df.loc[df['release_year'] == oldest, 'title'].iloc[0]})")
    st.write(f"Newest release year: {newest} ({df.loc[df['release_year'] == newest, 'title'].iloc[0]})")
elif choice == OPTIONS[6]:
    word = st.text_input("Keyword")
    if word.strip():
        hits = df[df["title"].astype(str).str.contains(word.strip(), case=False, regex=False)]
        st.write(f"{len(hits)} title(s) found.")
        st.dataframe(hits[["title", "type", "release_year", "year_added"]].head(50))
elif choice == OPTIONS[7]:
    year = st.number_input("Year", int(df["year_added"].min()), int(df["year_added"].max()), 2019)
    hits = df[df["year_added"] == year]
    st.write(f"{len(hits)} title(s) added in {year}.")
    st.write(hits["type"].value_counts())
    st.dataframe(hits[["title", "type", "release_year"]].head(50))
elif choice == OPTIONS[8]:
    st.metric("Unique countries", split_multi_values(df, "country").nunique())
elif choice == OPTIONS[9]:
    for name, col in [("Release year", "release_year"), ("Year added", "year_added")]:
        arr = df[col].to_numpy(dtype=float)
        st.subheader(name)
        st.write(f"Mean {np.mean(arr):.2f} | Median {np.median(arr):.2f} | "
                 f"Std {np.std(arr):.2f} | Min {arr.min():.0f} | Max {arr.max():.0f}")
