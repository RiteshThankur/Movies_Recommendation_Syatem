"""
Basic data cleaning for TMDB-style movie dataset.

Expect columns like: id, title, budget, revenue, genres, release_date, runtime,
production_companies, cast, crew, popularity, vote_average, vote_count, overview
"""

import pandas as pd
import numpy as np
from typing import Tuple

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def clean_basic(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Drop rows with no revenue (target) for training
    df = df[df['revenue'].notna()]
    # Convert numeric-like columns
    for col in ['budget', 'revenue', 'runtime', 'popularity', 'vote_average', 'vote_count']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    # Parse release_date
    if 'release_date' in df.columns:
        df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
        df['release_year'] = df['release_date'].dt.year
        df['release_month'] = df['release_date'].dt.month
        df['release_day'] = df['release_date'].dt.day
        df['release_weekday'] = df['release_date'].dt.weekday
    # Fill missing numeric with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    # Short overview handling
    if 'overview' in df.columns:
        df['overview'] = df['overview'].fillna('')
    return df

def save_processed(df: pd.DataFrame, out_path: str):
    df.to_csv(out_path, index=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = load_raw(args.input)
    df = clean_basic(df)
    save_processed(df, args.output)
    print(f"Saved processed data to {args.output}")
