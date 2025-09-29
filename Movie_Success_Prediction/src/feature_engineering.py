"""
Feature engineering helpers.
- parse genres JSON-like field or pipe-separated string
- extract top-N actors/directors if provided as stringified lists
- encode categorical -> use simple frequency encoding or one-hot for top categories
"""

import pandas as pd
import ast
from collections import Counter
from sklearn.preprocessing import OneHotEncoder
import numpy as np
from typing import List, Tuple, Dict

def parse_json_list_field(val):
    """
    Some datasets (TMDB) store genres as "[{'id': 18, 'name': 'Drama'}, ...]"
    This helper returns a list of names safely.
    """
    if pd.isna(val):
        return []
    if isinstance(val, list):
        return [d.get('name') if isinstance(d, dict) else d for d in val]
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, list):
            names = []
            for item in parsed:
                if isinstance(item, dict) and 'name' in item:
                    names.append(item['name'])
                elif isinstance(item, str):
                    names.append(item)
            return names
    except Exception:
        # try pipe-separated string
        if isinstance(val, str):
            return [s.strip() for s in val.split('|') if s.strip()]
    return []

def top_n_list_values(series: pd.Series, n: int=20) -> List[str]:
    cnt = Counter()
    for val in series.fillna('[]'):
        for item in parse_json_list_field(val):
            cnt[item] += 1
    return [t for t, _ in cnt.most_common(n)]

def encode_genres(df: pd.DataFrame, top_n: int=10) -> pd.DataFrame:
    df = df.copy()
    top_genres = top_n_list_values(df['genres'], n=top_n)
    for g in top_genres:
        df[f'genre_{g}'] = df['genres'].apply(lambda x: 1 if g in parse_json_list_field(x) else 0)
    return df

def extract_lead_cast(df: pd.DataFrame, n_leads: int = 3) -> pd.DataFrame:
    """
    Create columns lead_actor_1 ... lead_actor_N from 'cast' column
    (expects list-like or stringified list of dicts with 'name').
    """
    df = df.copy()
    def get_names(val):
        parsed = parse_json_list_field(val)
        # if string list of dicts, parse_json_list_field returns list of names
        return parsed[:n_leads] + [None] * max(0, n_leads - len(parsed))
    names = df['cast'].apply(get_names).tolist()
    for i in range(n_leads):
        df[f'lead_actor_{i+1}'] = [row[i] for row in names]
    return df

def frequency_encode(series: pd.Series, top_n: int=50) -> Tuple[pd.Series, Dict]:
    """
    Frequency encode a categorical series; unseen will be encoded as 0.
    Return (encoded_series, dict_map)
    """
    top = series.fillna('@@MISSING@@')
    freq = top.value_counts().to_dict()
    return series.map(freq).fillna(0).astype(int), freq

def add_budget_log(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['budget'] = df['budget'].replace(0, np.nan)
    df['log_budget'] = np.log1p(df['budget'].fillna(df['budget'].median()))
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_budget_log(df)
    if 'genres' in df.columns:
        df = encode_genres(df, top_n=15)
    if 'cast' in df.columns:
        df = extract_lead_cast(df, n_leads=3)
        # frequency encode lead actors
        for i in range(1, 4):
            col = f'lead_actor_{i}'
            enc, _ = frequency_encode(df[col])
            df[f'{col}_freq'] = enc
            df.drop(columns=[col], inplace=True)
    # simple director encoding
    if 'director' in df.columns:
        enc, _ = frequency_encode(df['director'])
        df['director_freq'] = enc
        df.drop(columns=['director'], inplace=True)
    # runtime fill + binning
    if 'runtime' in df.columns:
        df['runtime'] = df['runtime'].fillna(df['runtime'].median())
        df['runtime_bin'] = pd.cut(df['runtime'], bins=[0,80,100,120,150,1000], labels=False)
    # fill any remaining missing numeric with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    # optional: keep a subset of important features
    return df    