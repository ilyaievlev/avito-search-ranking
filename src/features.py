import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

WORD = re.compile(r"\w+")
DIGITS = re.compile(r"\d+")

TEXT_FEATURES = ["q_words", "t_words", "common_words", "q_cover", "jaccard", "tfidf_cos"]

REL_SOURCE = ["pctr", "log_price", "item_age_days", "q_cover", "jaccard", "tfidf_cos"]
REL_FEATURES = [f"{c}_{s}" for c in REL_SOURCE for s in ("rank", "diff_mean")]

NUM_FEATURES = ["q_nums", "t_nums", "num_match", "num_cover", "num_all_match", "num_conflict"]

USER_REL_SOURCE = [
    "price_vs_user_logcat_median_7d", "price_vs_user_abs", "user_item_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
]
USER_REL_FEATURES = ["price_vs_user_abs"] + [f"{c}_{s}" for c in USER_REL_SOURCE for s in ("rank", "diff_mean")]

BEST_SOURCE = ["pctr", "q_cover", "jaccard", "tfidf_cos", "num_cover"]
BEST_FEATURES = [f"{c}_{s}" for c in BEST_SOURCE for s in ("search_max", "diff_max")]
BEST_FEATURES += ["full_cover_share", "is_full_cover_alone"]


def _words(text):
    return set(WORD.findall(str(text).lower().replace("ё", "е")))


def add_text_features(df):
    df = df.copy()
    q = [_words(t) for t in df["query"].fillna("")]
    t = [_words(x) for x in df["title"].fillna("")]
    common = np.array([len(a & b) for a, b in zip(q, t)])
    q_len = np.array([len(a) for a in q])
    t_len = np.array([len(b) for b in t])

    df["q_words"] = q_len
    df["t_words"] = t_len
    df["common_words"] = common
    df["q_cover"] = common / np.maximum(q_len, 1)
    df["jaccard"] = common / np.maximum(q_len + t_len - common, 1)
    return df


def fit_tfidf(df, max_rows=1_000_000, seed=0):
    # таргет не нужен, поэтому можно учить на train + test
    texts = pd.concat([df["query"], df["title"]]).fillna("").str.lower()
    if len(texts) > max_rows:
        texts = texts.sample(max_rows, random_state=seed)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=5,
                          max_features=200_000, dtype=np.float32)
    return vec.fit(texts)


def add_tfidf_cosine(df, vec):
    df = df.copy()
    q = vec.transform(df["query"].fillna("").str.lower())
    t = vec.transform(df["title"].fillna("").str.lower())
    df["tfidf_cos"] = np.asarray(q.multiply(t).sum(axis=1)).ravel()  # векторы нормированы, скалярное = косинус
    return df


def add_relative_features(df, cols=REL_SOURCE):
    df = df.copy()
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    g = df.groupby("search_id")
    for col in cols:
        df[f"{col}_rank"] = g[col].rank(pct=True)
        df[f"{col}_diff_mean"] = df[col] - g[col].transform("mean")
    return df


def add_number_features(df):
    # "ваз 2107", "R16", "ps 5": числа часто решают, подходит ли объявление
    df = df.copy()
    q = [set(DIGITS.findall(str(t))) for t in df["query"].fillna("")]
    t = [set(DIGITS.findall(str(x))) for x in df["title"].fillna("")]
    q_n = np.array([len(a) for a in q])
    t_n = np.array([len(b) for b in t])
    match = np.array([len(a & b) for a, b in zip(q, t)])

    df["q_nums"] = q_n
    df["t_nums"] = t_n
    df["num_match"] = match
    df["num_cover"] = np.where(q_n > 0, match / np.maximum(q_n, 1), np.nan)
    df["num_all_match"] = ((q_n > 0) & (match == q_n)).astype(int)
    df["num_conflict"] = ((q_n > 0) & (t_n > 0) & (match == 0)).astype(int)  # числа есть, но другие
    return df


def add_user_relative_features(df, cols=USER_REL_SOURCE):
    df = df.copy()
    df["price_vs_user_abs"] = df["price_vs_user_logcat_median_7d"].abs()
    g = df.groupby("search_id")
    for col in cols:
        df[f"{col}_rank"] = g[col].rank(pct=True)
        df[f"{col}_diff_mean"] = df[col] - g[col].transform("mean")
    return df


def add_best_in_search_features(df, cols=BEST_SOURCE):
    df = df.copy()
    g = df.groupby("search_id")
    for col in cols:
        best = g[col].transform("max")
        df[f"{col}_search_max"] = best
        df[f"{col}_diff_max"] = df[col] - best

    full = (df["q_cover"] == 1).astype(int)
    n_full = full.groupby(df["search_id"]).transform("sum")
    df["full_cover_share"] = full.groupby(df["search_id"]).transform("mean")
    df["is_full_cover_alone"] = ((full == 1) & (n_full <= 3)).astype(int)
    return df


def add_all_features(df, vec):
    df = add_text_features(df)
    df = add_tfidf_cosine(df, vec)
    df = add_relative_features(df)
    df = add_number_features(df)
    df = add_user_relative_features(df)
    df = add_best_in_search_features(df)
    return df
