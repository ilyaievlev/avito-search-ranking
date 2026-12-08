import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from src.metric import ndcg10

CAT_FEATURES = ["category"]
NDCG = "NDCG:top=10;type=Base"

RANKER_PARAMS = dict(
    loss_function="YetiRank",
    eval_metric=NDCG,
    iterations=2000,
    learning_rate=0.1,
    depth=6,
    early_stopping_rounds=100,
    random_seed=0,
    verbose=0,
)


def keep_searches_with_action(df):
    has_action = df.groupby("search_id")["target"].transform("max") > 0
    return df[has_action]


def make_pool(df, features, with_label=True, cat_features=CAT_FEATURES):
    cats = [c for c in cat_features if c in features]
    label = df["target"] if with_label else None
    return Pool(df[features], label=label, group_id=df["search_id"], cat_features=cats)


def rank_in_search(df, scores):
    # для смешивания моделей: скоры разного масштаба переводим в место внутри выдачи
    return pd.Series(scores, index=df.index).groupby(df["search_id"]).rank(pct=True).to_numpy()


def train_eval(tr, va, features, cat_features=CAT_FEATURES, **params):
    """Обучает ранкер на tr с ранней остановкой по va, возвращает модель и NDCG@10 на va."""
    va_pool = make_pool(va, features, cat_features=cat_features)
    model = CatBoostRanker(**{**RANKER_PARAMS, **params})
    model.fit(make_pool(tr, features, cat_features=cat_features), eval_set=va_pool)
    score = ndcg10(va.assign(score=model.predict(va_pool)))
    return model, score


def fit_ranker(df, features, iterations, seed=0):
    params = {**RANKER_PARAMS, "iterations": iterations, "random_seed": seed}
    params.pop("early_stopping_rounds")
    model = CatBoostRanker(**params)
    model.fit(make_pool(df, features))
    return model


def fit_classifier(df, features, iterations, seed=0, eval_df=None):
    # клик или контакт = 1, контакт весит 3, как в метрике
    def pool(d):
        weight = np.where(d["target"] == 3, 3.0, 1.0)
        return Pool(d[features], label=(d["target"] > 0).astype(int), weight=weight,
                    cat_features=[c for c in CAT_FEATURES if c in features])

    model = CatBoostClassifier(iterations=iterations, learning_rate=0.1, depth=6,
                               random_seed=seed, verbose=0, eval_metric="AUC",
                               early_stopping_rounds=100 if eval_df is not None else None)
    model.fit(pool(df), eval_set=pool(eval_df) if eval_df is not None else None)
    return model
