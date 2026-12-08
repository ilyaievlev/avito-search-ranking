import numpy as np
import pandas as pd

K = 10 # сколько верхних позиций учитываем

def _dcg_per_search(df, sort_cols, ascending):
    """Сумма вкладов топ-K для каждой выдачи при заданной сортировке."""
    d = df.sort_values(sort_cols, ascending=ascending)
    pos = d.groupby("search_id").cumcount() # 0, 1, 2, ... внутри каждой выдачи
    discount = 1 / np.log2(pos + 2) # позиция i = pos + 1, значит log2(i + 1) = log2(pos + 2)
    gain = d["target"] * discount * (pos < K) # вклад; всё, что ниже топ-K, обнуляем
    return gain.groupby(d["search_id"]).sum() # сумма по каждой выдаче

def ndcg10(df, score_col="score"):
    """Средний NDCG@10 по выдачам, где есть хотя бы одно действие."""
    dcg = _dcg_per_search(df, ["search_id", score_col, "item_id"], [True, False, True])
    idcg = _dcg_per_search(df, ["search_id", "target"], [True, False])
    has_action = idcg > 0
    return (dcg[has_action] / idcg[has_action]).mean()