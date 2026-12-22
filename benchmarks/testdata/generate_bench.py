#!/usr/bin/env python3
"""Generate synthetic 64-feature, 100-tree benchmark models (.cbm)."""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(2026)
    n_rows = 600
    n_floats = 64

    x = rng.normal(size=(n_rows, n_floats)).astype(np.float32)
    weights = rng.uniform(-1.0, 1.0, size=n_floats).astype(np.float32)
    y = (x @ weights + 0.5 * x[:, 0] * x[:, 1]).astype(np.float64)

    float_cols = [f"f{i}" for i in range(n_floats)]
    df_float = pd.DataFrame(x, columns=float_cols)

    m_float = CatBoostRegressor(
        iterations=100,
        depth=6,
        learning_rate=0.1,
        random_seed=2026,
        allow_writing_files=False,
        verbose=0,
    )
    m_float.fit(df_float, y)
    m_float.save_model(str(OUT_DIR / "bench_float64.cbm"))

    cats = np.array(["express", "standard", "pickup", " bulk", ""])[
        rng.integers(0, 5, size=n_rows)
    ]
    df_cat = df_float.copy()
    df_cat["segment"] = cats
    y_cat = y + np.where(cats == "express", 1.25, -0.35)

    pool_cat = Pool(df_cat, label=y_cat, cat_features=["segment"])
    m_cat = CatBoostRegressor(
        iterations=100,
        depth=6,
        learning_rate=0.1,
        random_seed=2026,
        allow_writing_files=False,
        verbose=0,
    )
    m_cat.fit(pool_cat)
    m_cat.save_model(str(OUT_DIR / "bench_float64_cat1.cbm"))
    print("Generated bench_float64.cbm and bench_float64_cat1.cbm")


if __name__ == "__main__":
    main()
