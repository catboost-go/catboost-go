#!/usr/bin/env python3
"""Generate tiny synthetic CatBoost models (.cbm) and golden predictions for unit tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

OUT_DIR = Path(__file__).resolve().parent


def to_list(arr) -> list[float]:
    return [float(x) for x in np.asarray(arr, dtype=np.float64).ravel()]


def gen_float_reg() -> dict:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 4)).astype(np.float32)
    y = (2.5 * x[:, 0] - 1.3 * x[:, 1] + 0.7 * x[:, 2] * x[:, 3]).astype(np.float64)

    cols = ["f0", "f1", "f2", "f3"]
    df = pd.DataFrame(x, columns=cols)
    model = CatBoostRegressor(iterations=12, depth=3, learning_rate=0.2, random_seed=42, allow_writing_files=False, verbose=0)
    model.fit(df, y)

    path = OUT_DIR / "float_reg.cbm"
    model.save_model(str(path))

    test_x = np.array(
        [
            [0.5, -1.2, 0.3, 2.0],
            [-0.8, 0.4, -1.5, 0.1],
            [1.9, 2.1, 0.0, -0.7],
        ],
        dtype=np.float32,
    )
    test_df = pd.DataFrame(test_x, columns=cols)
    return {
        "file": path.name,
        "floats": [[float(v) for v in row] for row in test_x],
        "raw": to_list(model.predict(test_df, prediction_type="RawFormulaVal")),
        "exponent": to_list(model.predict(test_df, prediction_type="Exponent")),
        "staged_2_9": to_list(
            model.predict(test_df, prediction_type="RawFormulaVal", ntree_start=2, ntree_end=9)
        ),
    }


def gen_cat_clf() -> dict:
    rng = np.random.default_rng(7)
    regions = ["eu", "us", "apac", ""]
    tiers = ["free", "pro", "ent"]

    rows = []
    labels = []
    for i in range(160):
        f0 = float(rng.normal())
        reg = regions[i % len(regions)]
        ignored = float(rng.uniform(-10, 10))
        f1 = float(rng.normal())
        tier = tiers[i % len(tiers)]
        score = f0 * 1.4 - f1 * 0.9 + (0.8 if reg == "eu" else -0.4) + (1.1 if tier == "ent" else 0.0)
        labels.append(1 if score > 0.1 else 0)
        rows.append([f0, reg, ignored, f1, tier])

    cols = ["num_a", "region", "unused_col", "num_b", "tier"]
    df = pd.DataFrame(rows, columns=cols)
    pool = Pool(df, label=labels, cat_features=["region", "tier"])

    model = CatBoostClassifier(
        iterations=12,
        depth=3,
        learning_rate=0.25,
        ignored_features=[2],
        random_seed=7,
        allow_writing_files=False,
        verbose=0,
    )
    model.fit(pool)

    path = OUT_DIR / "cat_clf.cbm"
    model.save_model(str(path))

    # Full 5-column dataframe for Python evaluation; C API CalcModelPrediction expects
    # only the 2 active float features [num_a, num_b] and 2 active cat features [region, tier].
    test_full = pd.DataFrame(
        [
            [0.75, "eu", 999.0, -0.5, "ent"],
            [-1.1, "", -42.0, 0.9, "free"],
            [0.2, "apac", 0.0, -0.1, "pro"],
            [1.5, "unseen_region", 12.3, -1.2, "ent"],
        ],
        columns=cols,
    )
    test_pool = Pool(test_full, cat_features=["region", "tier"])

    prob_2d = np.asarray(model.predict(test_pool, prediction_type="Probability"), dtype=np.float64)
    # For binary classification C API APT_PROBABILITY outputs P(class=1) (1 value per doc),
    # while APT_MULTI_PROBABILITY or Python Probability returns [P(0), P(1)] depending on API.
    # Let's reload via CatBoost C-compatible RawFormulaVal & Class and compute exact sigmoid too.
    raw = to_list(model.predict(test_pool, prediction_type="RawFormulaVal"))
    cls = to_list(model.predict(test_pool, prediction_type="Class"))
    staged_1_7 = to_list(
        model.predict(test_pool, prediction_type="RawFormulaVal", ntree_start=1, ntree_end=7)
    )

    return {
        "file": path.name,
        "floats": [
            [0.75, 999.0, -0.5],
            [-1.1, -42.0, 0.9],
            [0.2, 0.0, -0.1],
            [1.5, 12.3, -1.2],
        ],
        "cats": [
            ["eu", "ent"],
            ["", "free"],
            ["apac", "pro"],
            ["unseen_region", "ent"],
        ],
        "raw": raw,
        "prob_class1": [float(p[1]) if prob_2d.ndim == 2 else float(p) for p in prob_2d],
        "class": cls,
        "staged_1_7": staged_1_7,
    }


def gen_cat_only() -> dict:
    c0_vals = ["10", "20", "-5", "100"]
    c1_vals = ["alpha", "beta", "gamma"]
    rows = []
    y = []
    for i in range(120):
        a = c0_vals[i % len(c0_vals)]
        b = c1_vals[i % len(c1_vals)]
        val = (2.0 if a == "10" else -1.0) + (0.5 if b == "alpha" else -0.25)
        rows.append([a, b])
        y.append(val + 0.01 * (i % 5))

    df = pd.DataFrame(rows, columns=["int_cat", "str_cat"])
    pool = Pool(df, label=y, cat_features=[0, 1])
    model = CatBoostRegressor(iterations=8, depth=3, learning_rate=0.3, random_seed=11, allow_writing_files=False, verbose=0)
    model.fit(pool)

    path = OUT_DIR / "cat_only.cbm"
    model.save_model(str(path))

    test_cats = [["10", "alpha"], ["-5", "gamma"], ["20", "beta"]]
    test_pool = Pool(pd.DataFrame(test_cats, columns=["int_cat", "str_cat"]), cat_features=[0, 1])
    return {
        "file": path.name,
        "cats": test_cats,
        "ints_col0": [10, -5, 20],
        "raw": to_list(model.predict(test_pool, prediction_type="RawFormulaVal")),
    }


def gen_multiclass() -> dict:
    rng = np.random.default_rng(19)
    cats = ["x", "y", "z"]
    rows = []
    labels = []
    for i in range(150):
        f0 = float(rng.normal())
        f1 = float(rng.normal())
        c = cats[i % 3]
        cls = i % 3
        if f0 > 0.6:
            cls = 0
        elif f1 > 0.6:
            cls = 1
        elif c == "z":
            cls = 2
        rows.append([f0, f1, c])
        labels.append(cls)

    cols = ["f0", "f1", "group"]
    pool = Pool(pd.DataFrame(rows, columns=cols), label=labels, cat_features=["group"])
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=10,
        depth=3,
        learning_rate=0.25,
        random_seed=19,
        allow_writing_files=False,
        verbose=0,
    )
    model.fit(pool)

    path = OUT_DIR / "multiclass.cbm"
    model.save_model(str(path))

    test_floats = [[0.9, -0.3], [-0.4, 1.1], [-0.8, -0.7]]
    test_cats = [["x"], ["y"], ["z"]]
    test_df = pd.DataFrame(
        [[test_floats[i][0], test_floats[i][1], test_cats[i][0]] for i in range(3)],
        columns=cols,
    )
    test_pool = Pool(test_df, cat_features=["group"])
    raw_arr = np.asarray(model.predict(test_pool, prediction_type="RawFormulaVal"), dtype=np.float64)
    return {
        "file": path.name,
        "floats": test_floats,
        "cats": test_cats,
        "raw": to_list(raw_arr),
        "prob": to_list(model.predict(test_pool, prediction_type="Probability")),
        "multi_prob": to_list(1.0 / (1.0 + np.exp(-raw_arr))),
        "class": to_list(model.predict(test_pool, prediction_type="Class")),
    }


def gen_uncertainty_reg() -> dict:
    rng = np.random.default_rng(23)
    x = rng.normal(size=(150, 2)).astype(np.float32)
    noise = rng.normal(scale=0.3 + 0.5 * np.abs(x[:, 0]), size=150)
    y = (1.8 * x[:, 0] - 0.6 * x[:, 1] + noise).astype(np.float64)

    cols = ["u0", "u1"]
    model = CatBoostRegressor(
        loss_function="RMSEWithUncertainty",
        iterations=10,
        depth=3,
        learning_rate=0.2,
        random_seed=23,
        allow_writing_files=False,
        verbose=0,
    )
    model.fit(pd.DataFrame(x, columns=cols), y)

    path = OUT_DIR / "uncertainty_reg.cbm"
    model.save_model(str(path))

    test_x = [[0.4, -0.5], [-1.2, 0.8]]
    test_df = pd.DataFrame(test_x, columns=cols)
    return {
        "file": path.name,
        "floats": test_x,
        "rmse_with_uncertainty": to_list(
            model.predict(test_df, prediction_type="RMSEWithUncertainty")
        ),
    }


def gen_text_clf() -> dict:
    phrases_pos = [
        "fast zero allocation inference engine",
        "clean native bindings low latency",
        "high throughput batch prediction fast",
    ]
    phrases_neg = [
        "memory leak crash broken pointer",
        "slow race condition invalid error",
        "corrupted heap timeout failure slow",
    ]
    rows = []
    labels = []
    for i in range(120):
        pos = (i % 2) == 0
        f0 = 0.8 if pos else -0.8
        cat = "prod" if (i % 3 == 0) else "staging"
        txt = phrases_pos[i % len(phrases_pos)] if pos else phrases_neg[i % len(phrases_neg)]
        rows.append([f0 + 0.05 * (i % 4), cat, txt])
        labels.append(1 if pos else 0)

    cols = ["signal", "env", "summary"]
    pool = Pool(
        pd.DataFrame(rows, columns=cols),
        label=labels,
        cat_features=["env"],
        text_features=["summary"],
    )
    model = CatBoostClassifier(iterations=10, depth=3, learning_rate=0.25, random_seed=31, allow_writing_files=False, verbose=0)
    model.fit(pool)

    path = OUT_DIR / "text_clf.cbm"
    model.save_model(str(path))

    test_floats = [[0.9], [-0.7]]
    test_cats = [["prod"], ["staging"]]
    test_texts = [["fast low latency bindings"], ["memory leak broken pointer"]]
    test_df = pd.DataFrame(
        [[test_floats[i][0], test_cats[i][0], test_texts[i][0]] for i in range(2)],
        columns=cols,
    )
    test_pool = Pool(test_df, cat_features=["env"], text_features=["summary"])
    return {
        "file": path.name,
        "floats": test_floats,
        "cats": test_cats,
        "texts": test_texts,
        "raw": to_list(model.predict(test_pool, prediction_type="RawFormulaVal")),
        "staged_0_5": to_list(
            model.predict(test_pool, prediction_type="RawFormulaVal", ntree_start=0, ntree_end=5)
        ),
    }


def gen_emb_reg() -> dict:
    rng = np.random.default_rng(37)
    rows = []
    y = []
    for _ in range(140):
        f0 = float(rng.normal())
        emb = rng.normal(size=4).astype(np.float32)
        target = 1.2 * f0 + 0.9 * float(emb[0]) - 0.7 * float(emb[2])
        rows.append([f0, emb.tolist()])
        y.append(target)

    cols = ["scalar", "vec"]
    pool = Pool(pd.DataFrame(rows, columns=cols), label=y, embedding_features=["vec"])
    model = CatBoostRegressor(iterations=10, depth=3, learning_rate=0.25, random_seed=37, allow_writing_files=False, verbose=0)
    model.fit(pool)

    path = OUT_DIR / "emb_reg.cbm"
    model.save_model(str(path))

    test_floats = [[0.5], [-0.9]]
    test_embs = [
        [[0.25, -0.5, 1.0, 0.1]],
        [[-0.75, 0.4, -0.2, 0.8]],
    ]
    test_df = pd.DataFrame(
        [[test_floats[i][0], test_embs[i][0]] for i in range(2)],
        columns=cols,
    )
    test_pool = Pool(test_df, embedding_features=["vec"])
    return {
        "file": path.name,
        "floats": test_floats,
        "embeddings": test_embs,
        "raw": to_list(model.predict(test_pool, prediction_type="RawFormulaVal")),
        "staged_0_6": to_list(
            model.predict(test_pool, prediction_type="RawFormulaVal", ntree_start=0, ntree_end=6)
        ),
    }


def main() -> None:
    golden = {
        "float_reg": gen_float_reg(),
        "cat_clf": gen_cat_clf(),
        "cat_only": gen_cat_only(),
        "multiclass": gen_multiclass(),
        "uncertainty_reg": gen_uncertainty_reg(),
        "text_clf": gen_text_clf(),
        "emb_reg": gen_emb_reg(),
    }
    out_json = OUT_DIR / "golden.json"
    out_json.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(golden)} synthetic models and {out_json.name}")


if __name__ == "__main__":
    main()
