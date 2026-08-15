"""Диапазоны гиперпараметров для Optuna и Hyperopt — одни и те же.

GridSearch не использую: 2–3 значения на параметр ничего не показывают,
особенно если ExtraTrees всего 4 комбинации.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from hyperopt import hp

INT_KEYS = {
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "min_samples_split",
    "num_leaves",
    "min_child_samples",
    "min_child_weight",
}


def cast_params(params: dict[str, Any]) -> dict[str, Any]:
    """Hyperopt quniform отдаёт float, а модели хотят int."""
    clean: dict[str, Any] = {}
    for key, value in params.items():
        if key in INT_KEYS and value is not None:
            clean[key] = int(value)
        else:
            clean[key] = value
    return clean


def suggest_optuna(
    trial: optuna.Trial,
    name: str,
    scale_pos: float,
    *,
    resampled: bool = False,
) -> dict[str, Any]:
    """Параметры, которые кручу. Не сетка из пары точек."""
    if name == "LogisticRegression":
        return {
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
        }
    if name == "DecisionTree":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 24),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 80),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "ExtraTrees":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 400),
            "max_depth": trial.suggest_int("max_depth", 6, 32),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.2,
                log=True,
            ),
            "num_leaves": trial.suggest_int("num_leaves", 16, 96),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int(
                "min_child_samples",
                5,
                100,
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.5,
                1.0,
            ),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                1e-8,
                10.0,
                log=True,
            ),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 600),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.2,
            log=True,
        ),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "scale_pos_weight": 1.0 if resampled else trial.suggest_float(
            "scale_pos_weight",
            max(scale_pos * 0.3, 1.0),
            scale_pos * 3.0,
            log=True,
        ),
    }


def hyperopt_space(
    name: str,
    scale_pos: float,
    *,
    resampled: bool = False,
) -> dict[str, Any]:
    """То же самое, только через Hyperopt."""
    if name == "LogisticRegression":
        return {
            "C": hp.loguniform("C", np.log(1e-3), np.log(100.0)),
        }
    if name == "DecisionTree":
        return {
            "max_depth": hp.quniform("max_depth", 3, 24, 1),
            "min_samples_leaf": hp.quniform("min_samples_leaf", 1, 80, 1),
            "min_samples_split": hp.quniform("min_samples_split", 2, 40, 1),
            "max_features": hp.uniform("max_features", 0.3, 1.0),
        }
    if name == "ExtraTrees":
        return {
            "n_estimators": hp.quniform("n_estimators", 80, 400, 10),
            "max_depth": hp.quniform("max_depth", 6, 32, 1),
            "min_samples_leaf": hp.quniform("min_samples_leaf", 1, 20, 1),
            "min_samples_split": hp.quniform("min_samples_split", 2, 20, 1),
            "max_features": hp.uniform("max_features", 0.3, 1.0),
        }
    if name == "LightGBM":
        return {
            "n_estimators": hp.quniform("n_estimators", 150, 600, 10),
            "learning_rate": hp.loguniform(
                "learning_rate",
                np.log(0.01),
                np.log(0.2),
            ),
            "num_leaves": hp.quniform("num_leaves", 16, 96, 1),
            "max_depth": hp.quniform("max_depth", 3, 12, 1),
            "min_child_samples": hp.quniform("min_child_samples", 5, 100, 1),
            "subsample": hp.uniform("subsample", 0.5, 1.0),
            "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0),
            "reg_alpha": hp.loguniform("reg_alpha", np.log(1e-8), np.log(10.0)),
            "reg_lambda": hp.loguniform(
                "reg_lambda",
                np.log(1e-8),
                np.log(10.0),
            ),
        }
    return {
        "n_estimators": hp.quniform("n_estimators", 150, 600, 10),
        "learning_rate": hp.loguniform(
            "learning_rate",
            np.log(0.01),
            np.log(0.2),
        ),
        "max_depth": hp.quniform("max_depth", 3, 10, 1),
        "min_child_weight": hp.quniform("min_child_weight", 1, 20, 1),
        "subsample": hp.uniform("subsample", 0.5, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0),
        "reg_alpha": hp.loguniform("reg_alpha", np.log(1e-8), np.log(10.0)),
        "reg_lambda": hp.loguniform("reg_lambda", np.log(1e-8), np.log(10.0)),
        "gamma": hp.uniform("gamma", 0.0, 5.0),
        "scale_pos_weight": (
            1.0
            if resampled
            else hp.loguniform(
                "scale_pos_weight",
                np.log(max(scale_pos * 0.3, 1.0)),
                np.log(scale_pos * 3.0),
            )
        ),
    }
