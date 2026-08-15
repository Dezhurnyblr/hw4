"""Дисбаланс: веса классов, undersample, SMOTE.

SMOTE только на train-фолде через Pipeline, иначе будет утечка.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

IMBALANCE_SAMPLE = 25000
N_SPLITS = 3


def _safe_k_neighbors(y: pd.Series | np.ndarray) -> int:
    n_pos = int(np.asarray(y).sum())
    return max(1, min(5, n_pos - 1))


class SafeSMOTE(SMOTE):
    """Если фрода мало, обычный k=5 падает — подстраиваю."""

    def fit_resample(self, X, y, **params):
        y_arr = np.asarray(y)
        n_pos = int((y_arr == 1).sum())
        if n_pos < 2:
            return np.asarray(X), y_arr
        self.set_params(k_neighbors=max(1, min(5, n_pos - 1)))
        return super().fit_resample(X, y, **params)


def _disable_weights(estimator: Any) -> Any:
    """После SMOTE веса классов уже ни к чему."""
    model = clone(estimator)
    params = {}
    if hasattr(model, "class_weight"):
        params["class_weight"] = None
    if hasattr(model, "scale_pos_weight"):
        params["scale_pos_weight"] = 1.0
    if params:
        try:
            model.set_params(**params)
        except ValueError:
            pass
    return model


def make_sampler_pipeline(
    estimator: Any,
    strategy: str,
    *,
    random_state: int = 42,
    y_hint: pd.Series | np.ndarray | None = None,
) -> Any:
    """Собираю Pipeline: сначала ресэмплинг, потом модель."""
    k = _safe_k_neighbors(y_hint) if y_hint is not None else 5
    if strategy == "class_weight":
        return clone(estimator)
    clf = _disable_weights(estimator)
    if strategy == "undersample":
        return ImbPipeline(
            [
                (
                    "under",
                    RandomUnderSampler(
                        sampling_strategy=0.1,
                        random_state=random_state,
                    ),
                ),
                ("clf", clf),
            ]
        )
    if strategy == "smote":
        return ImbPipeline(
            [
                (
                    "over",
                    SafeSMOTE(
                        sampling_strategy=0.1,
                        k_neighbors=k,
                        random_state=random_state,
                    ),
                ),
                ("clf", clf),
            ]
        )
    return ImbPipeline(
        [
            (
                "over",
                SafeSMOTE(
                    sampling_strategy=0.05,
                    k_neighbors=k,
                    random_state=random_state,
                ),
            ),
            (
                "under",
                RandomUnderSampler(
                    sampling_strategy=0.2,
                    random_state=random_state,
                ),
            ),
            ("clf", clf),
        ]
    )


class ImbalanceBench:
    """Сравниваю class_weight, undersample, SMOTE и связку."""

    STRATEGIES = (
        "class_weight",
        "undersample",
        "smote",
        "smote_under",
    )

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.best_strategy = "class_weight"
        self.table: pd.DataFrame | None = None

    def compare(
        self,
        estimator: Any,
        x: pd.DataFrame,
        y: pd.Series,
        *,
        fit_fn: Callable[..., Any] | None = None,
        is_boosting: bool = False,
    ) -> pd.DataFrame:
        """Сравнение на train. Test не трогаю."""
        x_s, y_s = self._subsample(x, y)
        kf = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=self.random_state,
        )
        rows: list[dict[str, Any]] = []
        print(
            "[Imbalance] Сравнение стратегий "
            f"(sample={len(y_s)}, cv={N_SPLITS}, метрика=PR-AUC)"
        )
        print(
            "[Imbalance] Ресэмплинг только на train-фолде, без утечки."
        )
        for strategy in self.STRATEGIES:
            pr_scores: list[float] = []
            roc_scores: list[float] = []
            rec_scores: list[float] = []
            print(f"[Imbalance] {strategy} ...")
            for train_idx, val_idx in kf.split(x_s, y_s):
                x_tr = x_s.iloc[train_idx]
                y_tr = y_s.iloc[train_idx]
                x_va = x_s.iloc[val_idx]
                y_va = y_s.iloc[val_idx]
                model = make_sampler_pipeline(
                    estimator,
                    strategy,
                    random_state=self.random_state,
                    y_hint=y_tr,
                )
                try:
                    if is_boosting and fit_fn is not None:
                        model = fit_fn(model, x_tr, y_tr, x_va, y_va)
                    else:
                        model.fit(x_tr, y_tr)
                except ValueError as exc:
                    print(f"     пропуск фолда: {exc}")
                    continue
                proba = model.predict_proba(x_va)[:, 1]
                pred = (proba >= 0.5).astype(int)
                pr_scores.append(float(average_precision_score(y_va, proba)))
                roc_scores.append(float(roc_auc_score(y_va, proba)))
                rec_scores.append(
                    float(recall_score(y_va, pred, zero_division=0))
                )
            if not pr_scores:
                pr_scores = [0.0]
                roc_scores = [0.0]
                rec_scores = [0.0]
            pr_arr = np.asarray(pr_scores)
            rows.append(
                {
                    "strategy": strategy,
                    "pr_auc_mean": round(float(pr_arr.mean()), 4),
                    "pr_auc_std": round(float(pr_arr.std()), 4),
                    "roc_auc_mean": round(float(np.mean(roc_scores)), 4),
                    "recall_mean": round(float(np.mean(rec_scores)), 4),
                }
            )
            print(
                f"     PR-AUC={pr_arr.mean():.4f} ± {pr_arr.std():.4f}, "
                f"recall={np.mean(rec_scores):.4f}"
            )

        table = pd.DataFrame(rows).sort_values(
            "pr_auc_mean",
            ascending=False,
        )
        self.table = table
        self.best_strategy = str(table.iloc[0]["strategy"])
        print("\n[Imbalance] Итог:")
        print(table.to_string(index=False))
        print(f"[Imbalance] Выбрана стратегия: {self.best_strategy}")
        return table

    def wrap(
        self,
        estimator: Any,
        y: pd.Series,
        strategy: str | None = None,
    ) -> Any:
        """Оборачиваю модель в Pipeline с выбранной стратегией."""
        chosen = strategy or self.best_strategy
        return make_sampler_pipeline(
            estimator,
            chosen,
            random_state=self.random_state,
            y_hint=y,
        )

    def _subsample(
        self,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        if len(y) <= IMBALANCE_SAMPLE:
            return x, y
        x_s, _, y_s, _ = train_test_split(
            x,
            y,
            train_size=IMBALANCE_SAMPLE,
            random_state=self.random_state,
            stratify=y,
        )
        return x_s, y_s
