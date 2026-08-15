"""Модели, CV, Optuna/Hyperopt."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import (
    LGBMClassifier,
    early_stopping,
    log_evaluation,
    record_evaluation,
)
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from modules.imbalance import ImbalanceBench
from modules.tuning import BayesianTuner, TuneResult

N_SPLITS = 5
BOOSTING = {"LightGBM", "XGBoost"}
EARLY_STOPPING_ROUNDS = 50


def scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    """Для XGBoost: сколько легитимных на один фрод."""
    y_arr = np.asarray(y)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    return n_neg / max(n_pos, 1)


def estimator_step(model: Any) -> Any:
    """Если модель в Pipeline — достаю сам классификатор."""
    steps = getattr(model, "named_steps", None)
    if steps and "clf" in steps:
        return steps["clf"]
    return model


def prefix_params(model: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Для Pipeline параметры надо писать как clf__имя."""
    steps = getattr(model, "named_steps", None)
    if steps and "clf" in steps:
        return {f"clf__{key}": value for key, value in params.items()}
    return params


class ClassifierBench:
    """Dummy, логрег, дерево, ExtraTrees и два бустинга."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.models: dict[str, Any] = {}
        self.fitted: dict[str, Any] = {}
        self.fold_pr: dict[str, np.ndarray] = {}
        self.fold_roc: dict[str, np.ndarray] = {}
        self.best_params: dict[str, Any] | None = None
        self.tune_source: str | None = None
        self.evals_result: dict[str, Any] | None = None
        self.imbalance = ImbalanceBench(random_state=random_state)
        self.imbalance_strategy = "class_weight"
        self.optuna_result: TuneResult | None = None
        self.hyperopt_result: TuneResult | None = None

    def _make_models(self, y_train: pd.Series) -> dict[str, Any]:
        """Собираю модели."""
        scale_pos = scale_pos_weight(y_train)
        seed = self.random_state
        return {
            "Dummy": DummyClassifier(strategy="most_frequent"),
            "LogisticRegression": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=seed,
            ),
            "DecisionTree": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=seed,
            ),
            "ExtraTrees": ExtraTreesClassifier(
                n_estimators=150,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.0,
                reg_lambda=0.0,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
                verbosity=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=400,
                max_depth=4,
                learning_rate=0.05,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.0,
                reg_lambda=1.0,
                scale_pos_weight=scale_pos,
                eval_metric="aucpr",
                n_jobs=-1,
                random_state=seed,
            ),
        }

    def build(self, y_train: pd.Series) -> dict[str, Any]:
        """Печатаю, какие модели беру."""
        self.models = self._make_models(y_train)
        scale_pos = scale_pos_weight(y_train)
        print("[ClassifierBench] Модели:")
        print("  Dummy            — baseline")
        print("  LogisticRegression — линейная")
        print("  DecisionTree     — простое дерево")
        print("  ExtraTrees       — бэггинг")
        print("  LightGBM, XGBoost — два бустинга")
        print(f"[ClassifierBench] scale_pos_weight={scale_pos:.1f}")
        return self.models

    def compare_imbalance(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        *,
        probe: str = "ExtraTrees",
        wrap: str | None = None,
    ) -> pd.DataFrame:
        """Сравниваю способы борьбы с дисбалансом."""
        probe_model = self.models[probe]
        is_boosting = probe in BOOSTING
        table = self.imbalance.compare(
            probe_model,
            x,
            y,
            fit_fn=(
                (
                    lambda model, x_tr, y_tr, x_va, y_va, name=probe: (
                        self._fit_boosting(
                            name,
                            model,
                            x_tr,
                            y_tr,
                            x_va,
                            y_va,
                            record=False,
                        )
                    )
                )
                if is_boosting
                else None
            ),
            is_boosting=is_boosting,
        )
        self.imbalance_strategy = self.imbalance.best_strategy
        target = wrap or probe
        if self.imbalance_strategy == "class_weight":
            print(
                "[Imbalance] Оставляю class_weight / scale_pos_weight."
            )
            return table
        if target == "Dummy":
            return table
        print(
            f"[Imbalance] {target} → Pipeline({self.imbalance_strategy})"
        )
        self.models[target] = self.imbalance.wrap(
            self.models[target],
            y,
            self.imbalance_strategy,
        )
        return table

    def cross_validate(
        self,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """5 фолдов, считаю PR-AUC и ROC-AUC."""
        kf = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=self.random_state,
        )
        self.fold_pr = {}
        self.fold_roc = {}
        for name, template in self.models.items():
            pr_scores: list[float] = []
            roc_scores: list[float] = []
            print(f"[CV] {name} ...")
            for train_idx, val_idx in kf.split(x, y):
                model = clone(template)
                x_tr = x.iloc[train_idx]
                y_tr = y.iloc[train_idx]
                x_va = x.iloc[val_idx]
                y_va = y.iloc[val_idx]
                if name in BOOSTING:
                    model = self._fit_boosting(
                        name,
                        model,
                        x_tr,
                        y_tr,
                        x_va,
                        y_va,
                        record=False,
                    )
                else:
                    model.fit(x_tr, y_tr)
                proba = model.predict_proba(x_va)[:, 1]
                pr_scores.append(
                    float(average_precision_score(y_va, proba))
                )
                roc_scores.append(float(roc_auc_score(y_va, proba)))
            self.fold_pr[name] = np.asarray(pr_scores)
            self.fold_roc[name] = np.asarray(roc_scores)
            print(
                f"     PR-AUC={self.fold_pr[name].mean():.4f} "
                f"± {self.fold_pr[name].std():.4f}"
            )
        return self.fold_pr, self.fold_roc

    def fit_one(
        self,
        name: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> Any:
        """Учу модель. Бустинги стопаю по val, не по test."""
        model = clone(self.models[name])
        print(f"[ClassifierBench] Обучение: {name}")
        if name in BOOSTING and x_val is not None and y_val is not None:
            model = self._fit_boosting(
                name,
                model,
                x_train,
                y_train,
                x_val,
                y_val,
            )
        else:
            if name in BOOSTING:
                print(
                    "[ClassifierBench] бустинг без val — early stopping не включится"
                )
            model.fit(x_train, y_train)
        self.fitted[name] = model
        return model

    def predict_proba(
        self,
        name: str,
        x_test: pd.DataFrame,
    ) -> np.ndarray:
        """Вероятность класса fraud=1."""
        return self.fitted[name].predict_proba(x_test)[:, 1]

    def predict_at(
        self,
        y_proba: np.ndarray,
        threshold: float,
    ) -> np.ndarray:
        """Метки по подобранному порогу."""
        return (np.asarray(y_proba) >= threshold).astype(int)

    def tune(
        self,
        name: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> dict[str, Any]:
        """Кручу Optuna и Hyperopt, беру того кто лучше на val."""
        if name == "Dummy":
            print("[Tuner] Dummy не кручу")
            return {}

        scale_pos = scale_pos_weight(y_train)
        tuner = BayesianTuner(
            make_model=lambda: clone(self.models[name]),
            fit_model=lambda model, x_tr, y_tr, x_va, y_va: (
                self._fit_boosting(
                    name,
                    model,
                    x_tr,
                    y_tr,
                    x_va,
                    y_va,
                    record=False,
                )
            ),
            is_boosting=name in BOOSTING,
            random_state=self.random_state,
            resampled=self.imbalance_strategy != "class_weight",
        )
        self.optuna_result = tuner.run_optuna(
            name,
            x_train,
            y_train,
            scale_pos,
        )
        self.hyperopt_result = tuner.run_hyperopt(
            name,
            x_train,
            y_train,
            scale_pos,
        )
        winner = tuner.pick_better(
            self.optuna_result,
            self.hyperopt_result,
            name,
            x_train,
            y_train,
            x_val,
            y_val,
        )
        self.best_params = dict(winner.params)
        self.tune_source = winner.source
        best = clone(self.models[name])
        best.set_params(**prefix_params(best, self.best_params))
        self.models[name] = best
        print(
            f"[Tuner] Итог: {self.tune_source}, params={self.best_params}"
        )
        return self.best_params

    def _fit_boosting(
        self,
        name: str,
        model: Any,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        *,
        record: bool = True,
    ) -> Any:
        """Early stopping на val. Test сюда не передаю."""
        eval_sets = [(x_train, y_train), (x_val, y_val)]
        pipe = hasattr(model, "named_steps") and "clf" in getattr(
            model,
            "named_steps",
            {},
        )
        if name == "LightGBM":
            evals: dict[str, Any] = {}
            callbacks = [
                early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                log_evaluation(0),
                record_evaluation(evals),
            ]
            fit_kw: dict[str, Any]
            if pipe:
                fit_kw = {
                    "clf__eval_X": (x_train, x_val),
                    "clf__eval_y": (y_train, y_val),
                    "clf__eval_metric": "average_precision",
                    "clf__callbacks": callbacks,
                }
            else:
                fit_kw = {
                    "eval_X": (x_train, x_val),
                    "eval_y": (y_train, y_val),
                    "eval_metric": "average_precision",
                    "callbacks": callbacks,
                }
            model.fit(x_train, y_train, **fit_kw)
            if record:
                self.evals_result = evals
            return model

        clf = estimator_step(model)
        clf.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        if pipe:
            model.fit(
                x_train,
                y_train,
                clf__eval_set=eval_sets,
                clf__verbose=False,
            )
        else:
            model.fit(
                x_train,
                y_train,
                eval_set=eval_sets,
                verbose=False,
            )
        if record and hasattr(clf, "evals_result"):
            self.evals_result = clf.evals_result()
        return model
