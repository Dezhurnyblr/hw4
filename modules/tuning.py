"""Optuna и Hyperopt вместо GridSearch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from modules.search_space import (
    cast_params,
    hyperopt_space,
    suggest_optuna,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNE_SAMPLE = 25000
TUNE_FOLDS = 3
OPTUNA_TRIALS = {
    "LogisticRegression": 20,
    "DecisionTree": 25,
    "ExtraTrees": 30,
    "LightGBM": 30,
    "XGBoost": 30,
}
HYPEROPT_TRIALS = {
    "LogisticRegression": 15,
    "DecisionTree": 20,
    "ExtraTrees": 20,
    "LightGBM": 20,
    "XGBoost": 20,
}


@dataclass
class TuneResult:
    """Лучшие параметры, которые нашёл тюнер."""

    source: str
    params: dict[str, Any]
    cv_pr_auc: float
    history: list[float] = field(default_factory=list)


class BayesianTuner:
    """Optuna и Hyperopt на одних и тех же диапазонах."""

    def __init__(
        self,
        make_model: Callable[[], Any],
        fit_model: Callable[..., Any],
        *,
        is_boosting: bool,
        random_state: int = 42,
        resampled: bool = False,
    ) -> None:
        self.make_model = make_model
        self.fit_model = fit_model
        self.is_boosting = is_boosting
        self.random_state = random_state
        self.resampled = resampled

    def subsample(
        self,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        if len(y) <= TUNE_SAMPLE:
            return x, y
        x_s, _, y_s, _ = train_test_split(
            x,
            y,
            train_size=TUNE_SAMPLE,
            random_state=self.random_state,
            stratify=y,
        )
        return x_s, y_s

    def cv_pr_auc(
        self,
        params: dict[str, Any],
        x: pd.DataFrame,
        y: pd.Series,
        *,
        trial: optuna.Trial | None = None,
    ) -> float:
        """Смотрю PR-AUC на фолдах train, test сюда не лезет."""
        kf = StratifiedKFold(
            n_splits=TUNE_FOLDS,
            shuffle=True,
            random_state=self.random_state,
        )
        scores: list[float] = []
        for fold_i, (train_idx, val_idx) in enumerate(kf.split(x, y)):
            model = self.make_model()
            model.set_params(**self._prefixed(model, params))
            x_tr = x.iloc[train_idx]
            y_tr = y.iloc[train_idx]
            x_va = x.iloc[val_idx]
            y_va = y.iloc[val_idx]
            if self.is_boosting:
                model = self.fit_model(model, x_tr, y_tr, x_va, y_va)
            else:
                model.fit(x_tr, y_tr)
            proba = model.predict_proba(x_va)[:, 1]
            scores.append(float(average_precision_score(y_va, proba)))
            if trial is not None:
                trial.report(float(np.mean(scores)), step=fold_i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))

    def run_optuna(
        self,
        name: str,
        x: pd.DataFrame,
        y: pd.Series,
        scale_pos: float,
    ) -> TuneResult:
        n_trials = OPTUNA_TRIALS[name]
        x_s, y_s = self.subsample(x, y)
        history: list[float] = []

        def objective(trial: optuna.Trial) -> float:
            params = suggest_optuna(
                trial,
                name,
                scale_pos,
                resampled=self.resampled,
            )
            score = self.cv_pr_auc(params, x_s, y_s, trial=trial)
            history.append(score)
            return score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=4),
        )
        print(
            f"[Optuna] {name}: trials={n_trials}, sample={len(y_s)}, "
            "metric=PR-AUC, TPE+MedianPruner"
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        params = dict(study.best_params)
        print(
            f"[Optuna] Лучшие параметры: {params}, "
            f"PR-AUC={study.best_value:.4f}"
        )
        return TuneResult("Optuna", params, float(study.best_value), history)

    def run_hyperopt(
        self,
        name: str,
        x: pd.DataFrame,
        y: pd.Series,
        scale_pos: float,
    ) -> TuneResult:
        n_trials = HYPEROPT_TRIALS[name]
        x_s, y_s = self.subsample(x, y)
        space = hyperopt_space(name, scale_pos, resampled=self.resampled)
        history: list[float] = []

        def objective(raw: dict[str, Any]) -> dict[str, Any]:
            params = cast_params(raw)
            score = self.cv_pr_auc(params, x_s, y_s)
            history.append(score)
            return {"loss": -score, "status": STATUS_OK, "pr_auc": score}

        trials = Trials()
        print(
            f"[Hyperopt] {name}: trials={n_trials}, sample={len(y_s)}, "
            "metric=PR-AUC, TPE"
        )
        best = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=n_trials,
            trials=trials,
            rstate=np.random.default_rng(self.random_state),
            show_progressbar=False,
        )
        params = cast_params(space_eval(space, best))
        best_score = -float(trials.best_trial["result"]["loss"])
        print(
            f"[Hyperopt] Лучшие параметры: {params}, "
            f"PR-AUC={best_score:.4f}"
        )
        return TuneResult("Hyperopt", params, float(best_score), history)

    def pick_better(
        self,
        first: TuneResult,
        second: TuneResult,
        name: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> TuneResult:
        """Кто лучше на val — того и беру. Test не смотрю."""
        scores = {}
        for result in (first, second):
            model = self.make_model()
            model.set_params(**self._prefixed(model, result.params))
            if self.is_boosting:
                model = self.fit_model(
                    model,
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                )
            else:
                model.fit(x_train, y_train)
            proba = model.predict_proba(x_val)[:, 1]
            scores[result.source] = float(
                average_precision_score(y_val, proba)
            )
            print(
                f"[Tuner] {result.source} на val: "
                f"PR-AUC={scores[result.source]:.4f}"
            )
        winner = first if scores[first.source] >= scores[second.source] else second
        print(
            f"[Tuner] Для {name} беру {winner.source} "
            f"(val PR-AUC={scores[winner.source]:.4f})"
        )
        return winner

    def _prefixed(self, model: Any, params: dict[str, Any]) -> dict[str, Any]:
        if hasattr(model, "named_steps") and "clf" in getattr(
            model,
            "named_steps",
            {},
        ):
            return {f"clf__{key}": value for key, value in params.items()}
        return params
