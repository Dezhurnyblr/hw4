"""Метрики, CV-сводка, paired t-test и подбор порога."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET_NAMES = ("legit", "fraud")
COMPLEXITY = {
    "Dummy": 0,
    "LogisticRegression": 1,
    "DecisionTree": 2,
    "ExtraTrees": 3,
    "LightGBM": 4,
    "XGBoost": 4,
}


class ModelEvaluator:
    """PR-AUC главная. Accuracy при таком дисбалансе врёт."""

    def metrics(
        self,
        y_true: Any,
        y_pred: Any,
        y_proba: Any | None = None,
    ) -> dict[str, Any]:
        """Precision/Recall/F1/F2 + ROC-AUC и PR-AUC."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        result: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(
                precision_score(y_true, y_pred, zero_division=0)
            ),
            "recall": float(
                recall_score(y_true, y_pred, zero_division=0)
            ),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "f2": float(
                fbeta_score(y_true, y_pred, beta=2, zero_division=0)
            ),
            "roc_auc": float("nan"),
            "avg_precision": float("nan"),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
            "report": classification_report(
                y_true,
                y_pred,
                target_names=TARGET_NAMES,
                digits=4,
                zero_division=0,
            ),
        }
        if y_proba is not None:
            result["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            result["avg_precision"] = float(
                average_precision_score(y_true, y_proba)
            )
        return result

    def print_report(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        title: str,
        y_proba: Any | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Печатаю метрики. Accuracy не для выбора модели."""
        result = self.metrics(y_true, y_pred, y_proba)
        print(f"\n[{title}]")
        if threshold is not None:
            print(f"Threshold:     {threshold:.3f} (не дефолтные 0.5)")
        print(
            f"Accuracy:      {result['accuracy']:.4f} "
            "(accuracy при дисбалансе врёт)"
        )
        print(f"Precision:     {result['precision']:.4f}")
        print(f"Recall:        {result['recall']:.4f}")
        print(f"F1:            {result['f1']:.4f}")
        print(f"F2:            {result['f2']:.4f}")
        print(f"ROC-AUC:       {result['roc_auc']:.4f}")
        print(f"PR-AUC:        {result['avg_precision']:.4f}")
        print(result["report"])
        return result

    def best_threshold(
        self,
        y_true: Any,
        y_proba: Any,
        *,
        beta: float = 1.0,
    ) -> tuple[float, float]:
        """Порог на val по F-beta. 0.5 тут плохой дефолт."""
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        thresholds = np.linspace(0.05, 0.95, 91)
        best_thr = 0.5
        best_score = -1.0
        for thr in thresholds:
            pred = (y_proba >= thr).astype(int)
            score = float(
                fbeta_score(y_true, pred, beta=beta, zero_division=0)
            )
            if score > best_score:
                best_score = score
                best_thr = float(thr)
        print(
            f"[Evaluator] Лучший порог по F{beta:g} "
            f"на val: {best_thr:.3f} (F={best_score:.4f})"
        )
        return best_thr, best_score

    def cv_table(
        self,
        fold_pr: dict[str, np.ndarray],
        fold_roc: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Сводка по фолдам, mean и std."""
        rows = []
        for name, pr_scores in fold_pr.items():
            roc_scores = fold_roc[name]
            rows.append(
                {
                    "model": name,
                    "pr_auc_mean": round(float(pr_scores.mean()), 4),
                    "pr_auc_std": round(float(pr_scores.std()), 4),
                    "roc_auc_mean": round(float(roc_scores.mean()), 4),
                    "roc_auc_std": round(float(roc_scores.std()), 4),
                }
            )
        table = pd.DataFrame(rows).sort_values(
            "pr_auc_mean",
            ascending=False,
        )
        print("\nCV StratifiedKFold(5), метрика выбора = PR-AUC:")
        print(table.to_string(index=False))
        return table

    def pick_best(
        self,
        fold_pr: dict[str, np.ndarray],
        *,
        alpha: float = 0.05,
    ) -> str:
        """Лучшая по PR-AUC. Если t-test незначим — беру более простую."""
        means = {
            name: float(scores.mean())
            for name, scores in fold_pr.items()
            if name != "Dummy"
        }
        ranked = sorted(means, key=means.get, reverse=True)
        top = ranked[0]
        second = ranked[1]
        stat, p_value = ttest_rel(fold_pr[top], fold_pr[second])
        print(
            f"\n[Evaluator] paired t-test по фолдам: "
            f"{top} vs {second}"
        )
        print(f"t={stat:.3f}, p={p_value:.4f}")
        significant = (not np.isnan(p_value)) and (p_value < alpha)
        if significant:
            print(
                f"[Evaluator] Разница значимая (p<{alpha}), беру {top}"
            )
            return top

        chosen = min(
            (top, second),
            key=lambda name: COMPLEXITY[name],
        )
        print(
            f"[Evaluator] Разница незначимая (p>={alpha}), "
            f"беру более простую: {chosen}"
        )
        return chosen

    def overfit_table(
        self,
        *,
        y_train: Any,
        p_train: Any,
        y_val: Any,
        p_val: Any,
        y_test: Any | None = None,
        p_test: Any | None = None,
        threshold: float = 0.5,
        gap_limit: float = 0.12,
    ) -> pd.DataFrame:
        """Train vs val. Если на train космос, а на val нет — переобучение."""
        parts: list[tuple[str, Any, Any]] = [
            ("train", y_train, p_train),
            ("val", y_val, p_val),
        ]
        if y_test is not None and p_test is not None:
            parts.append(("test", y_test, p_test))

        rows = []
        metrics_by_split: dict[str, dict[str, Any]] = {}
        for split_name, y_true, y_proba in parts:
            pred = (np.asarray(y_proba) >= threshold).astype(int)
            scored = self.metrics(y_true, pred, y_proba)
            metrics_by_split[split_name] = scored
            rows.append(
                {
                    "split": split_name,
                    "pr_auc": round(scored["avg_precision"], 4),
                    "roc_auc": round(scored["roc_auc"], 4),
                    "f1": round(scored["f1"], 4),
                    "recall": round(scored["recall"], 4),
                    "precision": round(scored["precision"], 4),
                }
            )
        table = pd.DataFrame(rows)
        train_pr = metrics_by_split["train"]["avg_precision"]
        val_pr = metrics_by_split["val"]["avg_precision"]
        gap = float(train_pr - val_pr)
        print("\n[Overfit] train / val / test (порог с val, test не для выбора):")
        print(table.to_string(index=False))
        print(f"[Overfit] gap PR-AUC(train-val)={gap:.4f}")
        if gap >= gap_limit:
            print(
                f"[Overfit] Похоже на переобучение: gap ≥ {gap_limit}. "
                "Смотри learning curves."
            )
        else:
            print(
                f"[Overfit] Gap < {gap_limit}, на валидации не разваливается."
            )
        if "test" in metrics_by_split:
            val_test = abs(
                metrics_by_split["val"]["avg_precision"]
                - metrics_by_split["test"]["avg_precision"]
            )
            print(
                f"[Overfit] |PR-AUC(val-test)|={val_test:.4f} "
                "(если близко — на тесте не подгонялся)"
            )
        return table

    def to_row(
        self,
        name: str,
        result: dict[str, Any],
        *,
        pr_auc_cv: str = "",
    ) -> pd.DataFrame:
        """Строка в финальную таблицу. Test один раз."""
        return pd.DataFrame(
            [
                {
                    "model": name,
                    "pr_auc_cv": pr_auc_cv,
                    "pr_auc_test": round(result["avg_precision"], 4),
                    "roc_auc": round(result["roc_auc"], 4),
                    "precision": round(result["precision"], 4),
                    "recall": round(result["recall"], 4),
                    "f1": round(result["f1"], 4),
                    "f2": round(result["f2"], 4),
                    "accuracy": round(result["accuracy"], 4),
                }
            ]
        )
