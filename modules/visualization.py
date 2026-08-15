"""Графики в output/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
)


class DataVisualizer:
    """Сохраняю картинки в output/."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", context="notebook")

    def _save(self, fig: plt.Figure, name: str) -> Path:
        path = self.output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Сохранено: {path}")
        return path

    def plot_class_balance(
        self,
        y: Any,
        *,
        filename: str = "class_balance.png",
    ) -> Path:
        """Сколько legit / fraud."""
        counts = pd.Series(np.asarray(y)).value_counts().sort_index()
        labels = ["legit (0)", "fraud (1)"]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            x=labels,
            y=counts.values,
            ax=ax,
            hue=labels,
            legend=False,
            palette="Set2",
        )
        ax.set_title("Credit Card Fraud: баланс классов")
        ax.set_ylabel("Число транзакций")
        for index, value in enumerate(counts.values):
            ax.text(index, value, f"{value:,}", ha="center", va="bottom")
        return self._save(fig, filename)

    def plot_cv_pr_auc(
        self,
        table: pd.DataFrame,
        *,
        filename: str = "cv_pr_auc.png",
    ) -> Path:
        """PR-AUC по CV."""
        data = table.sort_values("pr_auc_mean", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(
            data["model"],
            data["pr_auc_mean"],
            yerr=data["pr_auc_std"],
            capsize=4,
            color="steelblue",
        )
        ax.set_title("PR-AUC, StratifiedKFold(5), mean ± std")
        ax.set_ylabel("PR-AUC")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        return self._save(fig, filename)

    def plot_metrics_comparison(
        self,
        summary: pd.DataFrame,
        *,
        filename: str = "metrics_comparison.png",
    ) -> Path:
        """Метрики на тесте рядом."""
        cols = ["recall", "f1", "f2", "roc_auc"]
        long = summary.melt(
            id_vars="model",
            value_vars=cols,
            var_name="metric",
            value_name="value",
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(
            data=long,
            x="model",
            y="value",
            hue="metric",
            ax=ax,
            palette="muted",
        )
        ax.set_title("Тест (один раз): Recall / F1 / F2 / ROC-AUC")
        ax.set_xlabel("Модель")
        ax.set_ylabel("Значение")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Метрика")
        return self._save(fig, filename)

    def plot_confusion_matrix(
        self,
        matrix: Any,
        *,
        title: str = "Матрица ошибок",
        filename: str = "confusion_matrix.png",
    ) -> Path:
        """Матрица ошибок."""
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=("legit", "fraud"),
            yticklabels=("legit", "fraud"),
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Предсказано")
        ax.set_ylabel("Истина")
        return self._save(fig, filename)

    def plot_roc_curves(
        self,
        y_true: Any,
        proba_by_model: dict[str, Any],
        *,
        filename: str = "roc_curves.png",
    ) -> Path:
        """ROC на тесте."""
        fig, ax = plt.subplots(figsize=(7, 6))
        for name, proba in proba_by_model.items():
            fpr, tpr, _ = roc_curve(y_true, proba)
            ax.plot(fpr, tpr, label=name)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_title("ROC-кривые (hold-out test)")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(loc="lower right")
        return self._save(fig, filename)

    def plot_pr_curves(
        self,
        y_true: Any,
        proba_by_model: dict[str, Any],
        *,
        filename: str = "pr_curves.png",
    ) -> Path:
        """PR-кривые на тесте."""
        fig, ax = plt.subplots(figsize=(7, 6))
        for name, proba in proba_by_model.items():
            precision, recall, _ = precision_recall_curve(y_true, proba)
            ax.plot(recall, precision, label=name)
        ax.set_title("Precision-Recall кривые (hold-out test)")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right")
        return self._save(fig, filename)

    def plot_feature_importance(
        self,
        importances: Any,
        feature_names: tuple[str, ...] | list[str],
        *,
        title: str = "Важность признаков",
        filename: str = "feature_importance.png",
        top_n: int = 15,
    ) -> Path:
        """Какие признаки модель считает важными."""
        values = np.asarray(importances, dtype=float)
        names = np.asarray(feature_names)
        order = np.argsort(values)[::-1][:top_n]
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(
            x=values[order],
            y=names[order],
            ax=ax,
            color="steelblue",
        )
        ax.set_title(title)
        ax.set_xlabel("Важность")
        ax.set_ylabel("Признак")
        return self._save(fig, filename)

    def plot_learning_curves(
        self,
        curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        filename: str = "learning_curves.png",
    ) -> Path:
        """Train vs val при разном размере выборки."""
        n_models = len(curves)
        cols = 2
        rows = int(np.ceil(n_models / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(10, 3.2 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (name, (sizes, train, val)) in zip(
            axes_flat,
            curves.items(),
        ):
            ax.plot(sizes, train.mean(axis=1), "o-", label="train")
            ax.plot(sizes, val.mean(axis=1), "o-", label="val")
            ax.set_title(name)
            ax.set_xlabel("Размер train")
            ax.set_ylabel("PR-AUC")
            ax.set_ylim(0, 1.05)
            ax.legend()
        for ax in axes_flat[n_models:]:
            ax.axis("off")
        fig.suptitle("Learning curves: большой gap = переобучение")
        return self._save(fig, filename)

    def plot_validation_curve(
        self,
        param_range: Any,
        train_scores: np.ndarray,
        val_scores: np.ndarray,
        *,
        param_name: str,
        title: str,
        filename: str = "validation_curve.png",
    ) -> Path:
        """Метрика vs один гиперпараметр."""
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(param_range, train_scores.mean(axis=1), "o-", label="train")
        ax.plot(param_range, val_scores.mean(axis=1), "o-", label="val")
        ax.set_title(title)
        ax.set_xlabel(param_name)
        ax.set_ylabel("PR-AUC")
        ax.set_ylim(0, 1.05)
        ax.legend()
        return self._save(fig, filename)

    def plot_imbalance_comparison(
        self,
        table: pd.DataFrame,
        *,
        filename: str = "imbalance_strategies.png",
    ) -> Path:
        """Какой способ дисбаланса лучше."""
        data = table.sort_values("pr_auc_mean", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(
            data["strategy"],
            data["pr_auc_mean"],
            yerr=data["pr_auc_std"],
            capsize=4,
            color="teal",
        )
        ax.set_title("Дисбаланс: PR-AUC по стратегиям (CV, не test)")
        ax.set_ylabel("PR-AUC")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=15)
        return self._save(fig, filename)

    def plot_tuner_history(
        self,
        optuna_scores: list[float],
        hyperopt_scores: list[float],
        *,
        filename: str = "tuner_history.png",
    ) -> Path:
        """Как шли trials у Optuna и Hyperopt."""
        fig, ax = plt.subplots(figsize=(8, 4))
        if optuna_scores:
            ax.plot(optuna_scores, label="Optuna", marker="o", markersize=3)
        if hyperopt_scores:
            ax.plot(
                hyperopt_scores,
                label="Hyperopt",
                marker="o",
                markersize=3,
            )
        ax.set_title("Подбор гиперпараметров: PR-AUC по trial")
        ax.set_xlabel("Trial")
        ax.set_ylabel("PR-AUC (CV)")
        ax.legend()
        return self._save(fig, filename)

    def plot_overfit_gap(
        self,
        table: pd.DataFrame,
        *,
        filename: str = "overfit_gap.png",
    ) -> Path:
        """Train / val / test рядом — видно если переобучилась."""
        long = table.melt(
            id_vars="split",
            value_vars=["pr_auc", "roc_auc", "f1", "recall"],
            var_name="metric",
            value_name="value",
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(
            data=long,
            x="metric",
            y="value",
            hue="split",
            ax=ax,
            palette="muted",
        )
        ax.set_title("Переобучение: train vs val vs test")
        ax.set_ylim(0, 1.05)
        ax.legend(title="Split")
        return self._save(fig, filename)

    def plot_boosting_history(
        self,
        evals_result: dict[str, Any],
        *,
        filename: str = "boosting_history.png",
    ) -> Path:
        """Метрика бустинга по итерациям (train vs val)."""
        fig, ax = plt.subplots(figsize=(7, 4))
        plotted = False
        for set_name, metrics in evals_result.items():
            if not isinstance(metrics, dict):
                continue
            for metric_name, values in metrics.items():
                ax.plot(values, label=f"{set_name}/{metric_name}")
                plotted = True
        if not plotted:
            ax.text(0.5, 0.5, "нет истории обучения", ha="center")
        ax.set_title("Бустинг: train vs validation по итерациям")
        ax.set_xlabel("Итерация")
        ax.set_ylabel("Метрика")
        ax.legend()
        return self._save(fig, filename)
