"""Домашняя работа №4 — тема 6: Credit Card Fraud Detection."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold,
    learning_curve,
    train_test_split,
    validation_curve,
)

matplotlib.use("Agg")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from modules import (  # noqa: E402
    ClassifierBench,
    DataVisualizer,
    FraudDataset,
    ModelEvaluator,
    estimator_step,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"
CURVE_SAMPLE = 25000


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def feature_scores(model: Any) -> np.ndarray | None:
    """Важность признаков (или |coef_| у логрега)."""
    model = estimator_step(model)
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    if hasattr(model, "coef_"):
        return np.abs(np.asarray(model.coef_).ravel())
    return None


def _limit_jobs(estimator: Any) -> Any:
    """На Windows n_jobs=-1 внутри learning_curve иногда плодит процессы."""
    model = clone(estimator)
    inner = estimator_step(model)
    if hasattr(inner, "n_jobs"):
        try:
            inner.set_params(n_jobs=1)
        except ValueError:
            pass
    return model


def subsample_cv(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Кусок данных для кривых, чтобы не ждать полчаса."""
    if len(y) <= CURVE_SAMPLE:
        return x, y
    x_s, _, y_s, _ = train_test_split(
        x,
        y,
        train_size=CURVE_SAMPLE,
        random_state=random_state,
        stratify=y,
    )
    return x_s, y_s


def collect_learning_curves(
    bench: ClassifierBench,
    x: pd.DataFrame,
    y: pd.Series,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Смотрю, как метрика растёт с размером выборки."""
    x_s, y_s = subsample_cv(x, y)
    kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, template in bench.models.items():
        if name == "Dummy":
            continue
        print(f"[LearningCurve] {name}")
        estimator = _limit_jobs(template)
        inner = estimator_step(estimator)
        if hasattr(inner, "n_estimators"):
            try:
                current = int(inner.get_params().get("n_estimators", 80))
                inner.set_params(n_estimators=min(current, 80))
            except (ValueError, TypeError):
                pass
        sizes, train, val = learning_curve(
            estimator,
            x_s,
            y_s,
            cv=kf,
            scoring="average_precision",
            train_sizes=np.linspace(0.25, 1.0, 4),
            n_jobs=1,
            shuffle=True,
            random_state=42,
        )
        gap = float(train.mean() - val.mean())
        flag = " → переобучение" if gap >= 0.12 else ""
        print(f"     gap train-val={gap:.3f}{flag}")
        curves[name] = (sizes, train, val)
    return curves


def collect_validation_curve(
    model: Any,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Один параметр vs метрика — удобно увидеть переобучение."""
    x_s, y_s = subsample_cv(x, y)
    kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    if name in {"ExtraTrees", "LightGBM", "XGBoost"}:
        param = "n_estimators"
        grid = np.array([50, 100, 200, 300, 400])
        steps = getattr(model, "named_steps", None)
        if steps and "clf" in steps:
            param = "clf__n_estimators"
    elif name == "DecisionTree":
        param = "max_depth"
        grid = np.array([3, 6, 10, 16, 24])
        steps = getattr(model, "named_steps", None)
        if steps and "clf" in steps:
            param = "clf__max_depth"
    else:
        param = "C"
        grid = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
        steps = getattr(model, "named_steps", None)
        if steps and "clf" in steps:
            param = "clf__C"
    estimator = _limit_jobs(model)
    print(f"[ValCurve] {name} vs {param}")
    train, val = validation_curve(
        estimator,
        x_s,
        y_s,
        param_name=param,
        param_range=grid,
        cv=kf,
        scoring="average_precision",
        n_jobs=1,
    )
    return grid, train, val, param


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    evaluator = ModelEvaluator()
    bench = ClassifierBench()
    viz = DataVisualizer(OUT)

    section("1. Датасет Credit Card Fraud Detection")
    dataset = FraudDataset(DATA)
    frame = dataset.load()
    print(frame[["Time", "Amount", "Class"]].describe().to_string())
    split = dataset.prepare(frame)

    section("2. Баланс классов — проблема 0.17% fraud")
    print(frame["Class"].value_counts().rename({0: "legit", 1: "fraud"}))
    print("Accuracy тут бесполезная: Dummy даёт ~0.998 и не ловит фрод.")
    viz.plot_class_balance(frame["Class"])

    section("3. Модели")
    bench.build(split.y_train)

    section("4. Сравнение через StratifiedKFold(5)")
    print("Test пока не трогаю. Выбираю по PR-AUC.")
    fold_pr, fold_roc = bench.cross_validate(split.x_cv, split.y_cv)
    cv_table = evaluator.cv_table(fold_pr, fold_roc)
    viz.plot_cv_pr_auc(cv_table)

    section("5. Paired t-test и выбор модели")
    best_name = evaluator.pick_best(fold_pr)

    section("6. Learning curves (переобучение)")
    curves = collect_learning_curves(bench, split.x_cv, split.y_cv)
    viz.plot_learning_curves(curves)

    section("7. Дисбаланс: class_weight vs SMOTE vs undersample")
    print("SMOTE/undersample только на train внутри Pipeline.")
    print("Сравниваю на выбранной модели, test не смотрю.")
    probe = best_name if best_name != "Dummy" else "ExtraTrees"
    imb_table = bench.compare_imbalance(
        split.x_train,
        split.y_train,
        probe=probe,
        wrap=probe,
    )
    viz.plot_imbalance_comparison(imb_table)

    section("8. Optuna и Hyperopt на train (без test)")
    print("GridSearch не использую — кручу нормальные диапазоны, не 2-3 точки.")
    bench.tune(
        best_name,
        split.x_train,
        split.y_train,
        split.x_val,
        split.y_val,
    )
    if bench.optuna_result and bench.hyperopt_result:
        viz.plot_tuner_history(
            bench.optuna_result.history,
            bench.hyperopt_result.history,
        )
    bench.fit_one(
        best_name,
        split.x_train,
        split.y_train,
        split.x_val,
        split.y_val,
    )

    section("9. Порог на validation")
    val_proba = bench.predict_proba(best_name, split.x_val)
    threshold, _ = evaluator.best_threshold(
        split.y_val,
        val_proba,
        beta=1.0,
    )

    section("10. Переобучение: train vs val")
    train_proba = bench.predict_proba(best_name, split.x_train)
    overfit_val = evaluator.overfit_table(
        y_train=split.y_train,
        p_train=train_proba,
        y_val=split.y_val,
        p_val=val_proba,
        threshold=threshold,
    )
    viz.plot_overfit_gap(overfit_val, filename="overfit_gap_val.png")

    section("11. Validation curve и история бустинга (early stopping)")
    if best_name != "Dummy":
        grid, tr_sc, va_sc, param = collect_validation_curve(
            bench.models[best_name],
            split.x_cv,
            split.y_cv,
            name=best_name,
        )
        viz.plot_validation_curve(
            grid,
            tr_sc,
            va_sc,
            param_name=param,
            title=f"Validation curve: {best_name} / {param}",
        )
    if bench.evals_result:
        viz.plot_boosting_history(bench.evals_result)
    elif "LightGBM" in bench.models:
        print("[Boosting] ExtraTrees выиграла, график итераций рисую на LightGBM")
        bench.fit_one(
            "LightGBM",
            split.x_train,
            split.y_train,
            split.x_val,
            split.y_val,
        )
        if bench.evals_result:
            viz.plot_boosting_history(bench.evals_result)
        bench.fit_one(
            best_name,
            split.x_train,
            split.y_train,
            split.x_val,
            split.y_val,
        )

    section("12. Тест — один раз")
    rows: list[pd.DataFrame] = []
    proba_by_model: dict[str, Any] = {}
    for name in bench.models:
        if name != best_name:
            bench.fit_one(
                name,
                split.x_train,
                split.y_train,
                split.x_val,
                split.y_val,
            )
        y_proba = bench.predict_proba(name, split.x_test)
        proba_by_model[name] = y_proba
        if name == best_name:
            y_pred = bench.predict_at(y_proba, threshold)
            scored = evaluator.print_report(
                split.y_test,
                y_pred,
                title=f"{name} (test, thr={threshold:.3f})",
                y_proba=y_proba,
                threshold=threshold,
            )
        else:
            y_pred = (y_proba >= 0.5).astype(int)
            scored = evaluator.print_report(
                split.y_test,
                y_pred,
                title=f"{name} (test, thr=0.5)",
                y_proba=y_proba,
            )
        pr_cv = (
            f"{fold_pr[name].mean():.4f} ± {fold_pr[name].std():.4f}"
        )
        rows.append(
            evaluator.to_row(name, scored, pr_auc_cv=pr_cv)
        )

    summary = pd.concat(rows, ignore_index=True)
    print("\nИтоговая таблица на тесте:")
    print(summary.to_string(index=False))

    section("13. Переобучение на тесте (один раз, после выбора)")
    overfit_full = evaluator.overfit_table(
        y_train=split.y_train,
        p_train=bench.predict_proba(best_name, split.x_train),
        y_val=split.y_val,
        p_val=bench.predict_proba(best_name, split.x_val),
        y_test=split.y_test,
        p_test=proba_by_model[best_name],
        threshold=threshold,
    )
    viz.plot_overfit_gap(overfit_full)

    section("14. Визуализация")
    best_row = summary[summary["model"] == best_name].iloc[0]
    y_pred_best = bench.predict_at(
        proba_by_model[best_name],
        threshold,
    )
    best_metrics = evaluator.metrics(
        split.y_test,
        y_pred_best,
        proba_by_model[best_name],
    )
    paths = [
        viz.plot_metrics_comparison(summary),
        viz.plot_confusion_matrix(
            best_metrics["confusion_matrix"],
            title=f"Матрица ошибок: {best_name}, thr={threshold:.3f}",
            filename="confusion_matrix_best.png",
        ),
        viz.plot_roc_curves(split.y_test, proba_by_model),
        viz.plot_pr_curves(split.y_test, proba_by_model),
    ]
    scores = feature_scores(bench.fitted[best_name])
    if scores is not None:
        paths.append(
            viz.plot_feature_importance(
                scores,
                split.feature_names,
                title=f"Важность признаков: {best_name}",
            )
        )

    section("Итог")
    print("Тема 6: Credit Card Fraud Detection")
    print(f"Лучшая модель: {best_name}")
    print(f"Дисбаланс: {bench.imbalance_strategy}")
    print("Выбирал по PR-AUC (5 фолдов). Если t-test незначим — брал проще.")
    print(f"Параметры крутил через Optuna и Hyperopt, взял {bench.tune_source}.")
    print(f"Параметры: {bench.best_params}")
    print(f"Порог: {threshold:.3f} (не 0.5, подобрал по F1 на val)")
    print(
        f"PR-AUC(test)={best_row['pr_auc_test']:.4f}, "
        f"F1={best_row['f1']:.4f}, F2={best_row['f2']:.4f}, "
        f"recall={best_row['recall']:.4f}"
    )
    print("Переобучение смотрел по learning curves и gap train/val/test.")
    print("Графики:")
    for path in sorted(OUT.glob("*.png")):
        print(f"  • {path.name}")


if __name__ == "__main__":
    main()
