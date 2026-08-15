"""Загрузка датасета, split train/val/test."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CREDITCARD_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/creditcard.csv"
)


class SplitResult(NamedTuple):
    """60% train, 20% val, 20% test. x_cv = train+val для CV."""

    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    x_cv: pd.DataFrame
    y_cv: pd.Series
    feature_names: tuple[str, ...]


class FraudDataset:
    """Качаю csv если надо, Time и Amount скейлю."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "creditcard.csv"

    def load(self) -> pd.DataFrame:
        """Читаю csv. Нет файла — качаю."""
        if self._needs_download():
            self._download()
        frame = pd.read_csv(self.path)
        n_fraud = int(frame["Class"].sum())
        n_ok = int((frame["Class"] == 0).sum())
        share = 100.0 * n_fraud / len(frame)
        print(
            f"[FraudDataset] rows={len(frame)}, "
            f"fraud={n_fraud}, legit={n_ok}, "
            f"fraud_share={share:.3f}%"
        )
        return frame

    def prepare(
        self,
        frame: pd.DataFrame,
        *,
        test_size: float = 0.2,
        val_size: float = 0.2,
        random_state: int = 42,
    ) -> SplitResult:
        """Сначала откладываю test, потом val. Scaler только с train."""
        features = frame.drop(columns=["Class"])
        target = frame["Class"].astype(int)
        names = tuple(str(col) for col in features.columns)

        x_cv, x_test, y_cv, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
            stratify=target,
        )
        relative_val = val_size / (1.0 - test_size)
        x_train, x_val, y_train, y_val = train_test_split(
            x_cv,
            y_cv,
            test_size=relative_val,
            random_state=random_state,
            stratify=y_cv,
        )

        x_train = x_train.copy()
        x_val = x_val.copy()
        x_test = x_test.copy()

        scaler = StandardScaler()
        scale_cols = ["Time", "Amount"]
        scaler.fit(x_train[scale_cols])
        for part in (x_train, x_val, x_test):
            part[scale_cols] = scaler.transform(part[scale_cols])
        x_cv = pd.concat([x_train, x_val]).sort_index()
        y_cv = pd.concat([y_train, y_val]).sort_index()

        print(
            f"[FraudDataset] split 60/20/20: "
            f"train={len(y_train)}, val={len(y_val)}, "
            f"test={len(y_test)}"
        )
        print(
            f"[FraudDataset] fraud: train={int(y_train.sum())}, "
            f"val={int(y_val.sum())}, test={int(y_test.sum())}"
        )
        print("[FraudDataset] test не участвует в CV и подборе параметров")
        return SplitResult(
            x_train=x_train,
            x_val=x_val,
            x_test=x_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            x_cv=x_cv,
            y_cv=y_cv,
            feature_names=names,
        )

    def _needs_download(self) -> bool:
        """Нет csv или вместо него pointer от git-lfs."""
        if not self.path.exists():
            return True
        with self.path.open("r", encoding="utf-8", errors="ignore") as handle:
            first = handle.readline()
        return first.startswith("version https://git-lfs")

    def _download(self) -> None:
        """Качаю датасет, если его нет локально."""
        print(f"[FraudDataset] Скачиваю {CREDITCARD_URL}")
        try:
            urllib.request.urlretrieve(CREDITCARD_URL, self.path)
        except OSError as exc:
            if self.path.exists():
                self.path.unlink()
            raise RuntimeError(
                "Не удалось скачать датасет. Положите creditcard.csv "
                f"в {self.data_dir} вручную (Kaggle: mlg-ulb/"
                "creditcardfraud)."
            ) from exc
        print(f"[FraudDataset] Сохранено: {self.path}")
