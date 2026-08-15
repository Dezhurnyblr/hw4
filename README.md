# Домашняя работа 4

Тема 6: Credit Card Fraud Detection. Нужно научить модель ловить мошеннические транзакции.

Датасет лежит в `data/creditcard.csv`. Если файла нет — `main.py` сам скачает.

## Как запускать

Python 3.10+.

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Windows (cmd): `.\.venv\Scripts\activate.bat`

Linux/mac: `source .venv/bin/activate`

Графики падают в `output/`. Можно так же пройтись по ноутбуку `hw4.ipynb`.

Крутится несколько минут: кросс-валидация, подбор гиперпараметров, графики.

## Что за данные

Транзакций около 285 тысяч, из них фрод только 492 штуки (~0.17%).  
Accuracy тут бесполезная метрика. Dummy, который всегда говорит «не фрод», даёт accuracy 0.998 и при этом **ни одного** мошенника не находит. Смотрел в первую очередь на **PR-AUC**, ещё ROC-AUC, precision, recall, F1, F2.

Разбил 60/20/20 (train / val / test). Тест до самого конца не трогал — ни сравнение моделей, ни подбор параметров, ни порог.

## Что делал

Сравнивал модели через StratifiedKFold(5), чтобы в каждом фолде оставалась та же доля фрода. Потом paired t-test по фолдам. ExtraTrees и LightGBM были близко (p=0.14), разница незначимая, поэтому взял ExtraTrees — он проще.

GridSearch не использовал. Там обычно 2–3 значения на параметр, у ExtraTrees вообще 4 комбинации — это края сетки, а что внутри непонятно. Крутил **Optuna** и **Hyperopt** по нормальным диапазонам, не по трём точкам. У бустингов ещё subsample, colsample_bytree, reg_alpha, reg_lambda, min_child_samples — без них подбор бессмысленный.

Дисбаланс не забил. Сравнил class_weight, undersample, SMOTE и связку SMOTE+undersample. Ресэмплинг только на train внутри Pipeline, чтобы не было утечки. Лучше сработал SMOTE. Порог не оставлял 0.5 — на валидации подобрал 0.61 по F1.

Переобучение смотрел нормально, не только train/test: learning curves, validation curve, таблица train/val/test. У бустингов early stopping на validation.

### Какие модели брал

- Dummy — чтобы было с чем сравнивать
- LogisticRegression — линейная
- DecisionTree — простое дерево
- ExtraTrees — бэггинг
- LightGBM и XGBoost — два бустинга, больше не надо

SVM и KNN не брал: линейное уже закрывает логрег, на 285k они ещё и долго учатся. Третий бустинг тоже лишний. QDA не вижу смысла — признаки V1–V28 уже из PCA.

## Что получилось

Запускал `python main.py`.

**CV (StratifiedKFold 5), выбирал по PR-AUC:**

| model | PR-AUC mean | PR-AUC std |
|---|---|---|
| ExtraTrees | 0.8509 | 0.0395 |
| LightGBM | 0.8073 | 0.0616 |
| XGBoost | 0.7926 | 0.0699 |
| LogisticRegression | 0.7467 | 0.0358 |
| DecisionTree | 0.5585 | 0.0359 |
| Dummy | 0.0017 | 0.0000 |

t-test ExtraTrees vs LightGBM: p=0.125. Разница незначимая, взял ExtraTrees.

По дисбалансу лучше всех SMOTE (PR-AUC 0.834), обычные веса классов 0.816.

Параметры крутил Optuna и Hyperopt. На валидации чуть лучше Hyperopt (0.822 против 0.820). Взял его:

- n_estimators=100
- max_depth=26
- min_samples_leaf=3
- min_samples_split=10
- max_features ≈ 0.92

Порог по F1 на val: **0.61** (не 0.5).

**Тест (смотрел один раз):**

| model | PR-AUC test | ROC-AUC | precision | recall | F1 | F2 |
|---|---|---|---|---|---|---|
| Dummy | 0.0017 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| LogisticRegression | 0.7209 | 0.9726 | 0.0613 | 0.9184 | 0.1149 | 0.2419 |
| DecisionTree | 0.6013 | 0.8774 | 0.7957 | 0.7551 | 0.7749 | 0.7629 |
| **ExtraTrees** | **0.8767** | **0.9739** | **0.9310** | **0.8265** | **0.8757** | **0.8455** |
| LightGBM | 0.7465 | 0.9680 | 0.4550 | 0.8776 | 0.5993 | 0.7401 |
| XGBoost | 0.7130 | 0.9742 | 0.1696 | 0.8980 | 0.2853 | 0.4830 |

Итого ExtraTrees: PR-AUC **0.877**, F1 **0.876**, recall **0.827**. Dummy accuracy 0.998, но recall 0 — поэтому accuracy не смотрел.

Переобучение: на train PR-AUC 1.0, на val 0.82, на test 0.88. Gap train–val есть (у деревьев так бывает). Val и test близкие, на тесте не подгонялся. У DecisionTree на learning curve gap 0.65 — оно сильно переобучается.

## Файлы

```
main.py
hw4.ipynb
requirements.txt
data/creditcard.csv
modules/     — датасет, модели, тюнинг, графики
output/      — картинки
```
