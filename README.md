# Kaggle S6E5 — F1 PitNextLap EDA

Exploratory data analysis and a reusable preprocessing pipeline for the
**Kaggle Playground Series S6E5** dataset, where the task is to predict
`PitNextLap` — whether a Formula 1 car will pit on the next lap.

> 本專案針對 Kaggle Playground Series S6E5 資料集做探索性資料分析（EDA），
> 並提供一個可重複使用的資料前處理 pipeline。預測目標 `PitNextLap` 代表
> 一輛 F1 賽車是否會在下一圈進維修站。

---

## Contents / 檔案結構

| File | Description |
|------|-------------|
| `EDA_Report.html` | Bilingual (English / 繁體中文) interactive EDA report. Open in any browser; charts work offline. 雙語互動式 EDA 報表，可離線開啟。 |
| `build_report.py` | Script that generates `EDA_Report.html` from `train.csv` using pandas + plotly. 產生報表的程式。 |
| `f1_preprocessor.py` | `F1Preprocessor` class — full preprocessing pipeline (comments in Traditional Chinese). 資料前處理類別（中文註解）。 |
| `f1_preprocessor_en.py` | Same `F1Preprocessor` class with English comments. 同一個類別的英文註解版。 |
| `README.md` | This file. |

The raw dataset (`train.csv`, ~53 MB) is **not** included — see below.

---

## Dataset / 資料集

`train.csv` is not committed to keep the repository small and to respect
Kaggle's competition data terms. Download it from the competition page and
place it in the project root:

```
Kaggle_S6E5_EDA/
├── train.csv        <-- download from Kaggle, place here
├── build_report.py
├── f1_preprocessor.py
└── ...
```

The dataset has **439,140 rows × 16 columns** with no missing values. Key
columns include `Driver`, `Compound`, `Race`, `TyreLife`, `LapTime (s)`,
`RaceProgress`, and the binary target `PitNextLap`.

---

## Viewing the report / 檢視報表

Open `EDA_Report.html` in any modern browser. Plotly.js is embedded inline,
so all 14 interactive charts render even without an internet connection.
Use the **EN / 繁體中文** toggle in the top-right corner to switch language.

報表分為 10 個章節：資料概況、目標分布、數值與類別特徵分布、特徵與目標的關係、
相關性分析、異常值、重點摘要，以及 12 條附理由的資料前處理建議。

---

## Regenerating the report / 重新產生報表

```bash
pip install pandas numpy plotly
python build_report.py
```

---

## Using the preprocessing pipeline / 使用前處理 pipeline

`F1Preprocessor` is an sklearn-style transformer. Every statistic (median
lap time, target encoding, frequency tables) is computed during `fit()` and
only looked up during `transform()`, which prevents train/test data leakage.

```python
from f1_preprocessor import F1Preprocessor
import pandas as pd
import lightgbm as lgb

df = pd.read_csv('train.csv')

pre = F1Preprocessor(target='PitNextLap', drop_pre_season=True)
X, y = pre.fit_transform(df, return_y=True)

model = lgb.LGBMClassifier(scale_pos_weight=pre.scale_pos_weight_)
model.fit(X, y)
```

For cross-validation, split by race to avoid time-series leakage:

```python
from sklearn.model_selection import GroupKFold
groups = pre.make_groups(df[df['Race'] != 'Pre-Season Testing'])
gkf = GroupKFold(n_splits=5)
```

---

## Key findings / 重點觀察

- The target is imbalanced (~80 : 20 negative : positive).
- `Driver` is high-cardinality (887 unique values) mixing real 3-letter
  abbreviations with anonymized `D000`-style codes.
- `LapTime` has extreme outliers (max 2507 s) from safety-car / red-flag laps.
- `TyreLife`, `LapNumber`, `Stint`, `RaceProgress` correlate positively with
  the target (r ≈ 0.19–0.27); `Cumulative_Degradation` correlates negatively.
- Pit rate varies sharply by compound (HARD 32.8%, MEDIUM 10.1%, WET 2.5%)
  and peaks mid-race (`RaceProgress` 0.4–0.6).

The report's section 9 turns these observations into 12 concrete
preprocessing recommendations, each with rationale and Python examples.

---

## Requirements / 環境需求

- Python 3.9+
- `pandas`, `numpy`, `plotly` — required to regenerate the report
- `scikit-learn` — required by `F1Preprocessor`
- `lightgbm`, `category_encoders` — optional, used in the usage examples
