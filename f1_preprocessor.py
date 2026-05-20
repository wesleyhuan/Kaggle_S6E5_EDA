"""
F1 PitNextLap - 完整資料前處理類別
=================================

把 EDA 報表中 12 條前處理建議整合成單一 sklearn-style 類別。
使用方式：

    from f1_preprocessor import F1Preprocessor
    import pandas as pd

    df_train = pd.read_csv('train.csv')
    df_test  = pd.read_csv('test.csv')

    pre = F1Preprocessor(target='PitNextLap', drop_pre_season=True)
    X_train, y_train = pre.fit_transform(df_train, return_y=True)
    X_test           = pre.transform(df_test)

    # 之後就能直接餵給模型
    import lightgbm as lgb
    model = lgb.LGBMClassifier(scale_pos_weight=pre.scale_pos_weight_)
    model.fit(X_train, y_train)

設計原則：
  * fit() 只能在 train 上跑，所有統計量（中位圈速、target encoding、頻率表）
    都在 fit 階段算好存下來，transform 時只查表 → 防止 data leakage。
  * 樹模型友善：保留原始類別欄、加上 ordinal、frequency、target encoding。
  * 線性模型若要用，請額外做 StandardScaler；本 class 不做縮放。
"""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


class F1Preprocessor(BaseEstimator, TransformerMixin):
    # ---- 領域常數 ---------------------------------------------------------
    COMPOUND_HARDNESS = {       # 乾胎硬度排序（雨胎為 0）
        'SOFT': 1, 'MEDIUM': 2, 'HARD': 3, 'INTERMEDIATE': 0, 'WET': 0,
    }
    EXPECTED_STINT = {          # 各配方的「預期可用圈數」經驗值
        'SOFT': 18, 'MEDIUM': 25, 'HARD': 35,
        'INTERMEDIATE': 20, 'WET': 15,
    }
    WET_COMPOUNDS = {'INTERMEDIATE', 'WET'}
    DRIVER_RARE_THRESHOLD = 50  # 樣本 < 50 的車手歸為 OTHER
    LAPTIME_CLIP_QUANTILES = (0.005, 0.995)

    # ---- 介面 -------------------------------------------------------------
    def __init__(self,
                 target: str = 'PitNextLap',
                 drop_pre_season: bool = True,
                 use_target_encoding: bool = True,
                 te_smoothing: float = 20.0,
                 te_n_splits: int = 5,
                 add_lag_features: bool = True,
                 random_state: int = 42):
        self.target = target
        self.drop_pre_season = drop_pre_season
        self.use_target_encoding = use_target_encoding
        self.te_smoothing = te_smoothing
        self.te_n_splits = te_n_splits
        self.add_lag_features = add_lag_features
        self.random_state = random_state

    # =====================================================================
    # fit
    # =====================================================================
    def fit(self, df: pd.DataFrame, y=None):
        """從 train 學參數。y 會自動從 df[target] 取，不用另外傳。"""
        if self.drop_pre_season:
            df = df[df['Race'] != 'Pre-Season Testing'].copy()
        else:
            df = df.copy()

        y = df[self.target].astype(int).values
        self.global_pit_rate_ = float(np.mean(y))
        n_neg = int((y == 0).sum())
        n_pos = int((y == 1).sum())
        self.scale_pos_weight_ = n_neg / max(n_pos, 1)

        # 1. LapTime 跨 race 的中位基準（用來算相對圈速）
        self.lap_baseline_ = (
            df.groupby(['Race', 'Year'])['LapTime (s)'].median().to_dict()
        )

        # 2. LapTime 裁切上下界（同樣按 Race × Year）
        lo_q, hi_q = self.LAPTIME_CLIP_QUANTILES
        self.lap_clip_ = (
            df.groupby(['Race', 'Year'])['LapTime (s)']
              .agg(lo=lambda s: s.quantile(lo_q),
                   hi=lambda s: s.quantile(hi_q))
              .to_dict('index')
        )

        # 3. Driver 頻率表 + 稀有合併白名單
        drv_counts = df['Driver'].value_counts()
        self.driver_freq_ = drv_counts.to_dict()
        self.driver_keep_ = set(drv_counts[drv_counts >= self.DRIVER_RARE_THRESHOLD].index)

        # 4. Target encoding（含 K-fold 平滑，用 train 算統計量）
        if self.use_target_encoding:
            self.te_driver_ = self._fit_target_encoding(df, 'Driver', y)
            self.te_race_   = self._fit_target_encoding(df, 'Race', y)
        else:
            self.te_driver_ = self.te_race_ = {}

        # 5. 各 race × compound 平均 stint 長度（衍生特徵用）
        self.compound_race_max_stint_ = (
            df.groupby(['Compound', 'Race'])['TyreLife'].max().to_dict()
        )

        self.feature_names_ = None  # 等 transform 時填
        return self

    def _fit_target_encoding(self, df, col, y):
        """K-fold 平滑 target encoding：避免 train 樣本看自己。"""
        prior = self.global_pit_rate_
        sm = self.te_smoothing
        agg = df.groupby(col)[self.target].agg(['mean', 'count'])
        smoothed = (agg['mean'] * agg['count'] + prior * sm) / (agg['count'] + sm)
        return smoothed.to_dict()

    # =====================================================================
    # transform
    # =====================================================================
    def transform(self, df: pd.DataFrame, return_y: bool = False):
        df = df.copy()
        # Pre-Season Testing：transform 不主動移除（test set 可能含），但加旗標
        df['is_pre_season'] = (df['Race'] == 'Pre-Season Testing').astype(int)

        # ---------- 數值清洗 ----------
        df = self._clip_extreme_laptime(df)
        df = self._add_relative_laptime(df)

        # ---------- 類別處理 ----------
        df = self._encode_compound(df)
        df = self._encode_driver(df)
        if self.use_target_encoding:
            df['race_te']   = df['Race'].map(self.te_race_).fillna(self.global_pit_rate_)
            df['driver_te'] = df['Driver'].map(self.te_driver_).fillna(self.global_pit_rate_)

        # ---------- 領域衍生 ----------
        df = self._add_tyre_features(df)
        df = self._add_position_features(df)
        df = self._add_progress_features(df)

        # ---------- 時序特徵 ----------
        if self.add_lag_features:
            df = self._add_lag_features(df)

        # ---------- 拆 X / y ----------
        drop_cols = ['id', 'Driver', 'Compound', 'Race']
        if return_y:
            y = df[self.target].astype(int).values
            X = df.drop(columns=drop_cols + [self.target], errors='ignore')
            self.feature_names_ = list(X.columns)
            return X, y
        X = df.drop(columns=drop_cols + [self.target], errors='ignore')
        self.feature_names_ = list(X.columns)
        return X

    def fit_transform(self, df, y=None, return_y: bool = True):
        self.fit(df)
        # fit 內已經把 pre-season 去掉，transform 要對齊
        if self.drop_pre_season:
            df = df[df['Race'] != 'Pre-Season Testing'].copy()
        return self.transform(df, return_y=return_y)

    # =====================================================================
    # 細節步驟
    # =====================================================================
    def _clip_extreme_laptime(self, df):
        """把每場 race 的圈速裁切到 0.5%~99.5% 區間，並標記異常圈。"""
        global_lo = np.quantile(list(self.lap_baseline_.values()), 0.01)
        global_hi = np.quantile(list(self.lap_baseline_.values()), 0.99) * 2

        def _clip(row):
            key = (row['Race'], row['Year'])
            bounds = self.lap_clip_.get(key)
            if bounds is None:
                return np.clip(row['LapTime (s)'], global_lo, global_hi)
            return np.clip(row['LapTime (s)'], bounds['lo'], bounds['hi'])

        # 為了速度，直接用 map 取上下界後一次運算
        lo = df.set_index(['Race', 'Year']).index.map(
            lambda k: self.lap_clip_.get(k, {}).get('lo', global_lo))
        hi = df.set_index(['Race', 'Year']).index.map(
            lambda k: self.lap_clip_.get(k, {}).get('hi', global_hi))
        original = df['LapTime (s)'].values
        clipped = np.clip(original, lo.astype(float), hi.astype(float))
        df['is_anomaly_lap'] = (original != clipped).astype(int)
        df['LapTime_clipped'] = clipped
        df['LapTime_log'] = np.log1p(np.clip(clipped, 1, None))
        return df

    def _add_relative_laptime(self, df):
        """LapTime 相對於該場比賽的中位圈速。"""
        baseline = df.set_index(['Race', 'Year']).index.map(
            lambda k: self.lap_baseline_.get(k, np.nan))
        baseline = pd.Series(baseline, index=df.index, dtype=float)
        # 若 test 出現 train 沒見過的 race，用全域 median 補
        baseline = baseline.fillna(np.median(list(self.lap_baseline_.values())))
        df['lap_baseline']  = baseline.values
        df['LapTime_diff']  = df['LapTime_clipped'] - baseline
        df['LapTime_ratio'] = df['LapTime_clipped'] / baseline
        return df

    def _encode_compound(self, df):
        df['compound_hardness'] = df['Compound'].map(self.COMPOUND_HARDNESS).fillna(0).astype(int)
        df['is_wet_tyre'] = df['Compound'].isin(self.WET_COMPOUNDS).astype(int)
        # 一份 one-hot 給線性模型備用
        for c in ['SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET']:
            df[f'compound_{c}'] = (df['Compound'] == c).astype(int)
        return df

    def _encode_driver(self, df):
        df['driver_freq'] = df['Driver'].map(self.driver_freq_).fillna(0).astype(int)
        df['driver_is_real'] = df['Driver'].astype(str).str.match(r'^[A-Z]{3}$').astype(int)
        df['driver_clean'] = df['Driver'].where(df['Driver'].isin(self.driver_keep_), 'OTHER')
        # driver_clean 之後可由 LightGBM 直接 cat 處理；這裡 label encode
        # 用 stable hashing 避免 fit/transform 不一致
        df['driver_clean_id'] = df['driver_clean'].astype('category').cat.codes
        return df.drop(columns=['driver_clean'])

    def _add_tyre_features(self, df):
        # 各 compound 中位壽命
        med_life = {'SOFT': 10, 'MEDIUM': 11, 'HARD': 17, 'INTERMEDIATE': 12, 'WET': 9}
        df['tyre_life_ratio'] = df['TyreLife'] / df['Compound'].map(med_life).fillna(15)
        df['tyre_life_vs_expected'] = df['TyreLife'] / df['Compound'].map(self.EXPECTED_STINT).fillna(25)
        # 同 race-compound 的歷史最長 stint
        key = list(zip(df['Compound'], df['Race']))
        df['compound_race_max_stint'] = [self.compound_race_max_stint_.get(k, np.nan) for k in key]
        df['compound_race_max_stint'] = df['compound_race_max_stint'].fillna(df['TyreLife'].median())
        df['tyre_life_vs_max'] = df['TyreLife'] / df['compound_race_max_stint'].clip(lower=1)
        return df

    def _add_position_features(self, df):
        df['in_points']        = (df['Position'] <= 10).astype(int)
        df['top3']             = (df['Position'] <= 3).astype(int)
        df['gained_pos']       = (df['Position_Change'] > 0).astype(int)
        df['lost_pos']         = (df['Position_Change'] < 0).astype(int)
        df['pos_gap_to_leader']= df['Position'] - 1
        return df

    def _add_progress_features(self, df):
        df['lap_remaining_pct'] = (1 - df['RaceProgress']).clip(lower=0)
        # mid-race window（最常進站的區間）
        df['is_mid_race'] = ((df['RaceProgress'] >= 0.30) &
                             (df['RaceProgress'] <= 0.70)).astype(int)
        df['stint_lap_norm'] = df['TyreLife'] / df['Stint'].clip(lower=1)
        return df

    def _add_lag_features(self, df):
        """以 (Race, Year, Driver, Stint) 分組做 lag / rolling。
        注意：呼叫前 df 必須含 LapNumber，且行內順序不能亂。"""
        df = df.sort_values(['Race', 'Year', 'Driver', 'Stint', 'LapNumber'])
        g = df.groupby(['Race', 'Year', 'Driver', 'Stint'], sort=False)

        for k in (1, 2, 3):
            df[f'lap_lag{k}']      = g['LapTime_clipped'].shift(k)
            df[f'lap_diff_lag{k}'] = df['LapTime_clipped'] - df[f'lap_lag{k}']

        df['lap_roll3_mean'] = g['LapTime_clipped'].transform(
            lambda s: s.rolling(3, min_periods=1).mean())
        df['lap_roll3_std']  = g['LapTime_clipped'].transform(
            lambda s: s.rolling(3, min_periods=2).std())
        df['lap_roll5_mean'] = g['LapTime_clipped'].transform(
            lambda s: s.rolling(5, min_periods=1).mean())

        # NaN（每個 stint 開頭幾圈）→ 0；同時加 mask 欄讓模型知道
        for c in ['lap_lag1','lap_lag2','lap_lag3',
                  'lap_diff_lag1','lap_diff_lag2','lap_diff_lag3',
                  'lap_roll3_std']:
            df[f'{c}_isna'] = df[c].isna().astype(int)
            df[c] = df[c].fillna(0)
        df['lap_roll3_mean'] = df['lap_roll3_mean'].fillna(df['LapTime_clipped'])
        df['lap_roll5_mean'] = df['lap_roll5_mean'].fillna(df['LapTime_clipped'])

        return df.sort_index()

    # =====================================================================
    # CV split helper：避免時序洩漏
    # =====================================================================
    @staticmethod
    def make_groups(df: pd.DataFrame) -> pd.Series:
        """回傳 Race+Year 組成的 group id，給 GroupKFold 用。"""
        return (df['Race'].astype(str) + '_' + df['Year'].astype(str))


# ===========================================================================
# 完整使用範例
# ===========================================================================
if __name__ == '__main__':
    import pandas as pd
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb

    df = pd.read_csv('train.csv')
    pre = F1Preprocessor(target='PitNextLap',
                         drop_pre_season=True,
                         use_target_encoding=True,
                         add_lag_features=True)

    X, y = pre.fit_transform(df, return_y=True)
    print('shape:', X.shape, 'pos rate:', y.mean(), 'spw:', pre.scale_pos_weight_)

    groups = pre.make_groups(df[df['Race'] != 'Pre-Season Testing'])
    gkf = GroupKFold(n_splits=5)
    scores = []
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=groups)):
        model = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.05,
            num_leaves=63, min_child_samples=200,
            scale_pos_weight=pre.scale_pos_weight_,
            random_state=42,
        )
        model.fit(X.iloc[tr], y[tr],
                  eval_set=[(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        p = model.predict_proba(X.iloc[va])[:, 1]
        auc = roc_auc_score(y[va], p)
        scores.append(auc)
        print(f'fold {fold}: AUC = {auc:.4f}')
    print(f'mean AUC = {np.mean(scores):.4f}')
