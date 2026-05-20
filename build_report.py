"""
F1 PitNextLap EDA - Bilingual HTML Interactive Report Builder
English default + Traditional-Chinese toggle.
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.io import to_html
import html as htmllib
import os, json, datetime

CSV = '/sessions/magical-vigilant-darwin/mnt/S6E5/train.csv'
OUT = '/sessions/magical-vigilant-darwin/mnt/S6E5/EDA_Report.html'
PREPROC_ZH_PY = '/sessions/magical-vigilant-darwin/mnt/S6E5/f1_preprocessor.py'
PREPROC_EN_PY = '/sessions/magical-vigilant-darwin/mnt/outputs/f1_preprocessor_en.py'
TARGET = 'PitNextLap'

print("Loading data...")
df = pd.read_csv(CSV)
print("Shape:", df.shape)

# ===================== i18n helpers =====================
def ea(s):
    """escape a string for use inside an HTML double-quoted attribute"""
    return str(s).replace('&', '&amp;').replace('"', '&quot;')

def T(en, zh):
    """bilingual prose / HTML span; English shown by default"""
    return f'<span class="i18n" data-en="{ea(en)}" data-zh="{ea(zh)}">{en}</span>'

CHART_I18N = {}  # div_id -> {'en':{...}, 'zh':{...}, 'trace_names':{...}, 'x':{...}}

# ===================== chart helper =====================
_FIRST_FIG = [True]
def fig_to_div(fig, div_id, height=420):
    fig.update_layout(
        height=height,
        margin=dict(l=40, r=20, t=50, b=40),
        paper_bgcolor='white',
        plot_bgcolor='#fafafa',
        font=dict(family='-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif', size=12),
        legend=dict(bgcolor='rgba(255,255,255,0.7)'),
    )
    incl = 'inline' if _FIRST_FIG[0] else False
    _FIRST_FIG[0] = False
    return to_html(fig, include_plotlyjs=incl, full_html=False, div_id=div_id,
                   config={'displaylogo': False, 'responsive': True})

PALETTE = {
    'primary': '#0d6efd', 'pos': '#e63946', 'neg': '#1d3557',
    'HARD': '#2b2d42', 'MEDIUM': '#f4a261', 'SOFT': '#e63946',
    'INTERMEDIATE': '#2a9d8f', 'WET': '#264653',
}

# ===================== 1. Overview =====================
n_rows, n_cols = df.shape
mem_mb = df.memory_usage(deep=True).sum() / 1024**2
dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
n_missing_cols = int((df.isna().sum() > 0).sum())

dtypes_table = pd.DataFrame({
    'c0': df.columns,
    'c1': df.dtypes.astype(str).values,
    'c2': df.notna().sum().values,
    'c3': df.isna().sum().values,
    'c4': (df.isna().mean() * 100).round(2).astype(str) + '%',
    'c5': [df[c].nunique() for c in df.columns],
    'c6': [str(df[c].dropna().iloc[0]) if df[c].notna().any() else '' for c in df.columns],
})
dtypes_table.columns = [
    T('Column', '欄位'), T('Type', '型別'), T('Non-null', '非空值'),
    T('Missing', '缺失值'), T('Missing %', '缺失率'),
    T('Unique', '唯一值'), T('Example', '範例值'),
]
dtypes_html = dtypes_table.to_html(index=False, escape=False, classes='data-table', border=0)

# ===================== 2. Target =====================
tgt_counts = df[TARGET].value_counts().sort_index()
tgt_pct = df[TARGET].value_counts(normalize=True).sort_index() * 100
fig_target = go.Figure(go.Bar(
    x=['No pit (0)', 'Pit next lap (1)'],
    y=tgt_counts.values,
    text=[f'{int(v):,}<br>({p:.1f}%)' for v, p in zip(tgt_counts.values, tgt_pct.values)],
    textposition='auto',
    marker_color=[PALETTE['neg'], PALETTE['pos']],
))
fig_target.update_layout(title='Target PitNextLap distribution (class imbalance ~80/20)',
                         yaxis_title='Sample count')
div_target = fig_to_div(fig_target, 'c_target', 360)
CHART_I18N['c_target'] = {
    'en': {'title.text': 'Target PitNextLap distribution (class imbalance ~80/20)',
           'yaxis.title.text': 'Sample count'},
    'zh': {'title.text': '目標欄位 PitNextLap 分布（類別不平衡 ~80/20）',
           'yaxis.title.text': '樣本數'},
    'x': {'en': ['No pit (0)', 'Pit next lap (1)'],
          'zh': ['沒進維修站 (0)', '下一圈進站 (1)']},
}

# ===================== 3. Numeric distributions =====================
num_cols = ['LapNumber', 'Stint', 'TyreLife', 'Position', 'LapTime (s)',
            'LapTime_Delta', 'Cumulative_Degradation', 'RaceProgress',
            'Position_Change', 'Year']
fig_num = make_subplots(rows=4, cols=3, subplot_titles=num_cols + ['', ''],
                        vertical_spacing=0.10, horizontal_spacing=0.07)
for i, col in enumerate(num_cols):
    r, c = i // 3 + 1, i % 3 + 1
    series = df[col]
    if col in ['LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation']:
        lo, hi = series.quantile([0.005, 0.995])
        series = series.clip(lo, hi)
    counts, edges = np.histogram(series.dropna(), bins=40)
    centers = (edges[:-1] + edges[1:]) / 2
    fig_num.add_trace(go.Bar(x=centers, y=counts, marker_color=PALETTE['primary'],
                             showlegend=False), row=r, col=c)
fig_num.update_layout(title='Numeric feature distributions (extremes clipped to 0.5%~99.5%)',
                      bargap=0.02)
div_num = fig_to_div(fig_num, 'c_num', 900)
CHART_I18N['c_num'] = {
    'en': {'title.text': 'Numeric feature distributions (extremes clipped to 0.5%~99.5%)'},
    'zh': {'title.text': '數值特徵分布（極端值已裁切到 0.5%~99.5%）'},
}

# ===================== 4. Categorical =====================
comp_counts = df['Compound'].value_counts()
fig_comp = go.Figure(go.Bar(
    x=comp_counts.index, y=comp_counts.values,
    marker_color=[PALETTE.get(c, PALETTE['primary']) for c in comp_counts.index],
    text=[f'{v:,}' for v in comp_counts.values], textposition='outside'))
fig_comp.update_layout(title='Tyre compound distribution', yaxis_title='Sample count')
div_comp = fig_to_div(fig_comp, 'c_comp', 360)
CHART_I18N['c_comp'] = {
    'en': {'title.text': 'Tyre compound distribution', 'yaxis.title.text': 'Sample count'},
    'zh': {'title.text': '輪胎配方 Compound 分布', 'yaxis.title.text': '樣本數'},
}

race_counts = df['Race'].value_counts()
fig_race = go.Figure(go.Bar(
    x=race_counts.values, y=race_counts.index, orientation='h',
    marker_color=PALETTE['primary'],
    text=[f'{v:,}' for v in race_counts.values], textposition='outside'))
fig_race.update_layout(title='Race distribution (includes Pre-Season Testing)',
                       xaxis_title='Sample count', yaxis=dict(autorange='reversed'))
div_race = fig_to_div(fig_race, 'c_race', 600)
CHART_I18N['c_race'] = {
    'en': {'title.text': 'Race distribution (includes Pre-Season Testing)',
           'xaxis.title.text': 'Sample count'},
    'zh': {'title.text': 'Race 分布（包含 Pre-Season Testing）',
           'xaxis.title.text': '樣本數'},
}

year_counts = df['Year'].value_counts().sort_index()
fig_year = go.Figure(go.Bar(
    x=year_counts.index.astype(str), y=year_counts.values,
    marker_color=PALETTE['primary'],
    text=[f'{v:,}' for v in year_counts.values], textposition='outside'))
fig_year.update_layout(title='Year distribution', yaxis_title='Sample count')
div_year = fig_to_div(fig_year, 'c_year', 320)
CHART_I18N['c_year'] = {
    'en': {'title.text': 'Year distribution', 'yaxis.title.text': 'Sample count'},
    'zh': {'title.text': '年份分布', 'yaxis.title.text': '樣本數'},
}

# ===================== 5. Target relationships =====================
ct = df.groupby('Compound')['PitNextLap'].agg(['mean', 'count']).sort_values('mean', ascending=False)
fig_ct = go.Figure(go.Bar(
    x=ct.index, y=ct['mean'].values * 100,
    marker_color=[PALETTE.get(c, PALETTE['primary']) for c in ct.index],
    text=[f"{m*100:.1f}%<br>(n={int(n):,})" for m, n in zip(ct['mean'], ct['count'])],
    textposition='auto'))
fig_ct.update_layout(title='PitNextLap=1 rate by Compound', yaxis_title='Pit-next-lap rate (%)')
div_ct = fig_to_div(fig_ct, 'c_ct', 360)
CHART_I18N['c_ct'] = {
    'en': {'title.text': 'PitNextLap=1 rate by Compound', 'yaxis.title.text': 'Pit-next-lap rate (%)'},
    'zh': {'title.text': '各 Compound 的 PitNextLap=1 比例', 'yaxis.title.text': '下一圈進站比例 (%)'},
}

tl_bins = pd.cut(df['TyreLife'], bins=[-0.01,3,6,9,12,15,18,21,25,30,40,80])
tl_rate = df.groupby(tl_bins, observed=True)['PitNextLap'].agg(['mean','count'])
fig_tl = make_subplots(specs=[[{"secondary_y": True}]])
fig_tl.add_trace(go.Bar(x=tl_rate.index.astype(str), y=tl_rate['count'],
                        name='Sample count', marker_color='#cccccc', opacity=0.6),
                 secondary_y=False)
fig_tl.add_trace(go.Scatter(x=tl_rate.index.astype(str), y=tl_rate['mean']*100,
                            mode='lines+markers', name='Pit rate (%)',
                            line=dict(color=PALETTE['pos'], width=3), marker=dict(size=10)),
                 secondary_y=True)
fig_tl.update_layout(title='TyreLife bucket vs pit-next-lap rate (older tyres pit more)')
fig_tl.update_yaxes(title_text='Sample count', secondary_y=False)
fig_tl.update_yaxes(title_text='Pit rate (%)', secondary_y=True)
div_tl = fig_to_div(fig_tl, 'c_tl', 400)
CHART_I18N['c_tl'] = {
    'en': {'title.text': 'TyreLife bucket vs pit-next-lap rate (older tyres pit more)',
           'yaxis.title.text': 'Sample count', 'yaxis2.title.text': 'Pit rate (%)'},
    'zh': {'title.text': 'TyreLife 區間 vs 下一圈進站比例（輪胎越老越會進站）',
           'yaxis.title.text': '樣本數', 'yaxis2.title.text': 'Pit 比例 (%)'},
    'trace_names': {'en': ['Sample count', 'Pit rate (%)'], 'zh': ['樣本數', 'Pit 比例 (%)']},
}

rp_bins = pd.cut(df['RaceProgress'], bins=np.arange(0, 1.05, 0.05))
rp_rate = df.groupby(rp_bins, observed=True)['PitNextLap'].agg(['mean','count'])
fig_rp = go.Figure(go.Scatter(
    x=[float(i.mid) for i in rp_rate.index], y=rp_rate['mean']*100,
    mode='lines+markers', line=dict(color=PALETTE['pos'], width=3),
    marker=dict(size=8), fill='tozeroy', fillcolor='rgba(230,57,70,0.1)'))
fig_rp.update_layout(title='RaceProgress vs pit-next-lap rate (peaks mid-race)',
                     xaxis_title='RaceProgress', yaxis_title='Pit rate (%)')
div_rp = fig_to_div(fig_rp, 'c_rp', 400)
CHART_I18N['c_rp'] = {
    'en': {'title.text': 'RaceProgress vs pit-next-lap rate (peaks mid-race)',
           'xaxis.title.text': 'RaceProgress', 'yaxis.title.text': 'Pit rate (%)'},
    'zh': {'title.text': '比賽進度 RaceProgress vs 下一圈進站比例（中段最高）',
           'xaxis.title.text': 'RaceProgress', 'yaxis.title.text': 'Pit 比例 (%)'},
}

ln_bins = pd.cut(df['LapNumber'], bins=np.arange(0, 80, 5))
ln_rate = df.groupby(ln_bins, observed=True)['PitNextLap'].agg(['mean','count'])
fig_ln = make_subplots(specs=[[{"secondary_y": True}]])
fig_ln.add_trace(go.Bar(x=[str(i) for i in ln_rate.index], y=ln_rate['count'],
                        name='Sample count', marker_color='#cccccc', opacity=0.6),
                 secondary_y=False)
fig_ln.add_trace(go.Scatter(x=[str(i) for i in ln_rate.index], y=ln_rate['mean']*100,
                            mode='lines+markers', name='Pit rate (%)',
                            line=dict(color=PALETTE['pos'], width=3)),
                 secondary_y=True)
fig_ln.update_layout(title='LapNumber vs pit-next-lap rate')
fig_ln.update_yaxes(title_text='Sample count', secondary_y=False)
fig_ln.update_yaxes(title_text='Pit rate (%)', secondary_y=True)
div_ln = fig_to_div(fig_ln, 'c_ln', 400)
CHART_I18N['c_ln'] = {
    'en': {'title.text': 'LapNumber vs pit-next-lap rate',
           'yaxis.title.text': 'Sample count', 'yaxis2.title.text': 'Pit rate (%)'},
    'zh': {'title.text': 'LapNumber vs 下一圈進站比例',
           'yaxis.title.text': '樣本數', 'yaxis2.title.text': 'Pit 比例 (%)'},
    'trace_names': {'en': ['Sample count', 'Pit rate (%)'], 'zh': ['樣本數', 'Pit 比例 (%)']},
}

rc = df.groupby('Race')['PitNextLap'].agg(['mean', 'count']).sort_values('mean')
fig_rc = go.Figure(go.Bar(
    x=rc['mean'].values*100, y=rc.index, orientation='h',
    marker_color=PALETTE['primary'],
    text=[f"{m*100:.1f}%" for m in rc['mean']], textposition='outside'))
fig_rc.update_layout(title='Pit rate by Race (highest: Chinese GP, lowest: Mexico City GP)',
                     xaxis_title='Pit rate (%)', yaxis=dict(autorange='reversed'))
div_rc = fig_to_div(fig_rc, 'c_rc', 600)
CHART_I18N['c_rc'] = {
    'en': {'title.text': 'Pit rate by Race (highest: Chinese GP, lowest: Mexico City GP)',
           'xaxis.title.text': 'Pit rate (%)'},
    'zh': {'title.text': '各 Race 的 Pit 比例（中國 GP 最高、墨西哥 GP 最低）',
           'xaxis.title.text': 'Pit 比例 (%)'},
}

# ===================== 6. Correlation =====================
num_for_corr = ['Year','PitStop','LapNumber','Stint','TyreLife','Position',
                'LapTime (s)','LapTime_Delta','Cumulative_Degradation',
                'RaceProgress','Position_Change','PitNextLap']
corr = df[num_for_corr].corr()
fig_corr = go.Figure(go.Heatmap(
    z=corr.values, x=corr.columns, y=corr.columns,
    colorscale='RdBu', zmid=0, zmin=-1, zmax=1,
    text=corr.round(2).values, texttemplate='%{text}'))
fig_corr.update_layout(title='Numeric feature correlation matrix',
                       xaxis=dict(tickangle=-30), yaxis=dict(autorange='reversed'))
div_corr = fig_to_div(fig_corr, 'c_corr', 560)
CHART_I18N['c_corr'] = {
    'en': {'title.text': 'Numeric feature correlation matrix'},
    'zh': {'title.text': '數值特徵相關係數矩陣'},
}

tcorr = corr['PitNextLap'].drop('PitNextLap').sort_values()
fig_tcorr = go.Figure(go.Bar(
    x=tcorr.values, y=tcorr.index, orientation='h',
    marker_color=['#e63946' if v > 0 else '#1d3557' for v in tcorr.values],
    text=[f'{v:.3f}' for v in tcorr.values], textposition='outside'))
fig_tcorr.update_layout(title='Correlation of each feature with PitNextLap',
                        xaxis_title='Pearson r')
div_tcorr = fig_to_div(fig_tcorr, 'c_tcorr', 420)
CHART_I18N['c_tcorr'] = {
    'en': {'title.text': 'Correlation of each feature with PitNextLap',
           'xaxis.title.text': 'Pearson r'},
    'zh': {'title.text': '各特徵 vs PitNextLap 的相關係數',
           'xaxis.title.text': 'Pearson r'},
}

# ===================== 7. Outliers =====================
out_cols = ['LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation']
fig_box = make_subplots(rows=1, cols=3, subplot_titles=out_cols)
for i, col in enumerate(out_cols, start=1):
    s = df[col].dropna()
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lf = max(s.min(), q1 - 1.5 * iqr)
    uf = min(s.max(), q3 + 1.5 * iqr)
    out = s[(s < lf) | (s > uf)]
    if len(out) > 200:
        out = out.sample(200, random_state=0)
    fig_box.add_trace(go.Box(q1=[q1], median=[med], q3=[q3],
                             lowerfence=[lf], upperfence=[uf],
                             mean=[s.mean()], sd=[s.std()], x=[col], name=col,
                             marker_color=PALETTE['primary'], showlegend=False), row=1, col=i)
    fig_box.add_trace(go.Scatter(x=[col]*len(out), y=out.values, mode='markers',
                                 marker=dict(color=PALETTE['pos'], size=4, opacity=0.5),
                                 showlegend=False), row=1, col=i)
fig_box.update_layout(title='Outlier analysis (safety-car / red-flag laps; outliers sampled)')
div_box = fig_to_div(fig_box, 'c_box', 460)
CHART_I18N['c_box'] = {
    'en': {'title.text': 'Outlier analysis (safety-car / red-flag laps; outliers sampled)'},
    'zh': {'title.text': '極端值分析（含安全車/紅旗等異常圈，離群點抽樣顯示）'},
}

drv = df['Driver'].value_counts()
drv_buckets = pd.cut(drv.values, bins=[0,10,50,100,500,2000],
                     labels=['<=10','11-50','51-100','101-500','501-2000'])
drv_buc = pd.Series(drv_buckets).value_counts().sort_index()
n_drivers = df['Driver'].nunique()
fig_drv = go.Figure(go.Bar(
    x=drv_buc.index.astype(str), y=drv_buc.values,
    marker_color=PALETTE['primary'], text=drv_buc.values, textposition='outside'))
fig_drv.update_layout(title=f'Driver sample-count distribution ({n_drivers} drivers total)',
                      xaxis_title='Driver sample-count bucket', yaxis_title='Number of drivers')
div_drv = fig_to_div(fig_drv, 'c_drv', 360)
CHART_I18N['c_drv'] = {
    'en': {'title.text': f'Driver sample-count distribution ({n_drivers} drivers total)',
           'xaxis.title.text': 'Driver sample-count bucket',
           'yaxis.title.text': 'Number of drivers'},
    'zh': {'title.text': f'Driver 樣本數分布（共 {n_drivers} 位選手）',
           'xaxis.title.text': '選手樣本數區間', 'yaxis.title.text': '選手數'},
}

# ===================== top lap table =====================
top_lap_html = df.nlargest(10, 'LapTime (s)')[
    ['Driver','Race','Year','LapNumber','Compound','LapTime (s)','LapTime_Delta','PitStop','PitNextLap']
].to_html(index=False, classes='data-table', border=0)

now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')

# ===================== Recommendations =====================
PRIO = {'high': ('High', '高', '#e63946'),
        'mid':  ('Medium', '中', '#f4a261'),
        'low':  ('Low', '低', '#2a9d8f')}

RECOMMENDATIONS = [
  {'id':1,'prio':'high',
   'title_en':'Handle target class imbalance',
   'title_zh':'處理目標類別不平衡 (Class Imbalance)',
   'evidence_en':'PitNextLap=1 is only 19.9% of rows vs 80.1% for class 0 — a moderate imbalance.',
   'evidence_zh':'PitNextLap=1 僅佔 19.9%，0 佔 80.1%，是中度不平衡。',
   'why_en':'A model trained on raw accuracy can predict 0 for everything and still score 80%, while recall on the minority class stays poor. Competitions usually grade with ROC-AUC / log-loss, so imbalance affects both threshold choice and the gradient direction during training.',
   'why_zh':'若直接用 accuracy 訓練，模型容易全部預測 0 也能拿到 80% 準確率，但對 minority class 的召回會很差。比賽通常用 ROC-AUC / log-loss 評分，類別不平衡會影響 threshold 選擇與梯度方向。',
   'how':"""from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(class_weight='balanced')

import lightgbm as lgb
neg, pos = (y==0).sum(), (y==1).sum()
model = lgb.LGBMClassifier(scale_pos_weight=neg/pos, objective='binary')

from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)"""},

  {'id':2,'prio':'high',
   'title_en':'Clip or flag extreme values in LapTime / LapTime_Delta / Cumulative_Degradation',
   'title_zh':'裁切或標記 LapTime / LapTime_Delta / Cumulative_Degradation 的極端值',
   'evidence_en':'LapTime (s) has a median of 90.5s but a max of 2507s, while the 99.9th percentile is only 146.7s. LapTime_Delta and Cumulative_Degradation also have extreme tails spanning 1000+ units.',
   'evidence_zh':'LapTime (s) 中位數 90.5 秒，最大值 2507 秒、99.9% 才 146.7 秒。LapTime_Delta、Cumulative_Degradation 也都有跨 1000 級距的極端尾部。',
   'why_en':'These extremes come from safety cars, virtual safety cars, red flags, in/out laps and pit-lane laps; they are not noise but observations with a different physical meaning. Tree models tolerate them, but linear and distance-based models (kNN, SVM) get badly distorted.',
   'why_zh':'這些離群值來自安全車、虛擬安全車、紅旗、進站圈、Pit Lane 圈等狀況；數值不是 outlier 而是「不同物理意義的觀測」。直接交給樹模型還能容忍，但給線性模型 / 距離為基礎的模型會嚴重失真。',
   'how':"""df['LapTime_norm'] = df.groupby(['Race','Year'])['LapTime (s)'].transform(
    lambda s: s.clip(s.quantile(0.005), s.quantile(0.995))
)

df['is_anomaly_lap'] = (df['LapTime (s)'] > df.groupby(['Race','Year'])['LapTime (s)']
                        .transform('median') * 1.5).astype(int)
df['LapTime_log'] = np.log1p(df['LapTime (s)'])"""},

  {'id':3,'prio':'high',
   'title_en':'Normalize LapTime into a "relative lap time"',
   'title_zh':'把 LapTime 正規化成「相對單圈」',
   'evidence_en':'LapTime is heavily driven by the circuit: Austria ~71.5s vs Belgium ~112.2s, so comparing raw lap times across races is meaningless.',
   'evidence_zh':'LapTime 強烈受賽道影響：奧地利 71.5 秒 vs 比利時 112.2 秒，跨 race 直接比較沒意義。',
   'why_en':"Raw LapTime correlates strongly with the race, so the model learns \"which circuit\" rather than \"how fast the driver is\". Converting it to a value relative to that race's median lap time strips out the circuit effect and lets the feature reflect tyre / driving state.",
   'why_zh':'原始 LapTime 跟 race 強相關 → 模型學到的不是「車手快不快」而是「在哪個賽道」。把它轉換成「相對於該場比賽的中位圈速」，可以剝離賽道效應，讓特徵真正反映輪胎/操駕狀態。',
   'how':"""df['lap_baseline'] = df.groupby(['Race','Year'])['LapTime (s)'].transform('median')
df['LapTime_rel']  = df['LapTime (s)'] / df['lap_baseline']
df['LapTime_diff'] = df['LapTime (s)'] - df['lap_baseline']

df['stint_baseline'] = df.groupby(['Race','Year','Driver','Stint'])['LapTime (s)'].transform(
    lambda s: s.iloc[:3].median()
)"""},

  {'id':4,'prio':'high',
   'title_en':'Handle the high cardinality of Driver (887 unique, 225 with <=10 laps)',
   'title_zh':'處理 Driver 的高基數 (887 unique, 225 個 ≤10 圈)',
   'evidence_en':'Driver has 887 unique values mixing two naming schemes — 3-letter codes (real current F1 abbreviations) and D000-style anonymized historical drivers; one-hot encoding would explode.',
   'evidence_zh':'Driver 有 887 個唯一值，3 字母 (現役 F1 真實縮寫) 與 D000 (匿名歷史車手) 兩種命名混存；one-hot 會爆炸。',
   'why_en':'One-hot produces hundreds of sparse columns; plain label encoding gives a tree model a false ordering. Target encoding overfits badly on rare categories. A combination of frequency encoding, rare-category merging and smoothed target encoding works best.',
   'why_zh':'one-hot 會產生數百個稀疏欄位；直接 label encode 又會給樹模型錯誤的順序。Target encoding 在 minority 類別會嚴重 overfit。',
   'how':"""import re
df['driver_is_real'] = df['Driver'].str.match(r'^[A-Z]{3}$').astype(int)

counts = df['Driver'].value_counts()
df['Driver_clean'] = df['Driver'].where(df['Driver'].map(counts) >= 50, 'OTHER')

from category_encoders import TargetEncoder
te = TargetEncoder(cols=['Driver'], smoothing=20)
X_train_enc = te.fit_transform(X_train, y_train)

df['Driver_freq'] = df['Driver'].map(counts)"""},

  {'id':5,'prio':'mid',
   'title_en':'Build Compound x TyreLife interaction features',
   'title_zh':'Compound + TyreLife 做交互特徵',
   'evidence_en':'HARD averages 17.8 laps of TyreLife with a 32.8% pit rate; MEDIUM averages 11.8 laps with 10.1% — the "time to change tyres" differs sharply by compound.',
   'evidence_zh':'HARD 平均 TyreLife 17.8、Pit 比例 32.8%；MEDIUM 平均 11.8、Pit 10.1%；不同配方的「該換胎時間點」差很多。',
   'why_en':'On its own TyreLife is just "laps used", but 15 laps on a soft tyre and 15 on a hard tyre mean very different remaining life. Interaction features let the model directly see wear rate relative to the compound.',
   'why_zh':'單獨看 TyreLife 是「輪胎用了幾圈」，但軟胎用 15 圈跟硬胎用 15 圈代表的剩餘壽命完全不同。建立交互特徵能讓模型直接看到「相對於該配方的耗損率」。',
   'how':"""median_life = df.groupby('Compound')['TyreLife'].transform('median')
df['TyreLife_ratio'] = df['TyreLife'] / median_life

expected = {'SOFT': 18, 'MEDIUM': 25, 'HARD': 35, 'INTERMEDIATE': 20, 'WET': 15}
df['life_ratio_expected'] = df['TyreLife'] / df['Compound'].map(expected)

df['compound_race_avg_stint'] = df.groupby(['Compound','Race'])['TyreLife'].transform('max')"""},

  {'id':6,'prio':'mid',
   'title_en':'Encode Compound as an ordinal feature (not just one-hot)',
   'title_zh':'把 Compound 用 Ordinal Encoding (而非單純 one-hot)',
   'evidence_en':'Compound is a 5-level wet/dry + soft/hard scale: SOFT < MEDIUM < HARD (dry), INTERMEDIATE < WET (wet).',
   'evidence_zh':'Compound 是 5 級的乾濕 + 軟硬序列：SOFT < MEDIUM < HARD（乾胎），INTERMEDIATE < WET（雨胎）。',
   'why_en':'Dry tyres have a clear hardness order, so ordinal encoding is tree-model friendly and preserves the physical meaning; wet tyres are encoded separately to avoid a false ordering.',
   'why_zh':'乾胎之間有明確的「軟硬」序，Ordinal Encoding 對樹模型友善且可保留物理意義；雨胎獨立編碼避免被誤排序。',
   'how':"""hardness = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3, 'INTERMEDIATE': 0, 'WET': 0}
df['compound_hardness'] = df['Compound'].map(hardness)
df['is_wet_tyre'] = df['Compound'].isin(['INTERMEDIATE','WET']).astype(int)

df = pd.get_dummies(df, columns=['Compound'], prefix='C')"""},

  {'id':7,'prio':'mid',
   'title_en':'Add time-series features (lag / rolling) to strengthen the pit signal',
   'title_zh':'建立時序特徵 (lag / rolling) 強化進站訊號',
   'evidence_en':'PitStop (pitting on the current lap) correlates only 0.05 with PitNextLap, but TyreLife, Stint and Cumulative_Degradation correlate strongly — so the pit decision depends on the trend over recent laps.',
   'evidence_zh':'PitStop（當前圈進站）對 PitNextLap 相關性 0.05，但 TyreLife、Stint、Cumulative_Degradation 與 target 相關性高 → 進站決策跟「最近幾圈的趨勢」有關。',
   'why_en':'Pitting is a rhythm-based decision: a lap time suddenly dropping off or grip fading is hidden in "how LapTime changed over the last 3 laps". Lag and rolling features feed that temporal information to a model that otherwise only sees the current lap.',
   'why_zh':'進站是「節奏型」決策：圈速突然變慢、輪胎抓地力變差，這些訊號隱藏在「過去 3 圈 LapTime 的變化」裡。Lag 與 rolling 可以把時序資訊餵給原本只看當前圈的模型。',
   'how':"""df = df.sort_values(['Race','Year','Driver','Stint','LapNumber']).reset_index(drop=True)
g = df.groupby(['Race','Year','Driver','Stint'])

for k in [1,2,3]:
    df[f'lap_lag{k}']     = g['LapTime (s)'].shift(k)
    df[f'lap_diff_lag{k}']= df['LapTime (s)'] - df[f'lap_lag{k}']

df['lap_roll3_mean'] = g['LapTime (s)'].rolling(3, min_periods=1).mean().values
df['lap_roll3_std']  = g['LapTime (s)'].rolling(3, min_periods=1).std().values"""},

  {'id':8,'prio':'mid',
   'title_en':'Check and isolate Pre-Season Testing samples',
   'title_zh':'檢查並隔離 Pre-Season Testing 樣本',
   'evidence_en':'Race includes Pre-Season Testing (22,492 rows, 5%), whose pitting logic is completely different from real races.',
   'evidence_zh':'Race 包含 Pre-Season Testing（22,492 筆，5%），它的進站邏輯跟正式比賽完全不同。',
   'why_en':'Testing-lap pit decisions serve engineering goals, not race strategy. Mixing them with real races teaches the model noise.',
   'why_zh':'測試圈的進站決策是工程目的而非比賽策略，把它跟正式比賽混在一起訓練，會讓模型學到雜訊。',
   'how':"""df_train = df[df['Race'] != 'Pre-Season Testing'].copy()

df['is_testing'] = (df['Race'] == 'Pre-Season Testing').astype(int)"""},

  {'id':9,'prio':'low',
   'title_en':'RaceProgress, LapNumber and Stint are highly collinear',
   'title_zh':'RaceProgress、LapNumber、Stint 互相高度共線',
   'evidence_en':'LapNumber and RaceProgress carry the same information on different scales; all three correlate with the target at roughly 0.2~0.27.',
   'evidence_zh':'LapNumber vs RaceProgress 是同一個資訊不同尺度，三者跟 target 的相關性都接近 0.2~0.27。',
   'why_en':'Linear models are sensitive to collinear features (unstable coefficients). Tree models cope, but removing redundancy still speeds things up and reduces overfitting. RaceProgress is the normalized version and is more comparable across circuits.',
   'why_zh':'線性模型對共線特徵敏感（係數不穩定），雖然樹模型不太受影響，但去掉冗餘還是能加速、減少過擬合。',
   'how':"""df['stint_lap'] = df['TyreLife']
df['lap_remaining'] = (1 - df['RaceProgress'])"""},

  {'id':10,'prio':'low',
   'title_en':'Build derived features from Position / Position_Change',
   'title_zh':'建立 Position / Position_Change 衍生特徵',
   'evidence_en':'Position and Position_Change correlate weakly with the target (0.02 / 0.05), but losing places is theoretically linked to team-ordered pit stops.',
   'evidence_zh':'Position 和 Position_Change 跟 target 相關不強（0.02 / 0.05），但理論上「掉名次」與「卡車隊指令進站」相關。',
   'why_en':'Raw standings can be squeezed for extra "relative position" and "attacking vs defending" signals, helping the model catch undercut / overcut strategies.',
   'why_zh':'原始名次資訊可以再榨出「相對名次」、「進攻 vs 防守」訊號，幫模型抓到 undercut/overcut 策略。',
   'how':"""df['in_points'] = (df['Position'] <= 10).astype(int)
df['gained_pos'] = (df['Position_Change'] > 0).astype(int)
df['lost_pos']   = (df['Position_Change'] < 0).astype(int)
df['pos_gap_to_leader'] = df['Position'] - 1"""},

  {'id':11,'prio':'low',
   'title_en':'Exclude id from the training features',
   'title_zh':'把 id 從訓練特徵中排除',
   'evidence_en':'id is a 0~439139 running number; its unique count equals the row count and it has no causal link to the target (correlation ~0).',
   'evidence_zh':'id 是 0~439139 的流水號，唯一值 = 列數，與 target 無因果關係（相關 ~0）。',
   'why_en':'If id is kept, a tree model may treat it as a per-sample fingerprint and overfit, especially with deep trees.',
   'why_zh':'保留 id 給樹模型，模型有可能把它當成「樣本指紋」過擬合，特別是 deep tree。',
   'how':"""drop_cols = ['id']
X = df.drop(columns=drop_cols + ['PitNextLap'])
y = df['PitNextLap'].astype(int)"""},

  {'id':12,'prio':'high',
   'title_en':'Split validation by race to avoid time-series leakage',
   'title_zh':'驗證切分要按「比賽」分組，避免時序洩漏',
   'evidence_en':'Adjacent laps of the same driver in the same race are highly correlated; a random split lets train and validation leak into each other.',
   'evidence_zh':'同一場比賽同一車手的相鄰圈高度相關，隨機 split 會讓 train/val 互相洩題。',
   'why_en':'If train contains (Driver=HAM, Race=Monaco 2024, Lap=20) and validation contains Lap=21, the model just "sees the previous lap and guesses the next". CV scores get inflated and collapse on the leaderboard.',
   'why_zh':'若 train 含 (Driver=HAM, Race=Monaco 2024, Lap=20)、val 含 Lap=21，模型只是「看到上一圈就猜下一圈」，CV 分數會高估，在 leaderboard 上崩盤。',
   'how':"""from sklearn.model_selection import GroupKFold
groups = df['Race'].astype(str) + '_' + df['Year'].astype(str)
gkf = GroupKFold(n_splits=5)
for tr, va in gkf.split(df, y, groups=groups):
    ...

train_mask = df['Year'] <= 2024
val_mask   = df['Year'] == 2025"""},
]

def render_recommendations(recs):
    parts = []
    lbl_evidence = T('📊 Evidence', '📊 觀察依據')
    lbl_why = T('🤔 Why this works', '🤔 為什麼這樣做')
    lbl_how = T('🛠 Python example', '🛠 Python 範例')
    for r in recs:
        p_en, p_zh, p_color = PRIO[r['prio']]
        prio = T(f'Priority: {p_en}', f'優先級：{p_zh}')
        title = T(r['title_en'], r['title_zh'])
        evidence = T(r['evidence_en'], r['evidence_zh'])
        why = T(r['why_en'], r['why_zh'])
        how = htmllib.escape(r['how'])
        parts.append(f"""
        <details class="rec" open>
          <summary>
            <span class="rec-num">{r['id']}</span>
            <span class="rec-title">{title}</span>
            <span class="rec-prio" style="background:{p_color}">{prio}</span>
          </summary>
          <div class="rec-body">
            <div class="rec-block">
              <div class="rec-label">{lbl_evidence}</div>
              <div class="rec-content">{evidence}</div>
            </div>
            <div class="rec-block">
              <div class="rec-label">{lbl_why}</div>
              <div class="rec-content">{why}</div>
            </div>
            <div class="rec-block">
              <div class="rec-label">{lbl_how}</div>
              <pre><code>{how}</code></pre>
            </div>
          </div>
        </details>
        """)
    return '\n'.join(parts)

recs_html = render_recommendations(RECOMMENDATIONS)

# ===================== embedded preprocessor (bilingual) =====================
with open(PREPROC_EN_PY, encoding='utf-8') as fp:
    PREPROC_EN = fp.read()
with open(PREPROC_ZH_PY, encoding='utf-8') as fp:
    PREPROC_ZH = fp.read()
preproc_code_span = T(htmllib.escape(PREPROC_EN), htmllib.escape(PREPROC_ZH))

# ===================== Insights =====================
INSIGHTS = [
  (f'The dataset has {n_rows:,} rows x {n_cols} columns, using {mem_mb:.1f} MB of memory',
   f'資料共 {n_rows:,} 筆 × {n_cols} 欄，記憶體 {mem_mb:.1f} MB'),
  ('No missing values at all (typical of an already-cleaned Kaggle dataset)',
   '完全沒有缺失值（這是 Kaggle 已清理過的資料典型特徵）'),
  ('The target PitNextLap is binary with a class imbalance of roughly 80 : 20 (negative : positive)',
   '目標 PitNextLap 為二元類別，類別不平衡比例約 80 : 20（負 : 正）'),
  ('Driver is a high-cardinality categorical (887 values) mixing 3-letter real abbreviations with D000-style anonymized codes',
   'Driver 為高基數類別（887 種），混合「3 字母真實縮寫」與「D000 匿名代號」'),
  ('LapTime has an extreme tail (max 2507s) caused by safety-car or red-flag laps',
   'LapTime 含有極端尾部（最大 2507 秒），來自安全車或紅旗圈'),
  ('TyreLife, LapNumber, Stint and RaceProgress are positively correlated with the target (r ~ 0.19~0.27)',
   'TyreLife、LapNumber、Stint、RaceProgress 與目標呈正相關（r ≈ 0.19~0.27）'),
  ('Cumulative_Degradation is negatively correlated with the target (r ~ -0.17)',
   'Cumulative_Degradation 與目標呈負相關（r ≈ -0.17）'),
  ('Pit rate differs hugely by Compound: HARD 32.8%, MEDIUM 10.1%, WET 2.5%',
   'Compound 的進站率差異巨大：HARD 32.8%、MEDIUM 10.1%、WET 2.5%'),
  ('Race includes Pre-Season Testing, whose pitting logic differs from real races',
   'Race 包含 Pre-Season Testing，進站邏輯與正式比賽不同'),
  ('Pit probability peaks mid-race (RaceProgress 0.4~0.6), forming an inverted-U shape',
   '中段比賽（RaceProgress 0.4~0.6）的進站機率最高，呈倒 U 形'),
]
insights_html = '\n'.join([f'<li>{T(en, zh)}</li>' for en, zh in INSIGHTS])

# ===================== CSS =====================
CSS = """
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
  margin: 0; padding: 0; background: #f6f7fb; color: #1d2433; line-height: 1.6;
}
.container { max-width: 1200px; margin: 0 auto; padding: 32px 24px 80px; }
h1 { font-size: 2.0rem; margin: 0 0 8px; color: #0d2557; }
h2 { font-size: 1.4rem; margin: 48px 0 16px; color: #0d2557;
     border-bottom: 3px solid #0d6efd; padding-bottom: 6px; }
h3 { font-size: 1.1rem; margin: 24px 0 12px; color: #1d3557; }
.subtitle { color: #6c757d; margin: 0 0 24px; }

.langbar {
  position: sticky; top: 0; z-index: 50;
  display: flex; justify-content: flex-end; gap: 0;
  padding: 8px 0; margin-bottom: 4px;
}
.langbar .inner {
  background: white; border-radius: 999px; padding: 4px;
  box-shadow: 0 2px 8px rgba(13,37,87,0.15); display: inline-flex; gap: 2px;
}
.lang-btn {
  border: none; background: transparent; cursor: pointer;
  padding: 6px 18px; border-radius: 999px; font-size: 0.88rem;
  font-weight: 600; color: #6c757d; transition: all 0.15s;
}
.lang-btn:hover { color: #0d6efd; }
.lang-btn.active { background: #0d6efd; color: white; }

.card {
  background: white; border-radius: 12px; padding: 24px;
  box-shadow: 0 1px 3px rgba(13, 37, 87, 0.08); margin-bottom: 20px;
}
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px; margin: 16px 0 24px;
}
.kpi {
  background: linear-gradient(135deg, #0d6efd 0%, #4d8eff 100%);
  color: white; padding: 18px 20px; border-radius: 10px;
  box-shadow: 0 4px 10px rgba(13, 110, 253, 0.2);
}
.kpi-label { font-size: 0.85rem; opacity: 0.9; }
.kpi-value { font-size: 1.6rem; font-weight: 700; margin-top: 4px; }

.toc { background: white; border-radius: 12px; padding: 16px 24px;
       box-shadow: 0 1px 3px rgba(13, 37, 87, 0.08); margin-bottom: 24px; }
.toc ol { margin: 8px 0; padding-left: 20px; }
.toc a { color: #0d6efd; text-decoration: none; }
.toc a:hover { text-decoration: underline; }

.data-table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
.data-table th { background: #0d2557; color: white; padding: 8px 12px;
                 text-align: left; position: sticky; top: 0; }
.data-table td { padding: 6px 12px; border-bottom: 1px solid #e9ecef; }
.data-table tr:nth-child(even) { background: #fafbfc; }
.data-table tr:hover { background: #eef4ff; }
.scrollable { max-height: 480px; overflow: auto; border-radius: 8px; }

.insights ul { padding-left: 24px; }
.insights li { margin-bottom: 6px; }

.rec { background: white; border-radius: 10px; margin-bottom: 14px;
       box-shadow: 0 1px 3px rgba(13, 37, 87, 0.06); overflow: hidden; }
.rec summary {
  padding: 14px 18px; cursor: pointer; display: flex; align-items: center;
  gap: 12px; list-style: none; user-select: none;
  background: linear-gradient(to right, #f8fafe, #ffffff);
  border-left: 4px solid #0d6efd;
}
.rec summary::-webkit-details-marker { display: none; }
.rec[open] summary { border-bottom: 1px solid #eef2f7; }
.rec-num {
  background: #0d6efd; color: white; border-radius: 50%;
  width: 28px; height: 28px; display: inline-flex;
  align-items: center; justify-content: center; font-weight: 700; flex-shrink: 0;
}
.rec-title { flex: 1; font-weight: 600; color: #0d2557; }
.rec-prio { color: white; font-size: 0.78rem; padding: 4px 10px;
            border-radius: 999px; font-weight: 600; white-space: nowrap; }
.rec-body { padding: 16px 22px 22px; }
.rec-block { margin-bottom: 14px; }
.rec-label { font-weight: 700; color: #0d2557; font-size: 0.92rem; margin-bottom: 4px; }
.rec-content { color: #1d2433; }
.rec pre {
  background: #0d2557; color: #e0e8ff; padding: 14px 18px;
  border-radius: 8px; overflow-x: auto;
  font-family: "Fira Code", Consolas, Monaco, monospace;
  font-size: 0.85rem; line-height: 1.6; margin: 6px 0 0;
}
.legend-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 8px 0 16px;
              font-size: 0.88rem; color: #495057; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }

footer { margin-top: 60px; padding: 24px 0; text-align: center;
         color: #6c757d; font-size: 0.85rem; border-top: 1px solid #dee2e6; }

.copy-btn { background: #0d6efd; color: white; border: none;
            padding: 6px 14px; border-radius: 6px; cursor: pointer;
            font-size: 0.85rem; font-weight: 600; transition: background 0.2s; }
.copy-btn:hover { background: #0b5ed7; }
.copy-btn:active { background: #084298; }

pre.big-code {
  max-height: 640px; overflow: auto;
  background: #0d2557; color: #e0e8ff; padding: 16px 20px;
  border-radius: 8px; font-size: 0.78rem; line-height: 1.55;
  font-family: "Fira Code", Consolas, Monaco, monospace;
}
pre.big-code code { white-space: pre; background: transparent; color: inherit; }
"""

# ===================== JS =====================
JS = """
var CHART_I18N = __CHART_I18N__;
function setLang(lang){
  var nodes = document.querySelectorAll('.i18n');
  for(var i=0;i<nodes.length;i++){
    var el = nodes[i];
    var v = (lang==='zh') ? el.getAttribute('data-zh') : el.getAttribute('data-en');
    if(v!==null) el.innerHTML = v;
  }
  var be=document.getElementById('btn-en'), bz=document.getElementById('btn-zh');
  if(be) be.classList.toggle('active', lang==='en');
  if(bz) bz.classList.toggle('active', lang==='zh');
  document.documentElement.setAttribute('lang', lang==='zh'?'zh-Hant':'en');
  applyChartLang(lang);
}
function applyChartLang(lang){
  if(typeof Plotly==='undefined') return;
  for(var id in CHART_I18N){
    var el=document.getElementById(id);
    if(!el || !el.data) continue;
    var spec=CHART_I18N[id];
    try{
      if(spec[lang]) Plotly.relayout(el, spec[lang]);
      if(spec.trace_names) Plotly.restyle(el, {name: spec.trace_names[lang]});
      if(spec.x) Plotly.restyle(el, {x:[spec.x[lang]]}, [0]);
    }catch(e){}
  }
}
function copyPreproc(btn){
  var code = document.getElementById('preproc-code').innerText;
  navigator.clipboard.writeText(code).then(function(){
    var orig = btn.getAttribute('data-label') || btn.innerText;
    btn.setAttribute('data-label', orig);
    btn.innerText = '✅';
    setTimeout(function(){ btn.innerHTML = ''; var s=document.createElement('span');
      s.className='i18n'; s.setAttribute('data-en','📋 Copy all code');
      s.setAttribute('data-zh','📋 複製整段程式碼');
      var lang=document.getElementById('btn-zh').classList.contains('active')?'zh':'en';
      s.innerHTML = lang==='zh'? s.getAttribute('data-zh'): s.getAttribute('data-en');
      btn.appendChild(s);
    }, 1600);
  });
}
document.addEventListener('DOMContentLoaded', function(){ setLang('en'); });
"""
JS = JS.replace('__CHART_I18N__', json.dumps(CHART_I18N, ensure_ascii=False))

# ===================== assemble HTML =====================
def H2(sid, en, zh):
    return f'<h2 id="{sid}">{T(en, zh)}</h2>'

dtype_items = ''.join(
    f'<li><code>{k}</code>: {v} {T("columns", "欄")}</li>' for k, v in dtype_counts.items())

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>F1 PitNextLap EDA Report</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">

  <div class="langbar"><div class="inner">
    <button id="btn-en" class="lang-btn active" onclick="setLang('en')">EN</button>
    <button id="btn-zh" class="lang-btn" onclick="setLang('zh')">繁體中文</button>
  </div></div>

  <h1>🏎 {T('F1 PitNextLap EDA Interactive Report', 'F1 PitNextLap EDA 互動分析報表')}</h1>
  <p class="subtitle">Kaggle Playground Series S6E5 · train.csv · {T('Generated', '產出時間')} {now_str}</p>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">{T('Rows', '資料筆數')}</div><div class="kpi-value">{n_rows:,}</div></div>
    <div class="kpi"><div class="kpi-label">{T('Columns', '特徵欄位')}</div><div class="kpi-value">{n_cols}</div></div>
    <div class="kpi"><div class="kpi-label">{T('Columns with missing', '缺失值欄位')}</div><div class="kpi-value">{n_missing_cols}</div></div>
    <div class="kpi"><div class="kpi-label">{T('Positive class', '目標正類別')}</div><div class="kpi-value">19.9%</div></div>
    <div class="kpi"><div class="kpi-label">{T('Memory', '記憶體')}</div><div class="kpi-value">{mem_mb:.0f} MB</div></div>
  </div>

  <div class="toc">
    <strong>{T('Contents', '目錄')}</strong>
    <ol>
      <li><a href="#sec1">{T('1. Data overview & type check', '1. 資料概況與型別檢查')}</a></li>
      <li><a href="#sec2">{T('2. Target variable PitNextLap distribution', '2. 目標欄位 PitNextLap 分布')}</a></li>
      <li><a href="#sec3">{T('3. Numeric feature distributions', '3. 數值特徵分布')}</a></li>
      <li><a href="#sec4">{T('4. Categorical feature distributions', '4. 類別特徵分布')}</a></li>
      <li><a href="#sec5">{T('5. Feature vs target relationships', '5. 特徵 vs 目標的關係')}</a></li>
      <li><a href="#sec6">{T('6. Correlation analysis', '6. 相關性分析')}</a></li>
      <li><a href="#sec7">{T('7. Outliers & high-cardinality columns', '7. 異常值與高基數欄位')}</a></li>
      <li><a href="#sec8">{T('8. Key findings summary', '8. 重點觀察摘要')}</a></li>
      <li><a href="#sec9">{T('9. Preprocessing recommendations (rationale + Python)', '9. 資料前處理建議（含理由 + Python 範例）')}</a></li>
      <li><a href="#sec10">{T('10. Full F1Preprocessor class (copy & reuse)', '10. 完整 F1Preprocessor 類別（可直接複製重用）')}</a></li>
    </ol>
  </div>

  {H2('sec1', '1. Data overview & type check', '1. 資料概況與型別檢查')}
  <div class="card">
    <p>{T(f'The dataset has <strong>{n_rows:,} rows x {n_cols} columns</strong>, with no missing values. Type breakdown:',
          f'整份資料 <strong>{n_rows:,} 列 × {n_cols} 欄</strong>，無缺失值，主要型別分布如下：')}</p>
    <ul>{dtype_items}</ul>
    <p>{T('The table below lists each column with its type, missing count, unique count and an example value:',
          '下表整理每個欄位的型別、缺失、唯一值與範例：')}</p>
    <div class="scrollable">{dtypes_html}</div>
  </div>

  {H2('sec2', '2. Target variable PitNextLap distribution', '2. 目標欄位 PitNextLap 分布')}
  <div class="card">
    <p>{T('The target is binary: <strong>0 = no pit on the next lap</strong>, <strong>1 = pit on the next lap</strong>. It is moderately imbalanced, so weighting or threshold tuning is needed during training.',
          '目標為二元分類：<strong>0 = 下一圈不進站</strong>，<strong>1 = 下一圈進站</strong>。屬於中度類別不平衡，需要在訓練時調整權重或門檻。')}</p>
    {div_target}
  </div>

  {H2('sec3', '3. Numeric feature distributions', '3. 數值特徵分布')}
  <div class="card">
    <p>{T('Distribution of each numeric column (extremes clipped to the 0.5%~99.5% range for readability):',
          '各數值欄位的分布（極端值已裁切到 0.5%~99.5% 區間以利閱讀）：')}</p>
    {div_num}
  </div>

  {H2('sec4', '4. Categorical feature distributions', '4. 類別特徵分布')}
  <div class="card">
    <h3>{T('4.1 Compound (tyre compound)', '4.1 Compound（輪胎配方）')}</h3>
    {div_comp}
    <h3>{T('4.2 Race (circuit)', '4.2 Race（賽道）')}</h3>
    {div_race}
    <h3>{T('4.3 Year', '4.3 Year（年份）')}</h3>
    {div_year}
  </div>

  {H2('sec5', '5. Feature vs target relationships', '5. 特徵 vs 目標的關係')}
  <div class="card">
    <h3>{T('5.1 Compound vs PitNextLap', '5.1 Compound vs PitNextLap')}</h3>
    <p>{T('The HARD compound has the highest pit rate after use (32.8%); WET tyres are lowest (2.5%).',
          'HARD 配方使用後進站機率最高（32.8%），WET 雨胎反而最低（2.5%）。')}</p>
    {div_ct}
    <h3>{T('5.2 TyreLife vs PitNextLap', '5.2 TyreLife vs PitNextLap')}</h3>
    <p>{T('The more laps a tyre has done, the higher the pit probability; above 20 laps it exceeds 30%.',
          '輪胎用越多圈，進站機率越高；20 圈以上進站比例已超過 30%。')}</p>
    {div_tl}
    <h3>{T('5.3 RaceProgress vs PitNextLap', '5.3 RaceProgress vs PitNextLap')}</h3>
    <p>{T('Pit stops concentrate in the middle of the race (40~60% progress), forming an inverted-U shape.',
          '進站集中在比賽中段（40~60% 進度），呈現倒 U 形分布。')}</p>
    {div_rp}
    <h3>{T('5.4 LapNumber vs PitNextLap', '5.4 LapNumber vs PitNextLap')}</h3>
    {div_ln}
    <h3>{T('5.5 Race vs PitNextLap', '5.5 Race vs PitNextLap')}</h3>
    <p>{T('Pit rates vary widely by circuit: Chinese GP 38.9% vs Mexico City GP 9.1%.',
          '不同賽道的進站率差異很大，中國 GP 38.9% vs 墨西哥 GP 9.1%。')}</p>
    {div_rc}
  </div>

  {H2('sec6', '6. Correlation analysis', '6. 相關性分析')}
  <div class="card">
    <h3>{T('6.1 Full correlation matrix', '6.1 完整相關係數矩陣')}</h3>
    {div_corr}
    <h3>{T('6.2 Correlation of each feature with PitNextLap', '6.2 各特徵與 PitNextLap 的相關性')}</h3>
    <p>{T('TyreLife, LapNumber, Stint and RaceProgress are the main positive features; Cumulative_Degradation is the main negative one.',
          'TyreLife、LapNumber、Stint、RaceProgress 為主要正相關特徵；Cumulative_Degradation 為主要負相關特徵。')}</p>
    {div_tcorr}
  </div>

  {H2('sec7', '7. Outliers & high-cardinality columns', '7. 異常值與高基數欄位')}
  <div class="card">
    <h3>{T('7.1 Extremes in LapTime / LapTime_Delta / Cumulative_Degradation', '7.1 LapTime / LapTime_Delta / Cumulative_Degradation 極端值')}</h3>
    <p>{T('A max lap time of 2507s is clearly an on-track incident (red flag, safety car).',
          '最大圈速 2507 秒，明顯是賽道事故（紅旗、安全車）造成的異常圈。')}</p>
    {div_box}
    <h3>{T('7.2 Top 10 largest LapTime values', '7.2 LapTime 前 10 大極端值')}</h3>
    <div class="scrollable">{top_lap_html}</div>
    <h3>{T('7.3 Driver sample-count distribution (high cardinality)', '7.3 Driver 樣本數分布（高基數）')}</h3>
    {div_drv}
  </div>

  {H2('sec8', '8. Key findings summary', '8. 重點觀察摘要')}
  <div class="card insights">
    <ul>{insights_html}</ul>
  </div>

  {H2('sec9', '9. Preprocessing recommendations (rationale + Python)', '9. 資料前處理建議（含理由 + Python 範例）')}
  <p>{T('The 12 recommendations below are sorted by priority; each gives <strong>evidence</strong>, <strong>why this works</strong>, and a <strong>Python example</strong>.',
        '以下 12 條建議按優先級排序，每條都附上 <strong>觀察依據</strong>、<strong>為什麼這樣做</strong>、<strong>Python 範例</strong>。')}</p>
  <div class="legend-row">
    <span class="legend-item"><span class="legend-dot" style="background:#e63946"></span>{T('Priority: High (affects score)', '優先級：高（影響成績）')}</span>
    <span class="legend-item"><span class="legend-dot" style="background:#f4a261"></span>{T('Priority: Medium (recommended)', '優先級：中（建議處理）')}</span>
    <span class="legend-item"><span class="legend-dot" style="background:#2a9d8f"></span>{T('Priority: Low (nice to have)', '優先級：低（加分項）')}</span>
  </div>
  {recs_html}

  {H2('sec10', '10. Full F1Preprocessor class (copy & reuse)', '10. 完整 F1Preprocessor 類別（可直接複製重用）')}
  <div class="card">
    <p>{T('The <code>F1Preprocessor</code> class below bundles all 12 recommendations from section 9 into one sklearn-style transformer with <code>fit / transform / fit_transform</code> and <code>make_groups()</code>. <strong>Every statistic is computed during <code>fit()</code></strong> and <code>transform()</code> only does lookups, so there is no train/test data leakage.',
          '下面這個 <code>F1Preprocessor</code> class 把第 9 節所有前處理建議整合成一個 sklearn-style 的 transformer，含 <code>fit / transform / fit_transform</code> 與 <code>make_groups()</code>。<strong>所有統計量都在 <code>fit()</code> 階段算好</strong>，<code>transform()</code> 只查表，因此不會發生 train/test data leakage。')}</p>
    <p>{T('Usage:', '使用流程：')}</p>
    <pre><code>from f1_preprocessor import F1Preprocessor
import pandas as pd, lightgbm as lgb

df = pd.read_csv('train.csv')
pre = F1Preprocessor(target='PitNextLap', drop_pre_season=True)
X, y = pre.fit_transform(df, return_y=True)

model = lgb.LGBMClassifier(scale_pos_weight=pre.scale_pos_weight_)
model.fit(X, y)</code></pre>
    <p>{T('Full source below.', '完整原始碼如下。')}
       <button class="copy-btn" data-label="" onclick="copyPreproc(this)"><span class="i18n" data-en="📋 Copy all code" data-zh="📋 複製整段程式碼">📋 Copy all code</span></button>
       {T('You can also open the file <code>f1_preprocessor.py</code> (saved to the S6E5 folder).',
          '也可以直接打開檔案 <code>f1_preprocessor.py</code>（已輸出到 S6E5 資料夾）。')}</p>
    <pre class="big-code"><code id="preproc-code">{preproc_code_span}</code></pre>
  </div>

  <footer>Generated with pandas + plotly · F1 PitNextLap EDA · {now_str}</footer>
</div>

<script>{JS}</script>
</body>
</html>
"""

with open(OUT, 'w', encoding='utf-8') as f:
    f.write(HTML)
print("Written:", OUT, "size: %.1f KB" % (os.path.getsize(OUT)/1024))
