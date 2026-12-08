"""Gera as figuras e os numeros derivados do relatorio de 01-double-fault-tsne.ipynb.

Nao re-executa a inferencia: le os artefatos ja produzidos pelo notebook
(`logs/df-*.csv`, `cache/*.npz`, `cache/*.json`) e deriva o que faltava em disco
(correlacao diversidade x acuracia, teto do oraculo, comite geometrico da secao 14.1,
queda validacao -> teste). As figuras destacam explicitamente o melhor comite.

Uso:  python build_report_assets.py     (a partir de pos-propose/models/reports/)
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sns.set_theme(style='whitegrid', context='notebook')

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.dirname(HERE)
LOGS = os.path.join(MODELS, 'logs')
CACHE = os.path.join(MODELS, 'cache')
FIG = os.path.join(HERE, 'figuras')
os.makedirs(FIG, exist_ok=True)

SEED = 42
N_BOOTSTRAP = 1000

# --------------------------------------------------------------------------- dados
tsne = pd.read_csv(os.path.join(LOGS, 'df-val-tsne-models.csv'))
perf_val = pd.read_csv(os.path.join(LOGS, 'df-val-individual.csv'))
perf_test_ind = pd.read_csv(os.path.join(LOGS, 'df-test-individual.csv'))
perf_test_ens = pd.read_csv(os.path.join(LOGS, 'df-test-ensembles.csv'))
perf_test_search = pd.read_csv(os.path.join(LOGS, 'df-test-search.csv'))
comparacao_val = pd.read_csv(os.path.join(LOGS, 'df-val-search-vs-heuristicas.csv'))
freq = pd.read_csv(os.path.join(LOGS, 'df-val-search-frequency.csv'), index_col=0)
sel_summary = pd.read_csv(os.path.join(LOGS, 'df-val-selections.csv'))
DF_mat = pd.read_csv(os.path.join(LOGS, 'df-val-double-fault-matrix.csv'), index_col=0)

with open(os.path.join(CACHE, 'selected_models.json')) as f:
    SELECTED = json.load(f)
with open(os.path.join(CACHE, 'search_committees.json')) as f:
    SEARCH = json.load(f)

MODEL_NAMES = SELECTED['models']
SELECTIONS = SELECTED['selections']
M = len(MODEL_NAMES)
idx_of = {n: i for i, n in enumerate(MODEL_NAMES)}
val_qwk_of = SELECTED['val_qwk']

DF_sym = DF_mat.loc[MODEL_NAMES, MODEL_NAMES].to_numpy()
DF_sym = np.clip((DF_sym + DF_sym.T) / 2, 0, None)
np.fill_diagonal(DF_sym, 0.0)

fam_of = dict(zip(tsne['model'], tsne['family']))
family_palette = dict(zip(sorted(tsne['family'].unique()),
                          sns.color_palette('Set2', tsne['family'].nunique())))

# logits em cache -> probabilidades (mesma decodificacao ordinal do notebook)
def _load(npz):
    z = np.load(npz, allow_pickle=True)
    proba = {k.split('/', 1)[1]: 1.0 / (1.0 + np.exp(-z[k]))
             for k in z.files if k.startswith('logits/')}
    return proba, z['gts'], [str(i) for i in z['image_ids']]


proba_val, gts_val, _ = _load(os.path.join(CACHE, 'val_logits.npz'))
proba_test, gts_test, test_ids = _load(os.path.join(CACHE, 'test_logits.npz'))
proba_val = {n: proba_val[n] for n in MODEL_NAMES}
proba_test = {n: proba_test[n] for n in MODEL_NAMES}


def decode_proba(p):
    return (np.asarray(p) > 0.5).sum(axis=1)


pred_val = {n: decode_proba(proba_val[n]) for n in MODEL_NAMES}
pred_test = {n: decode_proba(proba_test[n]) for n in MODEL_NAMES}

OUT = {}   # numeros derivados, exportados para stats.json

# ------------------------------------------------------ metricas (identicas ao notebook)
_IDX_6 = np.arange(6)
_DIST_6 = np.abs(_IDX_6[:, None] - _IDX_6[None, :]).astype(float)
_W_QUAD = _DIST_6 ** 2 / 25.0
_KEYS = ('qwk', 'accuracy', 'balanced_acc', 'adjacent_acc', 'macro_f1', 'mae')


def _cm_metrics(C):
    C = C.astype(float)
    n = C.sum()
    if n == 0:
        return {k: 0.0 for k in _KEYS}
    true_n, pred_n = C.sum(axis=1), C.sum(axis=0)
    E = np.outer(true_n, pred_n) / n
    den = (_W_QUAD * E).sum()
    recall = np.where(true_n > 0, np.diag(C) / np.maximum(true_n, 1), np.nan)
    present = (true_n > 0) | (pred_n > 0)
    f1 = np.where(true_n + pred_n > 0, 2 * np.diag(C) / np.maximum(true_n + pred_n, 1), 0.0)
    return dict(
        qwk=1.0 - (_W_QUAD * C).sum() / den if den > 0 else 0.0,
        accuracy=float(np.trace(C) / n),
        balanced_acc=float(np.nanmean(recall)) if np.any(true_n > 0) else 0.0,
        adjacent_acc=float(C[_DIST_6 <= 1].sum() / n),
        macro_f1=float(f1[present].mean()) if present.any() else 0.0,
        mae=float((_DIST_6 * C).sum() / n),
    )


def evaluate(gts, preds, n_boot=N_BOOTSTRAP, seed=SEED):
    gts, preds = np.asarray(gts), np.asarray(preds)
    cells = gts * 6 + preds
    point = _cm_metrics(np.bincount(cells, minlength=36).reshape(6, 6))
    rng = np.random.default_rng(seed)
    n = len(gts)
    draws = {k: [] for k in _KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(gts[idx])) < 2:
            continue
        C = np.bincount(cells[idx], minlength=36).reshape(6, 6)
        for k, v in _cm_metrics(C).items():
            draws[k].append(v)
    row = {}
    for k, v in point.items():
        arr = np.asarray(draws[k], dtype=float)
        row[k] = v
        row[f'{k}_std'] = float(arr.std())
        row[f'{k}_lo'] = float(np.percentile(arr, 2.5))
        row[f'{k}_hi'] = float(np.percentile(arr, 97.5))
    return row


def confidence_of(proba):
    return np.maximum(proba, 1.0 - proba).mean(axis=1)


def voto_majoritario(PRED, CONF):
    Mm, Nn = PRED.shape
    out = np.empty(Nn, dtype=int)
    n_ties = 0
    for i in range(Nn):
        votes = PRED[:, i]
        counts = np.bincount(votes, minlength=6)
        top = np.flatnonzero(counts == counts.max())
        if len(top) == 1:
            out[i] = int(top[0])
        else:
            n_ties += 1
            tied = np.isin(votes, top)
            out[i] = int(votes[tied][np.argmax(CONF[tied, i])])
    return out, n_ties


TECNICAS = ['voto_majoritario', 'media', 'media_ponderada', 'max',
            'mediana', 'stacking_lr', 'boosting']


def build_ensembles(members):
    P_test = np.stack([proba_test[m] for m in members])
    PRED_T = np.stack([pred_test[m] for m in members])
    CONF_T = np.stack([confidence_of(proba_test[m]) for m in members])
    qwks = np.array([val_qwk_of[m] for m in members], dtype=float)
    w = qwks / qwks.sum()

    out = {}
    votes, n_ties = voto_majoritario(PRED_T, CONF_T)
    out['voto_majoritario'] = votes
    out['media'] = decode_proba(P_test.mean(axis=0))
    out['media_ponderada'] = decode_proba(np.tensordot(w, P_test, axes=(0, 0)))
    out['max'] = decode_proba(P_test.max(axis=0))
    out['mediana'] = decode_proba(np.median(P_test, axis=0))

    X_val = np.hstack([proba_val[m] for m in members])
    X_test = np.hstack([proba_test[m] for m in members])
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    lr.fit(X_val, gts_val)
    out['stacking_lr'] = lr.predict(X_test).astype(int)
    gb = GradientBoostingClassifier(random_state=SEED, n_estimators=200,
                                    max_depth=3, learning_rate=0.1)
    gb.fit(X_val, gts_val)
    out['boosting'] = gb.predict(X_test).astype(int)
    return out, n_ties


# ------------------------------------------------------------------ 1. numeros derivados
rho_dq, p_dq = spearmanr(tsne['mean_df'], tsne['qwk'])
OUT['spearman_df_qwk'] = float(rho_dq)
OUT['spearman_df_qwk_p'] = float(p_dq)

wrong = np.stack([(pred_val[n] != gts_val) for n in MODEL_NAMES]).astype(int)
n_errors = wrong.sum(axis=0)
N = len(gts_val)
OUT['n_val'] = int(N)
OUT['n_test'] = int(len(gts_test))
OUT['unanimous_wrong'] = int((n_errors == M).sum())
OUT['unanimous_right'] = int((n_errors == 0).sum())
OUT['disputadas'] = int(N - OUT['unanimous_wrong'] - OUT['unanimous_right'])
OUT['oracle_acc'] = float(np.mean(n_errors < M))
OUT['best_ind_val_acc'] = float(perf_val['accuracy'].max())

# taxa de erro por grau ISUP na validacao (para o texto)
err_by_grade = pd.DataFrame({'isup': gts_val, 'frac': n_errors / M}) \
    .groupby('isup')['frac'].mean()
OUT['err_rate_by_grade'] = {int(k): float(v) for k, v in err_by_grade.items()}

# queda val -> teste dos finalistas da busca, na regra que os elegeu
same = perf_test_search[perf_test_search['val_qwk'].notna()].copy()
same = same[same.apply(lambda r: r['tecnica'] in str(r['selecao']), axis=1)
            | same['selecao'].isin(['busca_k6', 'busca_k7'])]
elegeu = perf_test_search[perf_test_search['val_qwk'].notna()]
OUT['queda_val_teste_media'] = float((elegeu['qwk'] - elegeu['val_qwk']).mean())

best_ind = perf_test_ind.iloc[0]
best_ens = perf_test_ens.iloc[0]
best_search = perf_test_search.iloc[0]
OUT['best_ind'] = dict(modelo=best_ind['modelo'], qwk=float(best_ind['qwk']),
                       lo=float(best_ind['qwk_lo']), hi=float(best_ind['qwk_hi']))
OUT['best_ens_heur'] = dict(modelo=best_ens['modelo'], qwk=float(best_ens['qwk']),
                            lo=float(best_ens['qwk_lo']), hi=float(best_ens['qwk_hi']))
OUT['best_search'] = dict(modelo=best_search['modelo'], qwk=float(best_search['qwk']),
                          lo=float(best_search['qwk_lo']), hi=float(best_search['qwk_hi']))

# ------------------------------------- 2. comite geometrico da secao 14.1 (nao salvo em disco)
K_CUSTOM = 5
XY = tsne.set_index('model').loc[MODEL_NAMES, ['x', 'y']].to_numpy()
D2 = np.linalg.norm(XY[:, None, :] - XY[None, :, :], axis=-1)
i0, j0 = np.unravel_index(np.argmax(D2), D2.shape)
sel_idx = [int(i0), int(j0)]
while len(sel_idx) < K_CUSTOM:
    rest = [i for i in range(M) if i not in sel_idx]
    sel_idx.append(max(rest, key=lambda i: D2[i, sel_idx].min()))
custom_members = [MODEL_NAMES[i] for i in sel_idx]
_off = DF_sym[np.ix_(sel_idx, sel_idx)][np.triu_indices(K_CUSTOM, 1)]
OUT['custom'] = dict(members=custom_members, df_medio=float(_off.mean()),
                     qwk_medio=float(np.mean([val_qwk_of[m] for m in custom_members])))

print('Comite geometrico (secao 14.1):', custom_members)
preds_custom, n_ties_custom = build_ensembles(custom_members)
OUT['custom']['n_ties'] = int(n_ties_custom)
rows_custom = [dict(selecao='custom', tecnica=tec, n_membros=K_CUSTOM,
                    **evaluate(gts_test, preds_custom[tec])) for tec in TECNICAS]
perf_test_custom = pd.DataFrame(rows_custom).sort_values('qwk', ascending=False) \
    .reset_index(drop=True)
perf_test_custom.to_csv(os.path.join(LOGS, 'df-test-custom.csv'), index=False)
print(perf_test_custom[['tecnica', 'qwk', 'qwk_lo', 'qwk_hi']].round(4).to_string(index=False))

# ------------------------------------------------------------------ 3. o "melhor comite"
# Melhor na validacao (vencedor da busca exaustiva) e melhor no teste.
BEST_VAL_TAG = 'busca_k7'
BEST_VAL = SEARCH['best']['k7_media+media_ponderada']['members']
BEST_VAL_QWK = float(comparacao_val.query('origem == "busca exaustiva k=7"')['val_qwk'].iloc[0])

BEST_TEST_TAG = 'busca_k8_media'
BEST_TEST = SEARCH['best']['k8_media']['members']
_bt = perf_test_search.query('selecao == @BEST_TEST_TAG').sort_values('qwk', ascending=False).iloc[0]
OUT['best_val_committee'] = dict(tag=BEST_VAL_TAG, members=BEST_VAL, val_qwk=BEST_VAL_QWK)
OUT['best_test_committee'] = dict(tag=BEST_TEST_TAG, members=BEST_TEST,
                                  tecnica=_bt['tecnica'], qwk=float(_bt['qwk']),
                                  lo=float(_bt['qwk_lo']), hi=float(_bt['qwk_hi']))

# ==========================================================================  FIGURA 1
# t-SNE do espaco de modelos com o melhor comite destacado.
fig, axes = plt.subplots(1, 2, figsize=(17, 7.6))

for ax, members, titulo, cor in [
    (axes[0], BEST_VAL,
     f'Melhor comite na VALIDACAO — busca exaustiva $k=7$\n(QWK$_{{val}}$ = {BEST_VAL_QWK:.4f}, regra media)',
     '#C44E52'),
    (axes[1], BEST_TEST,
     f'Melhor comite no TESTE — busca $k=8$ + {_bt["tecnica"]}\n'
     f'(QWK$_{{teste}}$ = {_bt["qwk"]:.4f} [{_bt["qwk_lo"]:.4f}--{_bt["qwk_hi"]:.4f}])',
     '#55A868'),
]:
    sel = tsne['model'].isin(members)
    sns.scatterplot(data=tsne, x='x', y='y', hue='family', size='qwk',
                    sizes=(40, 300), palette=family_palette, ax=ax,
                    alpha=.85, edgecolor='none', legend=(ax is axes[0]))
    ax.scatter(tsne.loc[sel, 'x'], tsne.loc[sel, 'y'],
               s=430, facecolors='none', edgecolors=cor, linewidths=2.6, zorder=5,
               label=f'membros do comite ({len(members)})')
    for _, r in tsne.iterrows():
        ax.annotate(r['model'], (r['x'], r['y']), fontsize=6.5,
                    xytext=(4, 4), textcoords='offset points',
                    alpha=(1.0 if r['model'] in members else .55),
                    fontweight=('bold' if r['model'] in members else 'normal'))
    ax.set_title(titulo, fontsize=11)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')

h, l = axes[0].get_legend_handles_labels()
axes[0].legend(h, l, fontsize=7, ncol=2, loc='lower left')
axes[1].legend(fontsize=8, loc='lower left')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'tsne-melhor-comite.png'), dpi=200, bbox_inches='tight')
plt.close()

# ==========================================================================  FIGURA 2
# Diversidade x acuracia com o melhor comite marcado + fronteira de Pareto.
scatter = tsne.copy()
pareto = []
for _, r in scatter.iterrows():
    dominated = ((scatter['qwk'] >= r['qwk']) & (scatter['mean_df'] <= r['mean_df']) &
                 ((scatter['qwk'] > r['qwk']) | (scatter['mean_df'] < r['mean_df']))).any()
    if not dominated:
        pareto.append(r['model'])
scatter['pareto'] = scatter['model'].isin(pareto)
OUT['pareto'] = pareto

fig, ax = plt.subplots(figsize=(11.5, 8))
sns.scatterplot(data=scatter, x='mean_df', y='qwk', hue='family', s=120,
                palette=family_palette, ax=ax, alpha=.9)
front = scatter[scatter['pareto']].sort_values('mean_df')
ax.plot(front['mean_df'], front['qwk'], 'k--', lw=1.1, alpha=.55, label='fronteira de Pareto')

sel = scatter['model'].isin(BEST_VAL)
ax.scatter(scatter.loc[sel, 'mean_df'], scatter.loc[sel, 'qwk'], s=420,
           facecolors='none', edgecolors='#C44E52', linewidths=2.4, zorder=5,
           label=f'melhor comite (validacao, $k=7$)')
for _, r in scatter.iterrows():
    ax.annotate(r['model'], (r['mean_df'], r['qwk']), fontsize=6.5,
                xytext=(5, 3), textcoords='offset points',
                fontweight=('bold' if r['model'] in BEST_VAL else 'normal'),
                alpha=(1.0 if r['model'] in BEST_VAL else .7))
ax.set_xlabel('Double-Fault medio contra os demais modelos  (menor = mais complementar)')
ax.set_ylabel('QWK de validacao')
ax.set_title(f'Diversidade $\\times$ acuracia na validacao\n'
             f'Spearman($\\overline{{DF}}$, QWK) = {rho_dq:+.3f} '
             f'(p = {p_dq:.1e}) — sem trade-off entre as duas', fontsize=11)
ax.legend(fontsize=8, ncol=2, loc='lower left')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'diversidade-vs-acuracia.png'), dpi=200, bbox_inches='tight')
plt.close()

# ==========================================================================  FIGURA 3
# Validacao: QWK individual por modelo, com os membros do melhor comite realcados.
fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={'width_ratios': [1.35, 1]})

pv = perf_val.sort_values('qwk')
cores = ['#C44E52' if m in BEST_VAL else '#4C72B0' for m in pv['model']]
axes[0].barh(range(len(pv)), pv['qwk'], color=cores, alpha=.88)
axes[0].set_yticks(range(len(pv)))
axes[0].set_yticklabels(pv['model'], fontsize=8)
axes[0].set_xlim(pv['qwk'].min() - 0.02, pv['qwk'].max() + 0.01)
axes[0].axvline(pv['qwk'].max(), color='0.35', ls=':', lw=1,
                label=f'melhor individual ({pv["qwk"].max():.4f})')
axes[0].set_xlabel('QWK de validacao')
axes[0].set_title('Desempenho individual na validacao (fold 3, $n$ = %d)' % N, fontsize=11)
axes[0].legend(handles=[Patch(color='#C44E52', label='membro do melhor comite'),
                        Patch(color='#4C72B0', label='demais modelos')],
               fontsize=8, loc='lower right')

order = perf_val.groupby('family')['qwk'].median().sort_values(ascending=False).index
sns.boxplot(data=perf_val, y='family', x='qwk', order=order, ax=axes[1],
            hue='family', palette=family_palette, width=.6, fliersize=3, legend=False)
sns.stripplot(data=perf_val, y='family', x='qwk', order=order, ax=axes[1],
              color='0.25', size=5, alpha=.8)
axes[1].set_title('QWK de validacao por familia', fontsize=11)
axes[1].set_xlabel('QWK de validacao')
axes[1].set_ylabel('')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'validacao-individual.png'), dpi=200, bbox_inches='tight')
plt.close()

# ==========================================================================  FIGURA 4
# Teste: individuais x ensembles, com IC 95%; o melhor comite destacado.
fig, axes = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={'width_ratios': [1.2, 1]})

ind = perf_test_ind.head(10)[['modelo', 'qwk', 'qwk_lo', 'qwk_hi']].copy()
ind['tipo'] = 'individual'
heur = perf_test_ens.head(8)[['modelo', 'qwk', 'qwk_lo', 'qwk_hi']].copy()
heur['tipo'] = 'ensemble (heuristica)'
srch = perf_test_search.head(8)[['modelo', 'qwk', 'qwk_lo', 'qwk_hi']].copy()
srch['tipo'] = 'ensemble (busca exaustiva)'
show = pd.concat([ind, heur, srch], ignore_index=True).sort_values('qwk').reset_index(drop=True)

cor_tipo = {'individual': '#4C72B0', 'ensemble (heuristica)': '#DD8452',
            'ensemble (busca exaustiva)': '#55A868'}
axes[0].barh(range(len(show)), show['qwk'], color=[cor_tipo[t] for t in show['tipo']],
             alpha=.88, xerr=[show['qwk'] - show['qwk_lo'], show['qwk_hi'] - show['qwk']],
             error_kw=dict(ecolor='0.3', capsize=2, lw=.8))
axes[0].set_yticks(range(len(show)))
axes[0].set_yticklabels(show['modelo'], fontsize=7.5)
axes[0].set_xlim(show['qwk_lo'].min() - .008, show['qwk_hi'].max() + .008)
axes[0].axvline(best_ind['qwk'], color='#4C72B0', ls='--', lw=1.2,
                label=f'melhor individual ({best_ind["qwk"]:.4f})')
axes[0].set_xlabel('QWK de teste (IC 95% por bootstrap)')
axes[0].set_title('Teste: melhores individuais e melhores ensembles', fontsize=11)
axes[0].legend(handles=[Patch(color=c, label=t) for t, c in cor_tipo.items()],
               fontsize=8, loc='lower right')

pivot = perf_test_ens.pivot_table(index='selecao', columns='tecnica', values='qwk')
pivot = pivot.reindex(columns=[t for t in TECNICAS if t in pivot.columns])
pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
sns.heatmap(pivot, annot=True, fmt='.4f', cmap='viridis', ax=axes[1],
            annot_kws={'size': 7}, cbar_kws={'label': 'QWK de teste'})
axes[1].set_title('QWK de teste: selecao de membros $\\times$ tecnica', fontsize=11)
axes[1].set_xlabel('')
axes[1].set_ylabel('')
plt.setp(axes[1].get_xticklabels(), rotation=40, ha='right', fontsize=8)
plt.setp(axes[1].get_yticklabels(), rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'teste-individual-vs-ensemble.png'), dpi=200, bbox_inches='tight')
plt.close()

# ==========================================================================  FIGURA 5
# Busca exaustiva: onde cai o melhor comite e quem sao os modelos recorrentes.
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={'width_ratios': [1, 1.15]})

comp = comparacao_val.copy()
comp['curto'] = comp['origem']
comp = comp.sort_values('val_qwk')
cores = ['#C44E52' if o.startswith('busca') else
         ('#4C72B0' if o.startswith('melhor') else '#DD8452') for o in comp['origem']]
axes[0].barh(range(len(comp)), comp['val_qwk'], color=cores, alpha=.88)
axes[0].set_yticks(range(len(comp)))
axes[0].set_yticklabels([f'{o}  (k={k})' for o, k in zip(comp['origem'], comp['k'])], fontsize=8.5)
axes[0].set_xlim(comp['val_qwk'].min() - 0.005, comp['val_qwk'].max() + 0.003)
axes[0].axvline(comp['val_qwk'].max(), color='#C44E52', ls='--', lw=1.2,
                label=f'melhor comite ({comp["val_qwk"].max():.4f})')
axes[0].set_xlabel('QWK de validacao (regra media)')
axes[0].set_title('Validacao: busca exaustiva $\\times$ heuristicas de selecao', fontsize=11)
axes[0].legend(handles=[Patch(color='#C44E52', label='busca exaustiva'),
                        Patch(color='#DD8452', label='heuristica de diversidade'),
                        Patch(color='#4C72B0', label='melhor modelo individual')],
               fontsize=8, loc='lower right')

ks = [c for c in freq.columns if c != 'media']
sns.heatmap(freq[ks], annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1,
            cbar_kws={'label': 'fracao dos 100 melhores comites'}, ax=axes[1],
            annot_kws={'size': 7.5})
axes[1].set_title('Frequencia de cada modelo nos 100 melhores comites de cada $k$', fontsize=11)
axes[1].set_xlabel('$k$ (tamanho do comite)')
axes[1].set_ylabel('')
plt.setp(axes[1].get_yticklabels(), rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'busca-exaustiva.png'), dpi=200, bbox_inches='tight')
plt.close()

# nucleo estavel
nucleo = freq[(freq[ks] >= 0.5).all(axis=1)]
OUT['nucleo_estavel'] = list(nucleo.index)

# ==========================================================================  FIGURA 6
# Val -> teste: o ganho de validacao sobrevive? Grafico de haltere (val -> teste) por comite.
# Um scatter val x teste nao funciona aqui: todos os comites eleitos tem praticamente o mesmo
# QWK de validacao (~0,921), entao os pontos colapsam numa coluna. O haltere mostra a queda.
dumb = []
for _, r in elegeu.iterrows():
    dumb.append(dict(rotulo=f'{r["selecao"]} / {r["tecnica"]}', origem='busca exaustiva',
                     val=float(r['val_qwk']), teste=float(r['qwk']),
                     lo=float(r['qwk_lo']), hi=float(r['qwk_hi'])))
heur_val = {r['origem'].replace('heuristica: ', ''): r['val_qwk']
            for _, r in comparacao_val.iterrows() if r['origem'].startswith('heuristica')}
for tag, vq in heur_val.items():
    for tec in ('media', 'media_ponderada'):
        row = perf_test_ens.query('selecao == @tag and tecnica == @tec')
        if len(row):
            row = row.iloc[0]
            dumb.append(dict(rotulo=f'{tag} / {tec}', origem='heuristica',
                             val=float(vq), teste=float(row['qwk']),
                             lo=float(row['qwk_lo']), hi=float(row['qwk_hi'])))
dumb = pd.DataFrame(dumb).sort_values('teste').reset_index(drop=True)
OUT['queda_val_teste_heuristicas'] = float(
    (dumb.query('origem == "heuristica"')['teste']
     - dumb.query('origem == "heuristica"')['val']).mean())

fig, ax = plt.subplots(figsize=(11, 0.34 * len(dumb) + 2.4))
y = np.arange(len(dumb))
for i, r in dumb.iterrows():
    ax.plot([r['val'], r['teste']], [i, i], color='0.65', lw=1.6, zorder=1)
cor_or = {'busca exaustiva': '#C44E52', 'heuristica': '#DD8452'}
ax.scatter(dumb['val'], y, s=70, marker='o', color='#4C72B0', zorder=3,
           label='QWK de validacao (regra que elegeu o comite)')
ax.errorbar(dumb['teste'], y, xerr=[dumb['teste'] - dumb['lo'], dumb['hi'] - dumb['teste']],
            fmt='D', ms=6, ecolor='0.55', elinewidth=.9, capsize=2, zorder=3,
            color='#C44E52', ls='none', label='QWK de teste (IC 95%)')
ax.axvline(best_ind['qwk'], color='0.25', ls=':', lw=1.4,
           label=f'melhor individual no teste ({best_ind["qwk"]:.4f})')
ax.set_yticks(y)
ax.set_yticklabels([f'{r["rotulo"]}' for _, r in dumb.iterrows()], fontsize=8)
for i, r in dumb.iterrows():
    ax.annotate(f'{r["teste"] - r["val"]:+.4f}', (min(r['lo'], r['val']), i),
                xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
                fontsize=7, color='#8B2E33')
ax.set_ylim(-0.8, len(dumb) - 0.2)
ax.set_xlabel('QWK')
ax.set_title(f'Queda validacao $\\to$ teste por comite\n'
             f'busca exaustiva: {OUT["queda_val_teste_media"]:+.4f} em media;  '
             f'heuristicas: {OUT["queda_val_teste_heuristicas"]:+.4f}', fontsize=11)
ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(0.0, -0.045), ncol=3,
          frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'val-vs-teste.png'), dpi=200, bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------------------- export
with open(os.path.join(HERE, 'stats.json'), 'w') as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)

print('\n== numeros derivados ==')
for k, v in OUT.items():
    print(f'  {k}: {v}')
print(f'\nFiguras em {FIG}')
