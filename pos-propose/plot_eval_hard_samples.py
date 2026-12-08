"""Figura e tabela do estudo de remoção de hard samples a partir de eval_hard_samples.log.

O log é gerado por eval_hard_samples.py (EfficientNet-B0, BCE, 6 épocas, 5 repetições por
cenário, validação na dobra 3 sem filtragem). Uso:

    python plot_eval_hard_samples.py
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, 'eval_hard_samples.log')
OUT = os.path.join(HERE, '..', 'papers', 'Tese', 'figuras', 'filtragem-hard-samples.png')

N_TRAIN = 7210
N_HARD_TRAIN = 707
SCENARIOS = [0, 20, 50, 100]          # % das hard samples do treino removidas
REPEATS = 5

epochs = {}
for trial, ep, _, qwk in re.findall(r'\[Trial (\d+)\] Epoch (\d+)/6 \| Loss: ([\d.]+) \| Val QWK: ([\d.]+)',
                                    open(LOG).read()):
    epochs.setdefault(int(trial), {})[int(ep)] = float(qwk)

Q = {s: np.array([[epochs[i * REPEATS + r + 1][e] for e in range(1, 7)] for r in range(REPEATS)])
     for i, s in enumerate(SCENARIOS)}
best = {s: q.max(1) for s, q in Q.items()}

print(f'{"remoção":>8} {"removidas":>10} {"melhor época":>18} {"última época":>18} {"épocas 4-6":>18}')
for s in SCENARIOS:
    n = int(N_HARD_TRAIN * s / 100)
    cols = [best[s], Q[s][:, -1], Q[s][:, 3:].mean(1)]
    print(f'{s:>7}% {n:>5} ({n / N_TRAIN:.1%}) ' + ' '.join(f'{c.mean():.4f} ± {c.std(ddof=1):.4f}' for c in cols))
for s in SCENARIOS[1:]:
    p = stats.ttest_ind(best[s], best[0], equal_var=False).pvalue
    print(f'{s}% vs 0%: Δ = {best[s].mean() - best[0].mean():+.4f} (Welch p = {p:.3f})')
x = np.repeat([int(N_HARD_TRAIN * s / 100) for s in SCENARIOS], REPEATS)
rho, p = stats.spearmanr(x, np.concatenate([best[s] for s in SCENARIOS]))
print(f'Spearman (lâminas removidas × QWK): ρ = {rho:.2f}, p = {p:.3f}')

colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
labels = [f'{s}%\n({int(N_HARD_TRAIN * s / 100)} lâminas)' for s in SCENARIOS]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

ax = axes[0]
ax.boxplot([best[s] for s in SCENARIOS], widths=0.5, showmeans=True, showfliers=False, medianprops=dict(color='black'),
           meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=6))
rng = np.random.default_rng(0)
for i, s in enumerate(SCENARIOS):
    ax.scatter(i + 1 + rng.uniform(-0.08, 0.08, REPEATS), best[s], color=colors[i], zorder=3, s=28)
ax.axhline(best[0].mean(), color='gray', ls=':', lw=1)
ax.set_xticks(range(1, 5), labels)
ax.set_xlabel('fração das hard samples removida do treino')
ax.set_ylabel('κ quadrático de validação (melhor época)')
ax.text(0.5, -0.24, '(a) Distribuição das 5 repetições por cenário', transform=ax.transAxes, ha='center', fontsize=11)
ax.grid(axis='y', alpha=0.3)

ax = axes[1]
ep = np.arange(1, 7)
for i, s in enumerate(SCENARIOS):
    m, sd = Q[s].mean(0), Q[s].std(0, ddof=1)
    ax.plot(ep, m, marker='o', color=colors[i], label=f'{s}%')
    ax.fill_between(ep, m - sd, m + sd, color=colors[i], alpha=0.12)
ax.set_xlabel('época')
ax.set_ylabel('κ quadrático de validação')
ax.legend(title='remoção', loc='lower right')
ax.text(0.5, -0.24, '(b) Curva média de validação (± 1 desvio padrão)', transform=ax.transAxes, ha='center', fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches='tight')
print('Figura:', os.path.normpath(OUT))
