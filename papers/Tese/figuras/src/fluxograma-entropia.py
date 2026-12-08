# -*- coding: utf-8 -*-
"""Gera o fluxograma da filtragem de ruido baseada em entropia (Secao 4.2.1 da tese).

Saidas: figuras/fluxograma-filtragem-entropia.pdf (vetorial, usado no LaTeX)
        figuras/fluxograma-filtragem-entropia.png (previa)

O fluxo reproduz o que esta implementado em:
  - code/tests/common/data-analysis.ipynb        (calculo da entropia e do difficulty_score)
  - pos-propose/experiments/optuna-eff-family.py (aplicacao do filtro no treino)
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

# paleta
AZUL_B, AZUL_F = '#2F5D8A', '#EAF1F8'
CINZA_B, CINZA_F = '#5A5A5A', '#EDEDED'
AMBAR_B, AMBAR_F = '#B07A16', '#FBF1DC'
VERDE_B, VERDE_F = '#2E6F4E', '#E6F2EA'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.2})

fig, ax = plt.subplots(figsize=(6.3, 9.0))
ax.set_xlim(0, 104)
ax.set_ylim(-9, 100)
ax.axis('off')

CX, W = 36.0, 58.0          # coluna principal
SX, SW = 88.0, 28.0         # coluna lateral (conjunto de teste)


def caixa(cx, cy, w, h, texto, ec, fc, estilo='round,pad=0.3,rounding_size=1.6',
          ls='-', fs=8.2, peso='normal'):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle=estilo, linewidth=1.1,
                                edgecolor=ec, facecolor=fc, linestyle=ls,
                                mutation_scale=1))
    ax.text(cx, cy, texto, ha='center', va='center', fontsize=fs,
            color='#1A1A1A', linespacing=1.45, fontweight=peso, zorder=3)
    return (cx, cy, w, h)


def losango(cx, cy, w, h, texto):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy),
                          (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, linewidth=1.1,
                         edgecolor=AMBAR_B, facecolor=AMBAR_F))
    ax.text(cx, cy, texto, ha='center', va='center', fontsize=8.2,
            color='#1A1A1A', linespacing=1.45, zorder=3)
    return (cx, cy, w, h)


def seta(p1, p2, rotulo=None, dx=0.0, dy=0.0, ha='left', estilo='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=11,
                                 linewidth=1.1, color='#3A3A3A',
                                 connectionstyle=estilo, shrinkA=0, shrinkB=0))
    if rotulo:
        mx, my = (p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy
        ax.text(mx, my, rotulo, fontsize=7.4, ha=ha, va='center',
                color='#3A3A3A', style='italic')


def baixo(a, b, rotulo=None, dx=1.0):
    """Seta vertical entre a base da caixa a e o topo da caixa b."""
    seta((a[0], a[1] - a[3] / 2), (b[0], b[1] + b[3] / 2), rotulo, dx=dx)


# ---------------------------------------------------------------- fluxo
b1 = caixa(CX, 94.4, W, 7.2,
           'Conjunto PANDA\n10.616 WSIs com rótulo ISUP (0–5)',
           CINZA_B, CINZA_F, estilo='round,pad=0.3,rounding_size=2.8', peso='bold')

b2 = caixa(CX, 86.0, W, 6.0,
           'Divisão estratificada do conjunto: 85% / 15%', AZUL_B, AZUL_F)

teste = caixa(SX, 86.0, SW, 8.5,
              'Conjunto de teste\n1.592 WSIs\n(preservado íntegro:\nnão sofre filtragem)',
              CINZA_B, '#FFFFFF', ls='--', fs=7.6)

b3 = caixa(CX, 76.6, W, 6.6,
           'Conjunto de treino: 9.024 WSIs\n(80% treino efetivo / 20% validação interna)',
           AZUL_B, AZUL_F)

b4 = caixa(CX, 66.6, W, 8.4,
           'Treinamento independente do comitê de modelos\n'
           r'$\mathcal{M}$ = {EfficientNet-B0, B1, B2, B3}' '\n'
           'BCE · 20 épocas · lr = 3 × 10⁻⁴ · early stopping (7)',
           AZUL_B, AZUL_F)

b5 = caixa(CX, 55.8, W, 8.6,
           'Inferência de cada modelo $m$ sobre as 9.024 amostras\n'
           r'$p^{(m)} = \sigma(z^{(m)}) \in (0,1)^{5}$' '\n'
           '(saídas ordinais cumulativas)',
           AZUL_B, AZUL_F)

# --- três estatísticas por amostra
sub_w, sub_h, sub_y = 17.5, 8.6, 44.2
xs = [CX - W / 2 + sub_w / 2, CX, CX + W / 2 - sub_w / 2]
s1 = caixa(xs[0], sub_y, sub_w, sub_h,
           'Entropia média\n' r'$\bar{H}_i = \frac{1}{|\mathcal{M}|}\sum_m H(p_i^{(m)})$',
           VERDE_B, VERDE_F, fs=7.2)
s2 = caixa(xs[1], sub_y, sub_w, sub_h,
           'Variância entre\nmodelos\n' r'$V_i = \mathrm{Var}_m(\hat{y}_i^{(m)})$',
           VERDE_B, VERDE_F, fs=7.2)
s3 = caixa(xs[2], sub_y, sub_w, sub_h,
           'Taxa de erro\n' r'$E_i = \frac{1}{|\mathcal{M}|}\sum_m \mathbb{1}[\hat{y}_i^{(m)} \neq y_i]$',
           VERDE_B, VERDE_F, fs=7.2)

b7 = caixa(CX, 34.6, W, 8.0,
           'Escore de dificuldade\n(atributos normalizados por min–max)\n'
           r'$d_i = 0{,}4\,\tilde{H}_i + 0{,}3\,\tilde{V}_i + 0{,}3\,\tilde{E}_i$',
           AZUL_B, AZUL_F)

b8 = caixa(CX, 24.6, W, 8.0,
           'Ordenação decrescente por $d_i$\ne corte no quantil 0,90\n'
           r'$\mathcal{H}$ = hard samples (10% do treino = 903 WSIs)',
           AZUL_B, AZUL_F)

d1 = losango(CX, 14.2, 34.0, 9.6,
             'Fração removida\n' r'$\rho \in \{0; 0{,}2; 0{,}5; 1{,}0\}$')

b10 = caixa(CX, 4.6, W, 7.0,
            r'Remover do treino as $\lfloor \rho \cdot |\mathcal{H}| \rfloor$ amostras de maior $d_i$' '\n'
            r'$\mathcal{D}^{\,filtrado}_{treino} = \mathcal{D}_{treino} \setminus \mathcal{H}_{\rho}$',
            AZUL_B, AZUL_F)

b11 = caixa(CX, -5.4, W, 6.6,
            'Conjunto de treino filtrado\n→ extração de patches (6×6) e treinamento final',
            CINZA_B, CINZA_F, estilo='round,pad=0.3,rounding_size=2.8', peso='bold')

# ---------------------------------------------------------------- setas
baixo(b1, b2)
baixo(b2, b3, rotulo='  85%')
baixo(b3, b4)
baixo(b4, b5)
baixo(b7, b8)
baixo(b8, d1)
baixo(b10, b11)

# ramo lateral do conjunto de teste
seta((b2[0] + W / 2, 86.0), (SX - SW / 2, 86.0), '15%', dy=1.8, ha='center')

# b5 -> tres estatisticas (barramento horizontal)
y_bus = 49.8
seta((CX, b5[1] - b5[3] / 2), (CX, y_bus))
ax.plot([xs[0], xs[2]], [y_bus, y_bus], color='#3A3A3A', linewidth=1.1, zorder=1)
for x in xs:
    seta((x, y_bus), (x, sub_y + sub_h / 2))
ax.text(66.5, y_bus + 0.4, 'para cada\namostra $i$',
        fontsize=7.4, ha='left', va='center', color='#3A3A3A', style='italic')

# tres estatisticas -> escore de dificuldade
y_bus2 = 39.4
for x in xs:
    ax.plot([x, x], [sub_y - sub_h / 2, y_bus2], color='#3A3A3A', linewidth=1.1, zorder=1)
ax.plot([xs[0], xs[2]], [y_bus2, y_bus2], color='#3A3A3A', linewidth=1.1, zorder=1)
seta((CX, y_bus2), (CX, b7[1] + b7[3] / 2))

# decisao -> remocao
seta((CX, d1[1] - d1[3] / 2), (CX, b10[1] + b10[3] / 2), r'  $\rho > 0$', dx=1.2)

# desvio: rho = 0 (cenario baseline, sem remocao)
x_by = 2.5
ax.plot([CX - d1[2] / 2, x_by], [d1[1], d1[1]], color='#3A3A3A', linewidth=1.1, zorder=1)
ax.plot([x_by, x_by], [d1[1], b11[1]], color='#3A3A3A', linewidth=1.1, zorder=1)
seta((x_by, b11[1]), (b11[0] - b11[2] / 2, b11[1]))
ax.text(CX - d1[2] / 2 - 1.0, d1[1] + 1.4, r'$\rho = 0$ (sem remoção)', fontsize=7.4,
        ha='right', va='bottom', color='#3A3A3A', style='italic')

fig.tight_layout(pad=0.2)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT_DIR, f'fluxograma-filtragem-entropia.{ext}'),
                dpi=300, bbox_inches='tight')
print('figuras geradas em', os.path.abspath(OUT_DIR))
