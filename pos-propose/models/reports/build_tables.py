"""Emite as tabelas LaTeX do relatorio a partir dos CSVs de `logs/`.

Gerar as tabelas por script (e nao a mao) evita erro de transcricao: todo numero do
relatorio vem direto do artefato produzido pelo notebook.
"""

import json
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(os.path.dirname(HERE), 'logs')
TAB = os.path.join(HERE, 'tabelas')
os.makedirs(TAB, exist_ok=True)

ESC = {'_': r'\_', '&': r'\&', '%': r'\%', '#': r'\#'}


def esc(s):
    s = str(s)
    for a, b in ESC.items():
        s = s.replace(a, b)
    return s


def num(v, d=4):
    if pd.isna(v):
        return '---'
    return f'{v:.{d}f}'.replace('.', ',')


def write(name, lines):
    path = os.path.join(TAB, name)
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('escrito:', os.path.relpath(path, HERE))


BEST_VAL = ['densenet-201', 'eff-b0', 'eff-b1-resize', 'eff-b2', 'eff-b6', 'eff-b7', 'resnet-101']
BEST_TEST = ['densenet-201', 'eff-b0', 'eff-b1', 'eff-b6', 'eff-b7', 'resnet-101',
             'resnet-18', 'swin-base']


# ------------------------------------------------------------------ 1. validacao individual
v = pd.read_csv(os.path.join(LOGS, 'df-val-individual.csv'))
lines = [r'\begin{tabular}{llrrrrrrrc}', r'\toprule',
         r'Modelo & Família & QWK & $\kappa_{lin}$ & Acur. & Acur.\ bal. & Acur.\ adj. & '
         r'F1 macro & MAE & Cl. \\', r'\midrule']
for _, r in v.iterrows():
    nome = esc(r['model'])
    if r['model'] in BEST_VAL:
        nome = r'\textbf{' + nome + r'}$^{\star}$'
    lines.append(' & '.join([
        nome, r['family'], num(r['qwk']), num(r['kappa_lin']), num(r['accuracy']),
        num(r['balanced_acc']), num(r['adjacent_acc']), num(r['macro_f1']),
        num(r['mae']), str(int(r['cluster']))]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('val-individual.tex', lines)


# ----------------------------------------------------------------------- 2. teste individual
t = pd.read_csv(os.path.join(LOGS, 'df-test-individual.csv'))
lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
         r'Modelo & QWK$_{val}$ & QWK$_{teste}$ & IC 95\% & Acur. & Acur.\ bal. & '
         r'F1 macro & MAE \\', r'\midrule']
for _, r in t.iterrows():
    nome = esc(r['modelo'])
    if r['modelo'] in BEST_TEST:
        nome = r'\textbf{' + nome + r'}$^{\star}$'
    lines.append(' & '.join([
        nome, num(r['val_qwk']), num(r['qwk']),
        f'[{num(r["qwk_lo"])}; {num(r["qwk_hi"])}]',
        num(r['accuracy']), num(r['balanced_acc']), num(r['macro_f1']),
        num(r['mae'])]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('test-individual.tex', lines)


# ------------------------------------------------------------------ 3. selecoes (validacao)
s = pd.read_csv(os.path.join(LOGS, 'df-val-selections.csv'))
CRIT = {
    'top_qwk': 'os $N$ melhores por QWK de validação',
    'df_greedy': 'guloso de Double-Fault mínimo',
    'cluster_best': 'melhor de cada \\emph{cluster} de redundância',
    'pareto': 'fronteira de Pareto (QWK $\\times$ $\\overline{DF}$)',
    'one_per_family': 'melhor de cada família arquitetural',
    'all': 'todos os \\emph{backbones} RGB',
}
with open(os.path.join(os.path.dirname(HERE), 'cache', 'selected_models.json')) as f:
    membros = json.load(f)['selections']
lines = [r'\begin{tabular}{llrrrrr}', r'\toprule',
         r'Seleção & Critério & $k$ & $\overline{\qwk}$ & $\qwk_{\min}$ & $\overline{DF}$ & Fam. \\',
         r'\midrule']
for _, r in s.iterrows():
    lines.append(' & '.join([
        r'\texttt{' + esc(r['selecao']) + '}', CRIT[r['selecao']], str(int(r['n'])),
        num(r['qwk_medio']), num(r['qwk_min']), num(r['df_medio']),
        str(int(r['familias']))]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('val-selecoes.tex', lines)

# membros de cada selecao
lines = [r'\begin{tabular}{lp{11.6cm}}', r'\toprule',
         r'Seleção & Membros \\', r'\midrule']
for tag in ['top_qwk', 'df_greedy', 'cluster_best', 'pareto', 'one_per_family']:
    lines.append(r'\texttt{' + esc(tag) + '} & ' +
                 ', '.join(esc(m) for m in membros[tag]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('val-selecoes-membros.tex', lines)


# --------------------------------------------------------------- 4. ensembles heuristicos
e = pd.read_csv(os.path.join(LOGS, 'df-test-ensembles.csv'))
lines = [r'\begin{longtable}{llrrrrrrr}', r'\toprule',
         r'Seleção & Técnica & $k$ & QWK & IC 95\% & Acur. & Acur.\ bal. & F1 macro & MAE \\',
         r'\midrule', r'\endfirsthead', r'\toprule',
         r'Seleção & Técnica & $k$ & QWK & IC 95\% & Acur. & Acur.\ bal. & F1 macro & MAE \\',
         r'\midrule', r'\endhead']
for _, r in e.iterrows():
    lines.append(' & '.join([
        r'\texttt{' + esc(r['selecao']) + '}', r'\texttt{' + esc(r['tecnica']) + '}',
        str(int(r['n_membros'])), num(r['qwk']),
        f'[{num(r["qwk_lo"])}; {num(r["qwk_hi"])}]', num(r['accuracy']),
        num(r['balanced_acc']), num(r['macro_f1']), num(r['mae'])]) + r' \\')
lines += [r'\bottomrule', r'\end{longtable}']
write('test-ensembles.tex', lines)


# ------------------------------------------------------- 5. mediana de QWK por tecnica
med = e.groupby('tecnica')['qwk'].agg(['median', 'max', 'min']).sort_values(
    'median', ascending=False)
lines = [r'\begin{tabular}{lrrr}', r'\toprule',
         r'Técnica & Mediana & Máximo & Mínimo \\', r'\midrule']
for tec, r in med.iterrows():
    lines.append(' & '.join([r'\texttt{' + esc(tec) + '}', num(r['median']),
                             num(r['max']), num(r['min'])]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('test-tecnicas.tex', lines)


# ------------------------------------------------------------- 6. busca x heuristicas (val)
c = pd.read_csv(os.path.join(LOGS, 'df-val-search-vs-heuristicas.csv'))
lines = [r'\begin{tabular}{lrrp{8.6cm}}', r'\toprule',
         r'Origem & $k$ & QWK$_{val}$ & Membros \\', r'\midrule']
for _, r in c.iterrows():
    membros_txt = ', '.join(esc(m.strip()) for m in r['membros'].split('+'))
    if len(membros_txt) > 220:
        membros_txt = membros_txt[:215].rsplit(',', 1)[0] + r', \dots'
    origem = esc(r['origem'])
    if r['val_qwk'] == c['val_qwk'].max():
        origem = r'\textbf{' + origem + '}'
    lines.append(' & '.join([origem, str(int(r['k'])), num(r['val_qwk']),
                             membros_txt]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('val-busca-vs-heuristicas.tex', lines)


# ------------------------------------------------- 7. melhores comites por k (validacao)
top = pd.read_csv(os.path.join(LOGS, 'df-val-search-top.csv'))
lines = [r'\begin{tabular}{rrrrrp{7.8cm}}', r'\toprule',
         r'$k$ & Rank & QWK$_{val}$ & Fam. & $\overline{DF}$ & Membros \\', r'\midrule']
for k in (5, 6, 7, 8):
    sub = top.query('k == @k and regra == "media"').head(3)
    for _, r in sub.iterrows():
        lines.append(' & '.join([
            str(int(r['k'])), str(int(r['rank'])), num(r['val_qwk']),
            str(int(r['n_familias'])), num(r['df_medio']),
            ', '.join(esc(m.strip()) for m in r['membros'].split('+'))]) + r' \\')
    if k != 8:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}']
write('val-busca-top.tex', lines)


# --------------------------------------------------------------- 8. finalistas no teste
fs = pd.read_csv(os.path.join(LOGS, 'df-test-search.csv'))
lines = [r'\begin{longtable}{llrrrrrrr}', r'\toprule',
         r'Comitê & Técnica & $k$ & QWK$_{val}$ & QWK$_{teste}$ & IC 95\% & Acur. & '
         r'F1 macro & MAE \\', r'\midrule', r'\endfirsthead', r'\toprule',
         r'Comitê & Técnica & $k$ & QWK$_{val}$ & QWK$_{teste}$ & IC 95\% & Acur. & '
         r'F1 macro & MAE \\', r'\midrule', r'\endhead']
for _, r in fs.iterrows():
    lines.append(' & '.join([
        r'\texttt{' + esc(r['selecao']) + '}', r'\texttt{' + esc(r['tecnica']) + '}',
        str(int(r['n_membros'])), num(r['val_qwk']), num(r['qwk']),
        f'[{num(r["qwk_lo"])}; {num(r["qwk_hi"])}]', num(r['accuracy']),
        num(r['macro_f1']), num(r['mae'])]) + r' \\')
lines += [r'\bottomrule', r'\end{longtable}']
write('test-busca.tex', lines)


# ------------------------------------------------------------- 9. comite geometrico (14.1)
cu = pd.read_csv(os.path.join(LOGS, 'df-test-custom.csv'))
lines = [r'\begin{tabular}{lrrrrr}', r'\toprule',
         r'Técnica & QWK & IC 95\% & Acur. & F1 macro & MAE \\', r'\midrule']
for _, r in cu.iterrows():
    lines.append(' & '.join([
        r'\texttt{' + esc(r['tecnica']) + '}', num(r['qwk']),
        f'[{num(r["qwk_lo"])}; {num(r["qwk_hi"])}]', num(r['accuracy']),
        num(r['macro_f1']), num(r['mae'])]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('test-custom.tex', lines)


# ------------------------------------------------------------------- 10. pares extremos
p = pd.read_csv(os.path.join(LOGS, 'df-val-pairs.csv'))
lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
         r'Modelo $i$ & Modelo $j$ & $DF_{ij}$ & $Q_{ij}$ & $Dis_{ij}$ & '
         r'$\qwk_{\min}$ \\', r'\midrule',
         r'\multicolumn{6}{l}{\emph{10 pares mais complementares (menor DF)}} \\',
         r'\midrule']
for _, r in p.head(10).iterrows():
    lines.append(' & '.join([esc(r['model_i']), esc(r['model_j']), num(r['double_fault']),
                             num(r['q_statistic']), num(r['disagreement']),
                             num(r['qwk_min'])]) + r' \\')
lines += [r'\midrule',
          r'\multicolumn{6}{l}{\emph{10 pares mais redundantes (maior DF)}} \\', r'\midrule']
for _, r in p.tail(10).iloc[::-1].iterrows():
    lines.append(' & '.join([esc(r['model_i']), esc(r['model_j']), num(r['double_fault']),
                             num(r['q_statistic']), num(r['disagreement']),
                             num(r['qwk_min'])]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('val-pares.tex', lines)

print('\nTodas as tabelas geradas.')
