# Relatório analítico — `01-double-fault-tsne.ipynb`

Análise de diversidade *Double-Fault*, projeção t-SNE e seleção de comitês sobre os 25
*backbones* RGB de `pos-propose/models/`.

| Arquivo | Conteúdo |
|---|---|
| `relatorio-double-fault.pdf` | o relatório (19 páginas) |
| `relatorio-double-fault.tex` | fonte LaTeX |
| `build_report_assets.py` | gera `figuras/` e `stats.json` |
| `build_tables.py` | gera os fragmentos LaTeX em `tabelas/` |
| `stats.json` | números derivados (Spearman, teto do oráculo, melhor comitê, quedas val→teste) |

Nada aqui re-executa inferência: tudo é derivado dos artefatos que o *notebook* grava em
`../logs/` e `../cache/`. A única exceção é a Seção 14.1 do *notebook* (comitê geométrico por
*farthest-point sampling*), cujos resultados não são salvos em disco e são recomputados a
partir de `../cache/{val,test}_logits.npz` — o resultado fica em `../logs/df-test-custom.csv`.

## Regerar

```bash
python build_report_assets.py     # figuras + stats.json  (requer numpy/pandas/matplotlib/seaborn/sklearn/scipy)
python build_tables.py            # tabelas LaTeX
pdflatex relatorio-double-fault.tex && pdflatex relatorio-double-fault.tex
```
