import json

notebook_path = '/home/woshington/Projects/Doutorado/repo/pos-propose/models/01-double-fault-tsne.ipynb'

with open(notebook_path, 'r') as f:
    nb = json.load(f)

new_source = [
    "# --- teste ensemble customizado (efb1, swim-tiny, swim-small, eff-b7, densenet-121) ---\n",
    "custom_members = ['eff-b1', 'swin-tiny', 'swin-small', 'eff-b7', 'densenet-121']\n",
    "print(f'>>> customizado ({len(custom_members)} membros): {custom_members}')\n",
    "\n",
    "preds_by_tec, n_ties = build_ensembles(custom_members)\n",
    "print(f'    empates no voto majoritario: {n_ties}/{len(gts_test)} ' \n",
    "      f'({n_ties / len(gts_test):.1%}) resolvidos por confianca')\n",
    "\n",
    "rows_custom = []\n",
    "for tec in TECNICAS:\n",
    "    rows_custom.append(dict(modelo=f'custom::{tec}', tipo='ensemble', selecao='custom', tecnica=tec,\n",
    "                            n_membros=len(custom_members), val_qwk=np.nan,\n",
    "                            **evaluate(gts_test, preds_by_tec[tec])))\n",
    "\n",
    "perf_test_custom = pd.DataFrame(rows_custom).sort_values('qwk', ascending=False).reset_index(drop=True)\n",
    "\n",
    "print('\\n== Ensemble customizado no teste (ordenado por QWK) ==')\n",
    "display(perf_test_custom[['selecao', 'tecnica', 'n_membros', 'qwk', 'qwk_lo', 'qwk_hi',\n",
    "                          'accuracy', 'balanced_acc', 'macro_f1', 'mae']].round(4))"
]

new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": new_source
}

nb['cells'].append(new_cell)

with open(notebook_path, 'w') as f:
    json.dump(nb, f, indent=1)
