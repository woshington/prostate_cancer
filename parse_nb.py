import json

with open('/home/woshington/Projects/Doutorado/repo/pos-propose/models/01-double-fault-tsne.ipynb') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        if 'ensemble' in source.lower() or 'run_ensemble' in source.lower() or 'selecoes' in source.lower() or 'selecoes =' in source.lower():
            print(f"--- CELL {i} ---")
            print(source)
            print("-----------------")
