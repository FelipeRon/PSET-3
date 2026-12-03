from pathlib import Path
import nbformat as nb
cells = {
    '01_eda.ipynb': ('Falla por tipo de producto en la OBT', 'from src.auditoria_features import run\nimport pandas as pd\nauditoria = run()\nprint(auditoria["source"], auditoria["query_id"])\ndisplay(pd.read_csv("docs/eda_falla_por_tipo.csv"), pd.read_csv("docs/eda_cuantiles_por_clase.csv"))'),
    '02_features.ipynb': ('Contrato de variables en inferencia', 'from src.auditoria_features import contract\nimport pandas as pd\nvalidacion = contract()\ndisplay(pd.DataFrame(validacion.pop("inputs")))\ndisplay(validacion)'),
    '03_baseline_candidatos.ipynb': ('Evaluaciones adicionales de modelos preentrenados', 'import json\nfrom pathlib import Path\nfor name in ("tabpfn.json", "llm.json"):\n    path = Path("docs") / name\n    if path.is_file():\n        display(json.loads(path.read_text(encoding="utf-8")))'),
}
for name, (title, source) in cells.items():
    path = Path('notebooks') / name
    notebook = nb.read(path, as_version=4)
    marker = "## " + title
    if not any(cell.source == marker for cell in notebook.cells):
        notebook.cells.extend([nb.v4.new_markdown_cell(marker),nb.v4.new_code_cell(source)])
        nb.write(notebook,path)
