"""Descarga el dataset UCI-697 y lo guarda en data/raw/data.csv (separador ';', igual que el TP1).
Requiere red:  python -m src.download_data
Alternativa manual: descargar el ZIP desde https://archive.ics.uci.edu/dataset/697 y copiar data.csv a data/raw/."""
from ucimlrepo import fetch_ucirepo
from . import config as C

d = fetch_ucirepo(id=697)
df = d.data.features.copy()
df.columns = df.columns.str.strip()
df[C.TARGET] = d.data.targets.iloc[:, 0].values
C.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(C.DATA_PATH, sep=";", index=False)
print("Guardado:", C.DATA_PATH, df.shape)
