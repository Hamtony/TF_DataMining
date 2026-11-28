"""Pruebas mínimas anti-leakage y de contrato. Uso: DATA_PATH=<csv> python -m pytest tests -q
(requiere data/raw/data.csv real, o un CSV con el mismo esquema)."""
import pandas as pd, pytest
from src import config as C
from src.data import build_xy, load_raw, split
from src.features import add_engineered, build_pipeline
from sklearn.linear_model import LogisticRegression

@pytest.fixture(scope="module")
def data():
    df = load_raw(); X, y = build_xy(df, binary=False); return df, X, y

def test_no_second_semester_nor_target(data):
    _, X, _ = data
    assert not [c for c in X.columns if "2nd sem" in c] and C.TARGET not in X.columns and X.shape[1] == 30

def test_split_disjoint_and_stratified(data):
    _, X, y = data; Xtr, Xte, ytr, yte = split(X, y)
    assert set(Xtr.index).isdisjoint(Xte.index) and len(Xtr) + len(Xte) == len(X)
    assert abs(ytr.value_counts(normalize=True) - yte.value_counts(normalize=True)).max() < 0.01

def test_engineered_features_are_row_wise(data):
    _, X, _ = data
    a = add_engineered(X.iloc[:50]); b = add_engineered(X).iloc[:50]
    pd.testing.assert_frame_equal(a[C.ENGINEERED], b[C.ENGINEERED])   # no depende de otras filas

def test_pipeline_handles_unseen_category(data):
    _, X, y = data; Xtr, Xte, ytr, _ = split(X, y)
    Xte = Xte.copy(); Xte.iloc[0, Xte.columns.get_loc("Course")] = 99999
    p = build_pipeline(LogisticRegression(max_iter=500)).fit(Xtr, (ytr == "Dropout").astype(int))
    assert p.predict_proba(Xte).shape[0] == len(Xte)
