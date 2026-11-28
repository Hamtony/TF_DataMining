"""Carga, regla temporal anti-leakage y partición train/test."""
import pandas as pd
from sklearn.model_selection import train_test_split
from . import config as C


def load_raw(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or C.DATA_PATH, sep=";")
    df.columns = df.columns.str.strip()
    return df


def build_xy(df: pd.DataFrame, binary: bool = True):
    """X con 30 predictores (sin 2.º semestre ni Target). y binaria o multiclase."""
    second = [c for c in df.columns if c.startswith("Curricular units 2nd sem")]
    X = df.drop(columns=[C.TARGET, *second])[C.BASE_FEATURES].copy()
    y = df[C.TARGET].copy()
    if binary:
        y = (y == C.POSITIVE).astype(int).rename("is_dropout")
    return X, y


def split(X, y_multi, test_size=C.TEST_SIZE, seed=C.SEED):
    """Partición estratificada por el Target MULTICLASE (misma que el TP1)."""
    return train_test_split(X, y_multi, test_size=test_size, random_state=seed, stratify=y_multi)
