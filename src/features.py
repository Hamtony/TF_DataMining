"""Preprocesamiento reproducible: Pipeline + ColumnTransformer."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from . import config as C

_ENR = "Curricular units 1st sem (enrolled)"
_APP = "Curricular units 1st sem (approved)"
_EVA = "Curricular units 1st sem (evaluations)"
_NOE = "Curricular units 1st sem (without evaluations)"


def _safe_ratio(num, den):
    den = den.replace(0, np.nan)  # sin cursos matriculados -> indefinido (no 0), como en el TP1
    return num / den


def add_engineered(X: pd.DataFrame) -> pd.DataFrame:
    """Tasas del 1.er semestre. Operación fila a fila: no aprende nada de otras filas."""
    X = X.copy()
    X["approval_rate_1st"] = _safe_ratio(X[_APP], X[_ENR])
    X["evaluation_rate_1st"] = _safe_ratio(X[_EVA], X[_ENR])
    X["no_eval_rate_1st"] = _safe_ratio(X[_NOE], X[_ENR])
    return X


def build_preprocessor(engineered: bool = True) -> Pipeline:
    num_cols = C.NUMERIC + (C.ENGINEERED if engineered else [])
    nominal = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ct = ColumnTransformer(
        [
            ("nominal", nominal, C.NOMINAL),
            ("binary", SimpleImputer(strategy="most_frequent"), C.BINARY),
            ("ordinal", scaled, C.ORDINAL),
            ("numeric", scaled, num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    steps = []
    if engineered:
        steps.append(("engineer", FunctionTransformer(add_engineered, validate=False)))
    steps.append(("columns", ct))
    return Pipeline(steps)


def build_pipeline(estimator, engineered: bool = True) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(engineered)), ("model", estimator)])
