"""Inferencia fuera del notebook: carga el artefacto y puntúa estudiantes."""
import joblib, pandas as pd
from . import config as C

_ART = None


def load_artifact(path=None):
    global _ART
    if _ART is None or path:
        _ART = joblib.load(path or C.MODELS_DIR / "model.joblib")
    return _ART


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in C.BASE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    return df[C.BASE_FEATURES].copy()


def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    art = load_artifact(); X = validate(df)
    p = art["pipeline"].predict_proba(X)[:, 1]; thr = art["threshold"]
    band = pd.cut(p, [-1, thr / 2, thr, 2], labels=["Bajo", "Medio", "Alto"])
    return pd.DataFrame({"proba_dropout": p, "alerta": (p >= thr).astype(int), "nivel_riesgo": band}, index=df.index)


def local_explain(row: dict, defaults: dict, top: int = 6) -> pd.DataFrame:
    """Explicación local por sustitución (what-if): cuánto cambia P(Dropout) si cada variable
    se reemplaza por su valor típico (moda/mediana de entrenamiento). Es una explicación
    *asociativa del modelo*, no causal. Se evalúa una variable a la vez."""
    art = load_artifact()
    base_df = pd.DataFrame([{c: row.get(c, defaults[c]) for c in C.BASE_FEATURES}])
    p0 = float(art["pipeline"].predict_proba(base_df)[:, 1][0])
    rows = []
    for c in C.BASE_FEATURES:
        if base_df.at[0, c] == defaults[c]:
            continue
        alt = base_df.copy(); alt.at[0, c] = defaults[c]
        rows.append({"variable": c, "valor_ingresado": base_df.at[0, c], "valor_tipico": defaults[c],
                     "delta_proba_si_tipico": float(art["pipeline"].predict_proba(alt)[:, 1][0]) - p0})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # delta negativo = esa variable estaba AUMENTANDO el riesgo respecto al caso típico
    out["efecto_en_riesgo"] = -out["delta_proba_si_tipico"]
    return out.reindex(out["efecto_en_riesgo"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)
