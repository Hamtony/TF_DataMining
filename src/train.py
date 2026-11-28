"""Entrenamiento TF1: comparación, búsqueda de hiperparámetros, umbral y artefactos.

Uso:  python -m src.train [--n-iter 20] [--no-search]
Toda decisión (modelo, hiperparámetros, umbral) usa SOLO el conjunto de entrenamiento.
El conjunto de prueba se evalúa UNA vez al final.
"""
import argparse, json
import joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, cross_val_predict
from . import config as C
from .data import load_raw, build_xy, split
from .evaluate import binary_metrics, choose_threshold
from .features import build_pipeline
from .models import SEARCH_SPACES, get_models
from .tracking import data_fingerprint, log_run

SCORING = {"f1_macro": "f1_macro", "recall_dropout": "recall", "precision_dropout": "precision",
           "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def cv_scores(pipe, X, y, cv):
    s = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=1, error_score="raise")
    out = {}
    for k in SCORING:
        out[f"cv_{k}_mean"] = s[f"test_{k}"].mean(); out[f"cv_{k}_std"] = s[f"test_{k}"].std()
    return out


def main(n_iter=20, search=True):
    C.MODELS_DIR.mkdir(exist_ok=True); (C.REPORTS_DIR / "experiments").mkdir(parents=True, exist_ok=True)
    if C.EXPERIMENTS_FILE.exists():
        C.EXPERIMENTS_FILE.unlink()  # corrida limpia -> trazabilidad de ESTA ejecución
    df = load_raw(); fp = data_fingerprint(df)
    X, y_multi = build_xy(df, binary=False)
    X_tr, X_te, ym_tr, ym_te = split(X, y_multi)
    y_tr = (ym_tr == C.POSITIVE).astype(int); y_te = (ym_te == C.POSITIVE).astype(int)
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    models = get_models()
    extra = {"data_fingerprint": fp, "n_train": len(X_tr)}

    # --- 1) Comparación base: TP1 (30 vars) vs TF1 (30 + 3 derivadas), params por defecto
    rows = []
    for eng in (False, True):
        for name, est in models.items():
            if name == "baseline" and eng:
                continue
            res = cv_scores(build_pipeline(clone(est), engineered=eng), X_tr, y_tr, cv)
            tag = f"{name}|{'TF1_feats' if eng else 'TP1_feats'}|default"
            log_run(tag, {"model": name, "engineered": eng, "tuned": False}, res, extra)
            rows.append({"config": tag, **res})
    pd.DataFrame(rows).to_csv(C.REPORTS_DIR / "cv_comparison_default.csv", index=False)

    # --- 2) Búsqueda de hiperparámetros (solo dentro de train, CV estratificada)
    best = {}
    for name in ["logreg", "rf", "hgb"]:
        pipe = build_pipeline(clone(models[name]), engineered=True)
        if search:
            rs = RandomizedSearchCV(pipe, SEARCH_SPACES[name], n_iter=n_iter, cv=cv, scoring="f1_macro",
                                    random_state=C.SEED, n_jobs=1, refit=True)
            rs.fit(X_tr, y_tr)
            res_df = pd.DataFrame(rs.cv_results_)
            for _, r in res_df.iterrows():
                log_run(f"{name}|search", r["params"],
                        {"cv_f1_macro_mean": r["mean_test_score"], "cv_f1_macro_std": r["std_test_score"]},
                        {**extra, "rank": int(r["rank_test_score"])})
            est = rs.best_estimator_; params = rs.best_params_
        else:
            est = pipe.fit(X_tr, y_tr); params = {}
        res = cv_scores(clone(est), X_tr, y_tr, cv)
        rid = log_run(f"{name}|tuned", params, res, extra)
        best[name] = {"estimator": est, "params": params, "cv": res, "run_id": rid}

    # --- 3) Selección: mayor F1 macro CV; desempate por recall (redondeo a 3 decimales)
    ranked = sorted(best, key=lambda k: (round(best[k]["cv"]["cv_f1_macro_mean"], 3),
                                         best[k]["cv"]["cv_recall_dropout_mean"]), reverse=True)
    sel = ranked[0]; est = best[sel]["estimator"]

    # --- 4) Umbral por costo con probabilidades OOF de train (sin tocar test)
    oof = cross_val_predict(clone(est), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr, grid, costs = choose_threshold(y_tr, oof)
    pd.DataFrame({"threshold": grid, "cost": costs}).to_csv(C.REPORTS_DIR / "threshold_curve_oof.csv", index=False)
    oof_m = binary_metrics(y_tr, oof, thr)

    # --- 5) Evaluación final en test (UNA vez)
    est.fit(X_tr, y_tr)
    p_te = est.predict_proba(X_te)[:, 1]
    base = get_models()["baseline"]; base_pipe = build_pipeline(base, engineered=False).fit(X_tr, y_tr)
    p_base = base_pipe.predict_proba(X_te)[:, 1]
    final = {
        "selected_model": sel, "threshold": thr, "best_params": {k: str(v) for k, v in best[sel]["params"].items()},
        "cv_selected": best[sel]["cv"],
        "oof_train_at_threshold": oof_m,
        "test_at_0.5": binary_metrics(y_te, p_te, 0.5),
        "test_at_threshold": binary_metrics(y_te, p_te, thr),
        "test_baseline": binary_metrics(y_te, p_base, 0.5),
        "cv_all_tuned": {k: v["cv"] for k, v in best.items()},
        "costs": {"c_fn": C.COST_FN, "c_fp": C.COST_FP},
        "data_fingerprint": fp, "n_train": len(X_tr), "n_test": len(X_te), "seed": C.SEED,
    }
    log_run(f"{sel}|FINAL_TEST", {"threshold": thr}, {k: v for k, v in final["test_at_threshold"].items()
                                                     if isinstance(v, float)}, extra)
    json.dump(final, open(C.REPORTS_DIR / "metrics_tf1.json", "w"), indent=2, ensure_ascii=False, default=float)

    # Predicciones de test para el análisis de errores
    out = X_te.copy(); out["y_true"] = y_te.values; out["target_multiclass"] = ym_te.values
    out["proba_dropout"] = p_te; out["pred"] = (p_te >= thr).astype(int)
    out.to_csv(C.REPORTS_DIR / "test_predictions.csv")

    # Valores por defecto y categorías válidas (para la app y los what-if de explicación local)
    defaults = {c: (X_tr[c].mode().iloc[0].item() if c in C.NOMINAL + C.BINARY + C.ORDINAL
                    else float(X_tr[c].median())) for c in C.BASE_FEATURES}
    defaults = {k: (v.item() if hasattr(v, "item") else v) for k, v in defaults.items()}
    options = {c: sorted(int(v) for v in X_tr[c].unique()) for c in C.NOMINAL}
    ranges = {c: [float(X_tr[c].min()), float(X_tr[c].max())] for c in C.NUMERIC}
    json.dump({"defaults": defaults, "options": options, "ranges": ranges},
              open(C.MODELS_DIR / "defaults.json", "w"), indent=2)

    # Artefactos de inferencia
    joblib.dump({"pipeline": est, "threshold": thr, "model_name": sel, "features": C.BASE_FEATURES,
                 "metrics_test": final["test_at_threshold"]}, C.MODELS_DIR / "model.joblib")
    print(json.dumps({k: final[k] for k in ("selected_model", "threshold", "test_at_threshold", "test_baseline")},
                     indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=20)
    ap.add_argument("--no-search", action="store_true")
    a = ap.parse_args()
    main(a.n_iter, not a.no_search)
