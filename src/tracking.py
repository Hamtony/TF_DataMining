"""Seguimiento ligero de experimentos (equivalente mínimo a MLflow, sin servidor).

Cada corrida se agrega como una línea JSON a reports/experiments/runs.jsonl con:
id, fecha, nombre, parámetros, métricas, hash de datos y semilla.
Si MLflow está instalado y se pasa use_mlflow=True, también se registra allí.
"""
import hashlib, json, time
from . import config as C


def data_fingerprint(df) -> str:
    return hashlib.md5(
        f"{df.shape}|{list(df.columns)}|{int(df.select_dtypes('number').sum().sum())}".encode()
    ).hexdigest()[:10]


def log_run(name, params, metrics, extra=None, use_mlflow=False):
    C.EXPERIMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "run_id": hashlib.md5(f"{name}{time.time_ns()}".encode()).hexdigest()[:8],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "name": name, "seed": C.SEED,
        "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                   for k, v in params.items()},
        "metrics": {k: float(v) for k, v in metrics.items()},
        **(extra or {}),
    }
    with open(C.EXPERIMENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if use_mlflow:
        import mlflow
        with mlflow.start_run(run_name=name):
            mlflow.log_params(rec["params"]); mlflow.log_metrics(rec["metrics"])
    return rec["run_id"]


def load_runs():
    import pandas as pd
    if not C.EXPERIMENTS_FILE.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(C.EXPERIMENTS_FILE, encoding="utf-8")]
    return pd.json_normalize(rows)
