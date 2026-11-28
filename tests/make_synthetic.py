"""Datos SINTÉTICOS con el esquema del dataset UCI-697. Solo para probar que el código corre.
NO representan al dataset real: no se deben reportar resultados obtenidos con ellos."""
import numpy as np, pandas as pd
from pathlib import Path

def make(n=4424, seed=0):
    r = np.random.default_rng(seed)
    d = {}
    d["Marital status"] = r.choice([1, 2, 3, 4, 5, 6], n, p=[.88, .08, .005, .03, .004, .001])
    d["Application mode"] = r.choice([1, 17, 39, 43, 44, 15, 7], n)
    d["Application order"] = r.integers(0, 7, n)
    d["Course"] = r.choice([33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254, 9500, 9556, 9670, 9773, 9853, 9991], n)
    d["Daytime/evening attendance"] = r.choice([0, 1], n, p=[.1, .9])
    d["Previous qualification"] = r.choice([1, 2, 3, 9, 12, 15, 19, 39], n, p=[.84, .02, .02, .02, .02, .02, .03, .03])
    d["Previous qualification (grade)"] = np.clip(r.normal(132, 13, n), 95, 190)
    d["Nacionality"] = r.choice([1, 41, 62, 6, 100], n, p=[.97, .01, .005, .01, .005])
    d["Mother's qualification"] = r.choice([1, 19, 37, 38, 34, 3], n)
    d["Father's qualification"] = r.choice([1, 19, 37, 38, 34, 3], n)
    d["Mother's occupation"] = r.choice([0, 5, 7, 9, 10, 99], n)
    d["Father's occupation"] = r.choice([0, 5, 7, 9, 10, 99], n)
    d["Admission grade"] = np.clip(r.normal(127, 14, n), 95, 190)
    d["Displaced"] = r.choice([0, 1], n); d["Educational special needs"] = r.choice([0, 1], n, p=[.99, .01])
    d["Debtor"] = r.choice([0, 1], n, p=[.88, .12]); d["Tuition fees up to date"] = r.choice([0, 1], n, p=[.12, .88])
    d["Gender"] = r.choice([0, 1], n, p=[.65, .35]); d["Scholarship holder"] = r.choice([0, 1], n, p=[.75, .25])
    d["Age at enrollment"] = np.clip(r.gamma(2.2, 3.5, n) + 17, 17, 70).astype(int)
    d["International"] = r.choice([0, 1], n, p=[.975, .025])
    latent = (-1.2*d["Scholarship holder"] + 1.5*(1-np.array(d["Tuition fees up to date"])) + .6*d["Gender"]
              + .04*(d["Age at enrollment"]-20) + r.normal(0, 1, n))
    skill = r.normal(0, 1, n) - .6*latent
    for s in ("1st", "2nd"):
        enr = r.integers(0, 9, n) + (r.random(n) < .6) * 0 + 4
        enr = np.where(r.random(n) < .04, 0, enr)
        app = np.clip(np.round(enr * (1/(1+np.exp(-skill))) + r.normal(0, .5, n)), 0, enr).astype(int)
        d[f"Curricular units {s} sem (credited)"] = np.where(r.random(n) < .85, 0, r.integers(1, 6, n))
        d[f"Curricular units {s} sem (enrolled)"] = enr
        d[f"Curricular units {s} sem (evaluations)"] = np.clip(enr + r.integers(-1, 6, n), 0, None)
        d[f"Curricular units {s} sem (approved)"] = app
        d[f"Curricular units {s} sem (grade)"] = np.where(app > 0, np.clip(10 + 1.2*skill + r.normal(0, 1.5, n), 0, 20), 0)
        d[f"Curricular units {s} sem (without evaluations)"] = np.clip(r.poisson(.2 + .3*(skill < -1), n), 0, enr)
    d["Unemployment rate"] = r.choice([7.6, 9.4, 10.8, 12.4, 13.9, 15.5, 16.2], n)
    d["Inflation rate"] = r.choice([-0.8, 0.3, 1.4, 2.6, 3.7], n); d["GDP"] = r.choice([-4.06, -1.7, 0.79, 1.79, 3.51], n)
    z = -(skill) + .9*latent + r.normal(0, .8, n)
    t = np.where(z > np.quantile(z, .68), "Dropout", np.where(z < np.quantile(z, .50), "Graduate", "Enrolled"))
    df = pd.DataFrame(d); df["Target"] = t
    return df

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic"; out.mkdir(parents=True, exist_ok=True)
    make().to_csv(out / "data.csv", sep=";", index=False); print("ok", out / "data.csv")
