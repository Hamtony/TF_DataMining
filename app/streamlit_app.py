"""Demo TF1: priorización de estudiantes en riesgo de deserción.
Ejecutar desde la raíz del repo:  streamlit run app/streamlit_app.py
Flujo: Usuario -> Streamlit -> validación -> Pipeline (preprocesamiento) -> Modelo -> P(Dropout) + nivel de riesgo.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from src import config as C
from src.predict import load_artifact, local_explain, predict_df

st.set_page_config(page_title="Alerta temprana de deserción", page_icon="🎓", layout="wide")
st.title("🎓 Alerta temprana de deserción estudiantil")
st.caption("Prototipo académico (CC209 – UPC). Datos de una institución portuguesa: apoya la priorización "
           "de tutoría, **no** reemplaza el criterio humano ni implica causalidad.")

try:
    art = load_artifact()
    meta = json.load(open(C.MODELS_DIR / "defaults.json"))
except FileNotFoundError:
    st.error("Falta el modelo. Ejecuta primero:  `python -m src.train`")
    st.stop()
D, OPT, RNG = meta["defaults"], meta["options"], meta["ranges"]

with st.sidebar:
    st.subheader("Modelo cargado")
    st.write(f"**Algoritmo:** {art['model_name']}")
    st.write(f"**Umbral de alerta:** {art['threshold']:.2f}")
    m = art["metrics_test"]
    st.write(f"Recall Dropout (prueba): {m['recall_dropout']:.2f}")
    st.write(f"Precisión Dropout (prueba): {m['precision_dropout']:.2f}")
    st.info("Variables no ingresadas toman el valor típico (moda/mediana) del conjunto de entrenamiento.")

tab1, tab2 = st.tabs(["Estudiante individual", "Lote (CSV)"])

with tab1:
    c1, c2, c3 = st.columns(3)
    row = dict(D)
    with c1:
        st.markdown("**Matrícula y contexto**")
        row["Course"] = st.selectbox("Carrera (código)", OPT["Course"], index=OPT["Course"].index(int(D["Course"])))
        row["Age at enrollment"] = st.number_input("Edad al matricularse", 16, 80, int(D["Age at enrollment"]))
        row["Admission grade"] = st.number_input("Nota de admisión (0-200)", 0.0, 200.0, float(D["Admission grade"]))
        row["Previous qualification (grade)"] = st.number_input("Nota previa (0-200)", 0.0, 200.0, float(D["Previous qualification (grade)"]))
        row["Gender"] = int(st.selectbox("Género (codificación UCI)", [0, 1], format_func=lambda v: "Femenino" if v == 0 else "Masculino"))
    with c2:
        st.markdown("**Situación económica**")
        row["Scholarship holder"] = int(st.checkbox("Becario/a", bool(D["Scholarship holder"])))
        row["Tuition fees up to date"] = int(st.checkbox("Pagos al día", bool(D["Tuition fees up to date"])))
        row["Debtor"] = int(st.checkbox("Deudor/a", bool(D["Debtor"])))
        row["Displaced"] = int(st.checkbox("Desplazado/a", bool(D["Displaced"])))
    with c3:
        st.markdown("**1.er semestre**")
        row["Curricular units 1st sem (enrolled)"] = st.number_input("Unidades matriculadas", 0, 30, int(D["Curricular units 1st sem (enrolled)"]))
        row["Curricular units 1st sem (evaluations)"] = st.number_input("Evaluaciones realizadas", 0, 60, int(D["Curricular units 1st sem (evaluations)"]))
        row["Curricular units 1st sem (approved)"] = st.number_input("Unidades aprobadas", 0, 30, int(D["Curricular units 1st sem (approved)"]))
        row["Curricular units 1st sem (grade)"] = st.number_input("Nota promedio (0-20)", 0.0, 20.0, float(D["Curricular units 1st sem (grade)"]))
        row["Curricular units 1st sem (without evaluations)"] = st.number_input("Sin evaluaciones", 0, 30, int(D["Curricular units 1st sem (without evaluations)"]))

    if row["Curricular units 1st sem (approved)"] > row["Curricular units 1st sem (enrolled)"]:
        st.warning("Regla lógica violada: aprobadas > matriculadas. Revise los datos ingresados.")
    if st.button("Calcular riesgo", type="primary"):
        res = predict_df(pd.DataFrame([row])).iloc[0]
        p = float(res["proba_dropout"])
        a, b = st.columns([1, 2])
        a.metric("P(Dropout) estimada", f"{p:.0%}")
        a.metric("Nivel", str(res["nivel_riesgo"]))
        (st.error if res["alerta"] else st.success)(
            "⚠️ Priorizar para acompañamiento" if res["alerta"] else "Sin alerta con el umbral actual")
        b.progress(min(max(p, 0.0), 1.0))
        b.caption("La probabilidad es un puntaje de priorización; puede no estar calibrada.")
        st.markdown("**¿Qué variables más mueven esta predicción?** (what-if frente al estudiante típico)")
        ex = local_explain(row, D)
        if ex.empty:
            st.write("El perfil coincide con el estudiante típico.")
        else:
            ex["efecto"] = ex["efecto_en_riesgo"].map(lambda v: "↑ aumenta riesgo" if v > 0 else "↓ reduce riesgo")
            st.dataframe(ex[["variable", "valor_ingresado", "valor_tipico", "efecto", "efecto_en_riesgo"]]
                         .rename(columns={"efecto_en_riesgo": "Δ prob."}).style.format({"Δ prob.": "{:+.2f}"}),
                         use_container_width=True)
            st.caption("Explicación asociativa del modelo (una variable a la vez); no es causal.")

with tab2:
    st.write("Sube un CSV (separador `;` o `,`) con las columnas del dataset original (sin 2.º semestre ni Target).")
    up = st.file_uploader("CSV de estudiantes", type="csv")
    if up:
        df = pd.read_csv(up, sep=None, engine="python"); df.columns = df.columns.str.strip()
        try:
            out = predict_df(df)
            res = pd.concat([df, out], axis=1).sort_values("proba_dropout", ascending=False)
            st.success(f"{int(out['alerta'].sum())} de {len(out)} estudiantes en alerta.")
            st.dataframe(res[["proba_dropout", "alerta", "nivel_riesgo"]].head(100), use_container_width=True)
            st.download_button("Descargar ranking (CSV)", res.to_csv(index=False).encode(), "ranking_riesgo.csv")
        except ValueError as e:
            st.error(str(e))
