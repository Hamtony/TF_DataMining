# Guion de presentación TF1 (12 min incl. demo + 5 min preguntas) — 4 integrantes máx., todos intervienen

> La presentación final (PDF/PPTX) se arma con las figuras y cifras generadas por los notebooks una vez ejecutados con los datos reales. Este guion indica qué mostrar y de dónde sale cada evidencia.

| # | Min | Diapositiva | Evidencia (archivo / celda) |
|---|---|---|---|
| 1 | 0:45 | Problema, pregunta y utilidad (priorizar tutoría) | README §1 |
| 2 | 0:45 | Datos y regla anti-leakage (sin 2.º semestre) | README §2; `data.py` |
| 3 | 1:00 | **Qué cambió desde el TP1** (tabla) | nb04 §1 |
| 4 | 1:15 | Experimentación: TP1-vs-TF1 en variables, búsqueda, selección | nb04 §2–3; `runs.jsonl` |
| 5 | 1:00 | Umbral por costo (supuesto 3:1 explícito) + sensibilidad | nb04 §4 |
| 6 | 1:15 | Resultado en prueba vs. baseline + IC bootstrap | nb04 §5–6 |
| 7 | 1:00 | Perfiles de estudiantes (PCA + clustering) y por qué | nb05 |
| 8 | 1:15 | Interpretabilidad: top variables, PDP, precauciones | nb06 §1–2 |
| 9 | 1:15 | Análisis de errores: FN/FP, `Enrolled`, segmentos con IC | nb06 §4 |
| 10 | 2:00 | **Demo** Streamlit (individual + lote) y arquitectura | `app/`; plan B: capturas/video |
| 11 | 1:00 | Conclusiones, qué NO se puede concluir, riesgos, trabajo futuro | informe §8 |

**Plan de contingencia:** la app corre local (sin internet). Llevar el modelo entrenado, un CSV de ejemplo y capturas de pantalla.
**Preguntas probables:** ¿por qué binaria si el TP1 era multiclase? ¿de dónde sale el 3:1? ¿por qué no XGBoost? ¿qué pasa con `Enrolled`? ¿se puede usar en UPC? ¿hay leakage? ¿qué significa que una variable sea "importante"?
