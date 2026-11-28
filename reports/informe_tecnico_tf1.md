# Informe técnico TF1 · Alerta temprana de deserción estudiantil

**Curso:** Data Mining Tools – CC209 · UPC · **Grupo 7**
**Estado de este documento:** las secciones de diseño, decisiones, limitaciones y riesgos están completas. Las celdas marcadas **⟦completar⟧** dependen de ejecutar `python -m src.train` y los notebooks 04–06 con `data/raw/data.csv`; deben rellenarse con las cifras reales (`reports/metrics_tf1.json`). No se incluyen cifras inventadas.

## 1. Pregunta y alcance

¿Es posible identificar, al cierre del 1.er semestre, a los estudiantes que terminarán abandonando, y qué factores se asocian? Formulación principal del TF1: **binaria** (`Dropout` vs. no `Dropout`); la multiclase del TP1 se mantiene como contexto para analizar el comportamiento de `Enrolled`. Punto de predicción: cierre del 1.er semestre (sin variables del 2.º).

## 2. Arquitectura de la solución

```
 CSV / formulario
        │
        ▼
 Streamlit (app/streamlit_app.py)
        │  valida columnas y reglas lógicas (aprobadas ≤ matriculadas)
        ▼
 Pipeline sklearn (src/features.py)
   ├─ FunctionTransformer: tasas derivadas del 1.er semestre
   └─ ColumnTransformer: nominales→moda+one-hot | binarias→moda | ordinal/numéricas→mediana+escala
        ▼
 Modelo seleccionado (models/model.joblib)  ── umbral por costo (src/evaluate.py)
        ▼
 P(Dropout) · nivel de riesgo · explicación local what-if (src/predict.py)
```

## 3. Cambios respecto al TP1

Tabla completa con motivos en `notebooks/04_experimentacion.ipynb`, sección 1. Resumen: variables derivadas (3), gradient boosting, búsqueda de hiperparámetros, formulación binaria principal, umbral por costo, métricas adicionales (ROC-AUC, PR-AUC, Brier, costo), registro de experimentos, app.

## 4. Matriz de decisiones de herramientas

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación |
|---|---|---|---|
| EDA | pandas + matplotlib/seaborn | ydata-profiling | El enunciado pide EDA guiado por preguntas; un reporte automático produce gráficos sin interpretación. |
| Preparación | `Pipeline` + `ColumnTransformer` (+ `FunctionTransformer`) | Limpieza manual con pandas | Ajuste solo con train/folds → evita leakage; el mismo objeto se usa en la app. |
| Modelamiento | Regresión logística, random forest, `HistGradientBoosting` | XGBoost / LightGBM, redes neuronales | Datos tabulares de 4,4 mil filas: boosting nativo de sklearn evita dependencias extra; las redes no aportan en este tamaño y restan interpretabilidad. |
| Experimentación | `RandomizedSearchCV` + CV estratificada 5-fold + `runs.jsonl` | Optuna + MLflow | Búsqueda acotada suficiente para 3 modelos; el registro propio es portable y trazable sin servidor (MLflow queda como opción en `tracking.py`). |
| Técnica adicional | PCA + K-means | UMAP, DBSCAN | Se necesitan perfiles descriptivos para tutoría y segmentos para el análisis de equidad; PCA es determinista y suficiente. |
| Interpretabilidad | Permutación, PDP, coeficientes, *what-if* local (SHAP opcional) | Solo SHAP | Permutación y PDP son agnósticos al modelo y no requieren dependencias; el *what-if* da explicación por estudiante en la app. |
| Despliegue | Streamlit | FastAPI + Docker | El usuario final es un equipo de tutoría: interfaz y carga por lote > API. Dockerfile incluido como opción. |

## 5. Experimentación (diseño)

- Misma partición 80/20 estratificada que el TP1 (`random_state=42`). Prueba intacta hasta el final.
- Comparación pareada TP1-vs-TF1 en variables con idénticos folds; la mejora se acepta solo si supera la desviación entre folds.
- Búsqueda aleatoria (20 candidatos por modelo por defecto), todos registrados con parámetros y métricas.
- Selección: mayor F1 macro CV; desempate por recall de `Dropout` (criterio del TP1).
- Umbral: minimiza `3·FN + 1·FP` sobre probabilidades *out-of-fold*. El 3:1 es supuesto de trabajo.

**Resultados ⟦completar⟧:** modelo seleccionado ___; F1 macro CV ___ ± ___; en prueba: recall `Dropout` ___, precisión ___, ROC-AUC ___, PR-AUC ___; reducción de costo vs. baseline ___ %; ¿mejoran las variables derivadas más que el ruido de la CV? ___.

## 6. Interpretabilidad

Ver notebook 06. **⟦completar⟧** variables top por permutación ___; coherencia con el EDA del TP1 (desempeño del 1.er semestre, pagos, beca) ___.
Precauciones (fijas): importancia ≠ causalidad; variables correlacionadas (matriculadas/aprobadas) se reparten importancia; PDP asume independencia entre variables; el *what-if* modifica una variable a la vez.

## 7. Análisis de errores

Ver notebook 06, sección 4. **⟦completar⟧** FN ___ / FP ___; proporción de FP que son `Enrolled` ___; segmentos con brecha de recall cuyo IC95 % no se solapa ___; hipótesis con su etiqueta *evidencia / hipótesis / no verificable*.

## 8. Conclusiones

**Qué puede concluirse (condicionado a ⟦resultados⟧):** que, con información de matrícula y del 1.er semestre, existe una señal predictiva que mejora claramente un baseline trivial, y qué variables se asocian con ella.

**Qué no puede concluirse:** (1) causalidad —ningún factor "causa" el abandono—; (2) que el modelo funcione en UPC u otra institución peruana: los datos son de una institución portuguesa; (3) el destino de los `Enrolled`; (4) los motivos individuales de abandono (no hay datos); (5) estabilidad temporal: una sola foto del dataset, sin separación por cohorte.

**Limitaciones de datos:** una institución, preprocesamiento previo no visible, `Enrolled` ambigua, variables macroeconómicas con fecha de referencia no confirmada, 3 registros inconsistentes del 2.º semestre (excluidos por la regla temporal).
**Limitaciones del modelo:** una sola partición de prueba; probabilidades posiblemente no calibradas (revisar curva de calibración y Brier); umbral dependiente de un costo supuesto.

**Riesgos de uso fuera de contexto:** etiquetar o estigmatizar estudiantes; que la alerta reduzca el apoyo a quien no es marcado (falsos negativos); sesgos por género/nacionalidad/desplazamiento si el modelo se usa para decisiones de admisión o becas (**no es su propósito**); deriva si cambia el plan de estudios, el contexto económico o la población. Uso recomendado: priorización de tutoría con revisión humana.

**Trabajo futuro:** validar costos FN:FP con tutoría; calibración (Platt/isotónica) y reevaluación de umbral; validación temporal o por cohorte; incorporar asistencia/uso de plataformas si existen en UPC; evaluación de equidad formal (igualdad de oportunidades); comparar con XGBoost/LightGBM y Optuna; reentrenar con datos locales.

## 9. Uso de IA generativa

Declarado en el README (sección 5): apoyo en estructura de código, notebooks, app y documentación. Las conclusiones deben ser verificadas y defendidas por el grupo con los resultados ejecutados.
