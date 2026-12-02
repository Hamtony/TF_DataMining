# Informe técnico TF1 · Alerta temprana de deserción estudiantil

**Curso:** Data Mining Tools – CC209 · UPC · **Grupo 7**
**Estado:** informe completado con los resultados de `reports/metrics_tf1.json` y de los notebooks 01–06 ejecutados con `data/raw/data.csv` (semilla 42; huella de datos `6d13069b6b`). Los resultados de prueba corresponden a una única partición reservada y las comparaciones por segmento son exploratorias.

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

Tabla completa con motivos en [notebook 04](../notebooks/04_experimentacion.ipynb), sección 1. Resumen: variables derivadas (3), gradient boosting, búsqueda de hiperparámetros, formulación binaria principal, umbral por costo, métricas adicionales (ROC-AUC, PR-AUC, Brier, costo), registro de experimentos, app.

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
- La configuración permite hasta 20 candidatos por modelo; en la corrida reportada se evaluaron cinco por familia y se registraron con parámetros y métricas.
- Selección: mayor F1 macro CV; desempate por recall de `Dropout` (criterio del TP1).
- Umbral: minimiza `3·FN + 1·FP` sobre probabilidades *out-of-fold*. El 3:1 es supuesto de trabajo.

### Resultados de validación cruzada

Se evaluaron 3.539 estudiantes en entrenamiento y 885 en prueba. La búsqueda usó cinco candidatos por familia y CV estratificada de cinco folds. El modelo seleccionado por F1 macro CV fue **random forest**, con `max_depth=None`, `max_features=0.5`, `min_samples_leaf=6` y `n_estimators=508`.

| Modelo ajustado | F1 macro CV (media ± desv.) | Recall `Dropout` | Precisión `Dropout` | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Regresión logística | 0,8300 ± 0,0117 | 0,7898 | 0,7561 | 0,9041 | 0,8579 |
| Random forest | **0,8318 ± 0,0096** | 0,7590 | **0,7820** | **0,9046** | 0,8570 |
| HistGradientBoosting | 0,8289 ± 0,0155 | 0,7695 | 0,7672 | 0,9028 | **0,8614** |

La diferencia entre el mayor y el menor F1 macro CV es 0,0029, menor que las desviaciones entre folds. Random forest gana por la regla de selección, pero no hay evidencia de una ventaja concluyente entre familias: logística logra mayor recall y HistGradientBoosting, mayor PR-AUC.

### Comparación de variables derivadas

La comparación pareada de modelos por defecto, con los mismos folds, produjo estos cambios de F1 macro al añadir las tres tasas derivadas:

| Modelo | TP1: 30 predictores | TF1: 30 predictores + tasas | Cambio | Desv. CV TF1 |
|---|---:|---:|---:|---:|
| Regresión logística | 0,8269 | 0,8261 | −0,0008 | 0,0161 |
| Random forest | 0,8247 | 0,8286 | +0,0039 | 0,0109 |
| HistGradientBoosting | 0,8220 | 0,8287 | +0,0067 | 0,0171 |

Ningún cambio supera una desviación estándar de CV. Por tanto, las tasas derivadas no muestran una mejora general que pueda distinguirse de la variación entre folds con este análisis; no se debe atribuirles un aumento concluyente.

### Evaluación final en prueba

El umbral 0,41 se fijó con predicciones *out-of-fold* del entrenamiento bajo el supuesto de costo FN:FP = 3:1. En prueba, el random forest y el baseline de clase mayoritaria obtuvieron:

| Modelo / umbral | F1 macro | Recall `Dropout` | Precisión `Dropout` | Accuracy | ROC-AUC | PR-AUC | Costo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline mayoritario | 0,4044 | 0,0000 | 0,0000 | 0,6791 | 0,5000 | 0,3209 | 852 |
| Random forest, 0,50 | 0,8234 | 0,7570 | 0,7624 | 0,8463 | 0,8973 | 0,8434 | 274 |
| Random forest, 0,41 | 0,8018 | 0,7887 | 0,6957 | 0,8215 | 0,8973 | 0,8434 | 278 |

Con el umbral 0,41 se detectaron 224 de 284 desertores (60 FN) y se generaron 98 falsas alertas entre 601 no desertores; el costo en prueba fue 278, un 67,4 % menor que el baseline (852). Frente al umbral 0,50, se detectaron 9 desertores adicionales y se redujeron 9 FN, a cambio de 31 falsas alertas adicionales (3,4 por cada desertor adicional); el costo observado fue 278 frente a 274. Esto no invalida el procedimiento de selección OOF: muestra que el umbral elegido en entrenamiento no garantiza el menor costo en una sola prueba. No se reajusta con la prueba para evitar fuga de información.

El Brier del modelo en prueba fue 0,1134 (0,3209 en el baseline), pero no se calculó una curva de calibración; el valor no basta para afirmar que las probabilidades estén calibradas.

## 6. Interpretabilidad y perfiles

### 6.1 Importancia por permutación

En la prueba, la mayor caída de ROC-AUC al permutar una variable fue la de unidades aprobadas en el primer semestre (0,2174 ± 0,0152). Le siguieron pagos de matrícula al día (0,0405 ± 0,0054), unidades matriculadas (0,0317 ± 0,0043), carrera (0,0089 ± 0,0022) y edad al matricularse (0,0069 ± 0,0016). El resultado concuerda con el peso del rendimiento académico y la situación de pagos señalado por el EDA. Varias variables tienen importancia cercana a cero o ligeramente negativa, compatible con señal débil, redundancia o variabilidad de la permutación. La importancia describe el comportamiento predictivo del modelo; no estima efectos causales.

El modelo final es un random forest, por lo que no se interpretan coeficientes lineales. El [notebook 06](../notebooks/06_interpretabilidad_errores.ipynb) incluye PDP y ejemplos locales *what-if*. SHAP se omitió porque no está instalado; no es necesario para los resultados anteriores.

### 6.2 PCA y K-means

Tras el preprocesamiento se obtuvieron 233 columnas. En entrenamiento, 18 componentes explican 80 % de la varianza y 34 explican 90 %; PC1 explica 15,9 %. La proyección en dos dimensiones es solo una vista parcial.

Sobre los componentes que retienen 90 % de varianza, la silueta más alta entre k=2 y k=8 fue 0,233 para k=3. Al ser baja (<0,25), no hay evidencia de clusters naturales bien separados. Se conservaron tres grupos como partición descriptiva (ver [notebook 05](../notebooks/05_clustering_pca.ipynb)):

| Cluster (train) | Estudiantes | Tasa `Dropout` | Tasa aprobación 1.er semestre | Nota media 1.er semestre | Pagos al día | Lectura descriptiva |
|---|---:|---:|---:|---:|---:|---|
| 0 | 2.694 | 21,9 % | 83,8 % | 12,739 | 91,8 % | Grupo mayoritario con rendimiento y pagos relativamente favorables |
| 1 | 612 | 79,6 % | 1,4 % | 0,549 | 71,9 % | Rendimiento del primer semestre muy bajo; mayor proporción de deudores (18,3 %) |
| 2 | 233 | 26,2 % | 86,5 % | 12,619 | 89,3 % | Rendimiento favorable, edad media mayor (29,4 años) |

Las tasas de `Dropout` se describen después del clustering; `Target` no se usó para ajustar PCA ni K-means. Son asociaciones del conjunto de entrenamiento, no perfiles causales ni recomendaciones automáticas de intervención.

## 7. Análisis de errores y segmentos

### 7.1 Errores globales

Con umbral 0,41, la prueba tuvo 727 aciertos (82,1 %), 60 falsos negativos y 98 falsos positivos. De estos últimos, 69 (70,4 %) eran `Enrolled` y 29 (29,6 %) `Graduate`. Esto es coherente con la ambigüedad de `Enrolled`, pero no demuestra que esos estudiantes abandonaran posteriormente.

En los falsos negativos, la media de la nota del primer semestre y el número de unidades aprobadas fueron, respectivamente, 1,20 y 1,16 desviaciones estándar superiores a las de los verdaderos positivos. El falso negativo de menor puntaje tenía 8 unidades aprobadas frente a un valor típico de 5 y recibió P(`Dropout`)=0,01; el *what-if* atribuyó a ese número una reducción del riesgo de 0,419. Es evidencia de un caso límite para las variables disponibles; factores no observados (por ejemplo, salud, empleo o responsabilidades familiares) son hipótesis, no causas comprobadas.

El falso positivo de mayor puntaje era `Enrolled`, tenía cero unidades aprobadas y nota cero, y recibió P(`Dropout`)=0,98. Puede reflejar la ambigüedad temporal de `Enrolled`, pero confirmarlo requiere seguimiento de cohortes.

### 7.2 Desempeño por segmentos

Los intervalos son bootstrap al 95 % y la etiqueta de estabilidad requiere al menos 30 desertores observados dentro del segmento. Algunos contrastes destacados:

| Segmento | Grupo | Desertores (n) | Recall `Dropout` (IC95 %) | Nota |
|---|---|---:|---:|---|
| Pagos al día | No | 93 | 1,000 (1,000–1,000) | Frente a 0,686 (0,618–0,746) con pagos al día; diferencia descriptiva, intervalo del primer grupo degenerado |
| Edad | ≤19 años | 82 | 0,683 (0,573–0,768) | Frente a 0,912 (0,838–0,971) en mayores de 30 años; intervalos no se solapan |
| Cluster | 0 | 154 | 0,662 (0,594–0,734) | Frente a 0,966 (0,933–0,992) en cluster 1; intervalos no se solapan |
| Cluster | 2 | 11 | 0,636 (0,364–0,909) | Inestable por menos de 30 desertores |
| Género | 0 / 1 | 139 / 145 | 0,734 / 0,841 | Intervalos se solapan; no se observa una diferencia concluyente con este resumen |

La comparación intrasegmento de mayor amplitud es pagos al día (0,314); entre clusters 0 y 1 la diferencia es 0,304. Becarios con beca (19 desertores) e internacionales (9 desertores) no alcanzan el mínimo de soporte y sus recalls no se interpretan. Estos son diagnósticos descriptivos con múltiples comparaciones, no una auditoría formal de equidad ni prueba de discriminación; composición, tamaño de muestra y otros factores pueden explicar las diferencias.

## 8. Conclusiones

**Qué puede concluirse:** con esta partición, la información de matrícula y del primer semestre permite superar claramente al baseline trivial (F1 macro 0,8018 frente a 0,4044 en el umbral elegido; ROC-AUC 0,8973 y PR-AUC 0,8434 frente a prevalencia 0,3209). El rendimiento académico del primer semestre y el estado de pagos son las señales predictivas más relevantes observadas. La selección entre las tres familias ajustadas es poco concluyente y el umbral 0,41 aumenta el recall a costa de más falsas alertas; su costo en prueba no fue menor que el del umbral 0,50.

**Qué no puede concluirse:** (1) causalidad —ningún factor "causa" el abandono—; (2) que el modelo funcione en UPC u otra institución peruana: los datos son de una institución portuguesa; (3) el destino de los `Enrolled`; (4) los motivos individuales de abandono (no hay datos); (5) estabilidad temporal: una sola foto del dataset, sin separación por cohorte.

**Limitaciones de datos:** una institución, preprocesamiento previo no visible, `Enrolled` ambigua, variables macroeconómicas con fecha de referencia no confirmada, 3 registros inconsistentes del 2.º semestre (excluidos por la regla temporal).
**Limitaciones del modelo:** una sola partición de prueba; el Brier es 0,1134, pero falta una curva de calibración; el umbral depende del costo FN:FP supuesto; los intervalos por segmento son exploratorios y el clustering tiene silueta baja.

**Riesgos de uso fuera de contexto:** etiquetar o estigmatizar estudiantes; que la alerta reduzca el apoyo a quien no es marcado (falsos negativos); sesgos por género/nacionalidad/desplazamiento si el modelo se usa para decisiones de admisión o becas (**no es su propósito**); deriva si cambia el plan de estudios, el contexto económico o la población. Uso recomendado: priorización de tutoría con revisión humana.

**Trabajo futuro:** validar costos FN:FP con tutoría; calibración (Platt/isotónica) y reevaluación de umbral; validación temporal o por cohorte; incorporar asistencia/uso de plataformas si existen en UPC; evaluación de equidad formal (igualdad de oportunidades); comparar con XGBoost/LightGBM y Optuna; reentrenar con datos locales.

## 9. Uso de IA generativa

Declarado en el README (sección 5): apoyo en estructura de código, notebooks, app y documentación. Las conclusiones deben ser verificadas y defendidas por el grupo con los resultados ejecutados.
