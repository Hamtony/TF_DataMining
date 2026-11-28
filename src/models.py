"""Fábrica de modelos y espacios de búsqueda de hiperparámetros."""
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from . import config as C


def get_models():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=C.SEED),
        "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                     class_weight="balanced_subsample",
                                     random_state=C.SEED, n_jobs=-1),
        "hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=C.SEED),
    }


# Prefijo "model__" porque el estimador va dentro del Pipeline.
SEARCH_SPACES = {
    "logreg": {"model__C": loguniform(1e-3, 1e1)},
    "rf": {
        "model__n_estimators": randint(200, 600),
        "model__max_depth": [None, 6, 10, 16],
        "model__min_samples_leaf": randint(1, 12),
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "hgb": {
        "model__learning_rate": loguniform(0.02, 0.2),
        "model__max_leaf_nodes": randint(8, 40),
        "model__min_samples_leaf": randint(10, 60),
        "model__l2_regularization": loguniform(1e-3, 10),
        "model__max_iter": randint(100, 400),
    },
}
