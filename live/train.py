"""Entrena el modelo de la temporada en vivo.

1. Validación honesta: entrena con las temporadas más viejas y evalúa con la
   más reciente completa (split temporal, nunca aleatorio).
2. Modelo final: reentrena con todas las temporadas completas y lo congela
   para toda la temporada en curso (no se reentrena a media temporada).

Uso:  python -m live.train --current 2027
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import espn, store
from .features import FEATURES, training_table


def nuevo_modelo() -> GridSearchCV:
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    grid = {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
    return GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss")


def metricas(y, p) -> dict:
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, p >= 0.5)), 4),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "baseline_local": round(float(np.mean(y)), 4),
    }


def main(current: int) -> None:
    df = training_table(store.load_team_games())
    df = df[(df["season"] < current) & (df["season_type"] == 2)]  # solo temporada regular completa
    seasons = sorted(df["season"].unique())
    if len(seasons) < 2:
        raise SystemExit("Se necesitan al menos 2 temporadas completas para validar")
    test_season = seasons[-1]

    tr, te = df[df["season"] < test_season], df[df["season"] == test_season]
    m = nuevo_modelo().fit(tr[FEATURES], tr["TARGET"])
    val = metricas(te["TARGET"].values, m.predict_proba(te[FEATURES])[:, 1])
    print(f"Validación (train {seasons[:-1]} -> test {test_season}): {val}  C={m.best_params_['clf__C']}")

    final = nuevo_modelo().fit(df[FEATURES], df["TARGET"])
    modelo = final.best_estimator_
    store.MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, store.MODEL)

    coefs = modelo.named_steps["clf"].coef_[0]
    info = {
        "name": "Regresión Logística",
        "version": f"{espn.season_label(current)}-v1",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": [espn.season_label(int(s)) for s in seasons],
        "n_train": int(len(df)),
        "C": final.best_params_["clf__C"],
        "validation": {"train": [espn.season_label(int(s)) for s in seasons[:-1]],
                       "test": espn.season_label(int(test_season)), **val},
        "features": FEATURES,
        "coefficients": {f: round(float(c), 4) for f, c in zip(FEATURES, coefs)},
    }
    store.MODEL_INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelo final entrenado con {len(df)} partidos de {info['trained_on']} -> {store.MODEL}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=int, required=True, help="Temporada en curso (año ESPN, ej. 2027)")
    main(ap.parse_args().current)
