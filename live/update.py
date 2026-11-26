"""Job diario del NBA Live Predictor (lo ejecuta GitHub Actions).

1. Descarga los boxscores de los partidos terminados desde la última corrida.
2. Predice los partidos de HOY que aún no empiezan y los registra con hora
   (predicted_at). Una predicción registrada nunca se modifica: el historial
   de commits demuestra que se hizo antes del partido.
3. Cruza predicciones con resultados y genera output/predictions.json,
   que consume la página del portafolio.

Uso:
  python -m live.update               # corrida normal
  python -m live.update --backtest    # además, simula la temporada ya jugada (una sola vez)
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from . import espn, store
from .features import ETIQUETAS, FEATURES, MIN_JUEGOS, STATS, current_form, matchup, training_table

ET = ZoneInfo("America/New_York")
LOG_COLS = ["game_id", "season", "source", "date_utc", "home_id", "home", "home_name", "away_id",
            "away", "away_name", "p_home", "pick", "predicted_at", "model_version", "home_l10",
            "away_l10", "factors"]


def temporada_actual(hoy: date) -> int:
    return hoy.year + 1 if hoy.month >= 8 else hoy.year


def to_et_date(iso: str) -> date:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET).date()


def parse_utc(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


# ── 1. Datos ──────────────────────────────────────────────────────────────

def sincronizar(df: pd.DataFrame, season: int, hoy: date) -> tuple[pd.DataFrame, list[dict]]:
    """Revisa los días desde el último partido guardado hasta hoy y baja lo nuevo."""
    propios = df[df["season"] == season] if len(df) else df
    inicio = (to_et_date(propios["date_utc"].max()) - timedelta(days=1)) if len(propios) else hoy - timedelta(days=3)
    juegos: dict[str, dict] = {}
    dia = inicio
    while dia <= hoy:
        for g in espn.games_on(dia):
            juegos[g["game_id"]] = g
        dia += timedelta(days=1)
    df = store.add_boxscores(df, list(juegos.values()), season)
    store.save_team_games(df)
    de_hoy = [g for g in juegos.values() if to_et_date(g["date_utc"]) == hoy]
    return store.load_team_games(), de_hoy


# ── 2. Predicciones ───────────────────────────────────────────────────────

def explicar(modelo, x: pd.DataFrame) -> list[dict]:
    """Aporte de cada estadística al logit (positivo = favorece al local)."""
    scaler, clf = modelo.named_steps["scaler"], modelo.named_steps["clf"]
    aporte = (x.values[0] - scaler.mean_) / scaler.scale_ * clf.coef_[0]
    por_stat = {s.upper(): 0.0 for s in STATS}
    for f, a in zip(FEATURES, aporte):
        stat = f.replace("LOCAL_", "").replace("VISIT_", "").replace("DIFF_", "").replace("_avg10", "")
        por_stat[stat] += float(a)
    top = sorted(por_stat.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    return [{"stat": k, "label": ETIQUETAS[k], "impact": round(v, 3), "favors": "home" if v > 0 else "away"}
            for k, v in top]


def l10(w, g) -> str:
    return f"{int(w)}-{int(g) - int(w)}" if pd.notna(g) else ""


def fila_prediccion(modelo, info, season, source, g, feats, home_l10, away_l10, predicted_at) -> dict:
    x = pd.DataFrame([feats])[FEATURES]
    p = float(modelo.predict_proba(x)[0, 1])
    return {
        "game_id": g["game_id"], "season": season, "source": source, "date_utc": g["date_utc"],
        "home_id": g["home"]["id"], "home": g["home"]["abbr"], "home_name": g["home"]["name"],
        "away_id": g["away"]["id"], "away": g["away"]["abbr"], "away_name": g["away"]["name"],
        "p_home": round(p, 4), "pick": g["home"]["abbr"] if p >= 0.5 else g["away"]["abbr"],
        "predicted_at": predicted_at, "model_version": info["version"],
        "home_l10": home_l10, "away_l10": away_l10,
        "factors": json.dumps(explicar(modelo, x), ensure_ascii=False),
    }


def predecir_hoy(log, df, juegos_hoy, modelo, info, season, ahora) -> list[dict]:
    form = current_form(df)
    ya = set(log["game_id"]) if len(log) else set()
    nuevas = []
    for g in juegos_hoy:
        if g["game_id"] in ya or g["completed"] or g["status"] != "STATUS_SCHEDULED":
            continue
        if parse_utc(g["date_utc"]) <= ahora + timedelta(minutes=2):
            continue  # nunca predecir un partido ya iniciado
        h, a = g["home"]["id"], g["away"]["id"]
        if h not in form.index or a not in form.index:
            print(f"  sin historial para {g['away']['abbr']} @ {g['home']['abbr']}")
            continue
        fh, fa = form.loc[h], form.loc[a]
        if min(fh["n_prev"], fa["n_prev"]) < MIN_JUEGOS or fh[STATS].isna().any() or fa[STATS].isna().any():
            continue
        nuevas.append(fila_prediccion(
            modelo, info, season, "live", g, matchup(fh, fa),
            l10(fh["w_last10"], fh["g_last10"]), l10(fa["w_last10"], fa["g_last10"]),
            ahora.isoformat(timespec="seconds")))
        print(f"  predicción: {g['away']['abbr']} @ {g['home']['abbr']} -> {nuevas[-1]['pick']} ({nuevas[-1]['p_home']:.1%} local)")
    return nuevas


def backtest(log, df, modelo, info, season) -> list[dict]:
    """Simula la parte de la temporada ya jugada con el modelo congelado.

    Es una simulación fuera de muestra (el modelo no vio esta temporada y cada
    partido solo usa datos previos a él), pero se etiqueta aparte de las
    predicciones en vivo para no mezclarlas.
    """
    tabla = training_table(df)
    tabla = tabla[tabla["season"] == season]
    ya = set(log["game_id"]) if len(log) else set()
    equipos = {t["id"]: t for t in espn.teams()}
    filas = []
    for _, r in tabla.iterrows():
        if r["game_id"] in ya:
            continue
        hid, aid = str(r["home_team_id"]), str(r["away_team_id"])
        g = {"game_id": r["game_id"], "date_utc": r["date_utc"],
             "home": {"id": hid, "abbr": equipos[hid]["abbr"], "name": equipos[hid]["name"]},
             "away": {"id": aid, "abbr": equipos[aid]["abbr"], "name": equipos[aid]["name"]}}
        filas.append(fila_prediccion(modelo, info, season, "backtest", g, r[FEATURES].to_dict(), "", "", None))
    print(f"  backtest: {len(filas)} partidos simulados")
    return filas


# ── 3. Salida para la web ─────────────────────────────────────────────────

def resumen(sub: pd.DataFrame) -> dict:
    n = int(len(sub))
    ok = int(sub["correct"].sum()) if n else 0
    return {"n": n, "correct": ok, "accuracy": round(ok / n, 4) if n else None,
            "home_win_rate": round(float(sub["home_won"].mean()), 4) if n else None}


def construir_salida(log: pd.DataFrame, df: pd.DataFrame, info: dict, season: int, ahora: datetime) -> dict:
    local = df[df["is_home"] == 1][["game_id", "pts", "opp_pts"]].rename(
        columns={"pts": "home_pts", "opp_pts": "away_pts"})
    t = log[log["season"] == season].merge(local, on="game_id", how="left")
    t["settled"] = t["home_pts"].notna()
    t["home_won"] = t["home_pts"] > t["away_pts"]
    t["correct"] = (t["p_home"] >= 0.5) == t["home_won"]
    t["confidence"] = np.maximum(t["p_home"], 1 - t["p_home"])
    t["et_date"] = t["date_utc"].map(lambda s: to_et_date(s).isoformat())
    hechos = t[t["settled"]].sort_values("date_utc")

    def juego(r) -> dict:
        d = {"game_id": r["game_id"], "date_utc": r["date_utc"], "et_date": r["et_date"], "source": r["source"],
             "home": {"abbr": r["home"], "name": r["home_name"], "l10": r["home_l10"] or None},
             "away": {"abbr": r["away"], "name": r["away_name"], "l10": r["away_l10"] or None},
             "p_home": r["p_home"], "pick": r["pick"], "predicted_at": r["predicted_at"] or None,
             "factors": json.loads(r["factors"])}
        if r["settled"]:
            d.update(home_pts=int(r["home_pts"]), away_pts=int(r["away_pts"]), correct=bool(r["correct"]))
        return d

    # Calibración: ¿cuando el modelo dice 70%, acierta ~70%?
    cortes = [0.5, 0.55, 0.6, 0.65, 0.7, 1.01]
    calibracion = []
    for lo, hi in zip(cortes[:-1], cortes[1:]):
        b = hechos[(hechos["confidence"] >= lo) & (hechos["confidence"] < hi)]
        if len(b):
            calibracion.append({"range": f"{int(lo * 100)}–{min(int(hi * 100), 100)}%", "n": int(len(b)),
                                "accuracy": round(float(b["correct"].mean()), 4),
                                "avg_confidence": round(float(b["confidence"].mean()), 4)})

    # Evolución diaria del accuracy acumulado
    serie, n, ok = [], 0, 0
    for dia, grupo in hechos.groupby("et_date"):
        n += len(grupo)
        ok += int(grupo["correct"].sum())
        serie.append({"date": dia, "games": int(len(grupo)), "correct": int(grupo["correct"].sum()),
                      "cum_accuracy": round(ok / n, 4), "live": bool((grupo["source"] == "live").any())})

    # Sin resultado y de hace menos de 12 h (los aplazados más viejos no se muestran)
    recientes = t["date_utc"].map(parse_utc) > ahora - timedelta(hours=12)
    pendientes = t[~t["settled"] & recientes].sort_values("date_utc")
    return {
        "generated_at": ahora.isoformat(timespec="seconds"),
        "season": espn.season_label(season),
        "model": {k: info[k] for k in ("name", "version", "trained_on", "n_train", "validation")},
        "summary": {"live": resumen(hechos[hechos["source"] == "live"]),
                    "backtest": resumen(hechos[hechos["source"] == "backtest"]),
                    "all": resumen(hechos)},
        "calibration": calibracion,
        "timeline": serie,
        "upcoming": [juego(r) for _, r in pendientes.iterrows()],
        "results": [juego(r) for _, r in hechos.iloc[::-1].head(150).iterrows()],
    }


def main(hacer_backtest: bool, sincronizar_datos: bool = True) -> None:
    ahora = datetime.now(timezone.utc)
    hoy = ahora.astimezone(ET).date()
    season = temporada_actual(hoy)
    modelo = joblib.load(store.MODEL)
    info = json.loads(store.MODEL_INFO.read_text(encoding="utf-8"))

    df = store.load_team_games()
    juegos_hoy: list[dict] = []
    if sincronizar_datos:
        print(f"Sincronizando temporada {espn.season_label(season)} hasta {hoy}...")
        df, juegos_hoy = sincronizar(df, season, hoy)

    log = (pd.read_csv(store.PREDICTIONS, dtype=str, keep_default_na=False)
           if store.PREDICTIONS.exists() else pd.DataFrame(columns=LOG_COLS))
    nuevas = predecir_hoy(log, df, juegos_hoy, modelo, info, season, ahora)
    if hacer_backtest:
        nuevas += backtest(log, df, modelo, info, season)
    if nuevas:
        nuevas_df = pd.DataFrame(nuevas, columns=LOG_COLS).fillna("").astype(str)
        log = pd.concat([log, nuevas_df], ignore_index=True)
        log = log.drop_duplicates("game_id", keep="first").sort_values("date_utc")  # nunca se sobrescribe
        store.DATA.mkdir(parents=True, exist_ok=True)
        log.to_csv(store.PREDICTIONS, index=False)

    log["season"] = log["season"].astype(int)
    log["p_home"] = log["p_home"].astype(float)
    salida = construir_salida(log, df, info, season, ahora)
    store.OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    store.OUTPUT.write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    s = salida["summary"]
    print(f"Listo. En vivo: {s['live']}  |  Backtest: {s['backtest']}  |  Próximos: {len(salida['upcoming'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--no-sync", action="store_true", help="No descargar datos (para pruebas)")
    a = ap.parse_args()
    main(a.backtest, not a.no_sync)
