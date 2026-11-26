"""Feature engineering compartido entre entrenamiento y predicción en vivo.

Mismas variables que el modelo original: promedio de los últimos 10 partidos
de cada equipo (LOCAL_*, VISIT_*) y su diferencia (DIFF_* = LOCAL - VISIT).

La ventana es continua entre temporadas: al inicio de la campaña el equipo
arrastra sus últimos partidos de la anterior, así se puede predecir desde el
primer día. Para evitar data leakage, el promedio de un partido solo usa
partidos jugados ANTES de él (shift(1)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VENTANA = 10
MIN_JUEGOS = 5
STATS = ["pts", "fg_pct", "fg3_pct", "ft_pct", "reb", "ast", "stl", "blk", "tov"]
FEATURES = (
    [f"LOCAL_{s.upper()}_avg10" for s in STATS]
    + [f"VISIT_{s.upper()}_avg10" for s in STATS]
    + [f"DIFF_{s.upper()}" for s in STATS]
)

# Etiquetas legibles para explicar las predicciones en la web
ETIQUETAS = {
    "PTS": "puntos", "FG_PCT": "% de tiro de campo", "FG3_PCT": "% de triples",
    "FT_PCT": "% de tiros libres", "REB": "rebotes", "AST": "asistencias",
    "STL": "robos", "BLK": "tapones", "TOV": "pérdidas de balón",
}


def _prep(tg: pd.DataFrame) -> pd.DataFrame:
    tg = tg.copy()
    tg["fg_pct"] = tg["fgm"] / tg["fga"]
    tg["fg3_pct"] = tg["fg3m"] / tg["fg3a"].replace(0, np.nan)
    tg["ft_pct"] = tg["ftm"] / tg["fta"].replace(0, np.nan)
    tg["win"] = (tg["pts"] > tg["opp_pts"]).astype(int)
    return tg.sort_values(["team_id", "date_utc", "game_id"]).reset_index(drop=True)


def pregame_form(tg: pd.DataFrame) -> pd.DataFrame:
    """Forma de cada equipo ANTES de cada partido jugado (para entrenar y backtest)."""
    tg = _prep(tg)
    g = tg.groupby("team_id", sort=False)
    out = tg[["game_id", "team_id", "is_home", "season", "season_type", "date_utc", "pts", "opp_pts"]].copy()
    for s in STATS:
        out[s] = g[s].transform(lambda x: x.rolling(VENTANA, min_periods=MIN_JUEGOS).mean().shift(1))
    out["n_prev"] = g.cumcount()
    out["w_last10"] = g["win"].transform(lambda x: x.rolling(VENTANA, min_periods=1).sum().shift(1))
    out["g_last10"] = g["win"].transform(lambda x: x.rolling(VENTANA, min_periods=1).count().shift(1))
    return out


def current_form(tg: pd.DataFrame) -> pd.DataFrame:
    """Forma ACTUAL de cada equipo (últimos 10 partidos ya jugados), para predecir el próximo."""
    tg = _prep(tg)
    g = tg.groupby("team_id", sort=False)
    filas = []
    for team_id, grupo in g:
        ult = grupo.tail(VENTANA)
        fila = {"team_id": team_id, "n_prev": len(grupo), "last_date": grupo["date_utc"].iloc[-1],
                "w_last10": int(ult["win"].sum()), "g_last10": len(ult)}
        for s in STATS:
            fila[s] = ult[s].mean() if len(ult) >= MIN_JUEGOS else np.nan
        filas.append(fila)
    return pd.DataFrame(filas).set_index("team_id")


def matchup(home: pd.Series | dict, away: pd.Series | dict) -> dict:
    f = {}
    for s in STATS:
        f[f"LOCAL_{s.upper()}_avg10"] = home[s]
        f[f"VISIT_{s.upper()}_avg10"] = away[s]
        f[f"DIFF_{s.upper()}"] = home[s] - away[s]
    return f


def training_table(tg: pd.DataFrame) -> pd.DataFrame:
    """Una fila por partido: features del local vs visitante + TARGET (1 = gana el local)."""
    form = pregame_form(tg)
    home = form[form["is_home"] == 1].set_index("game_id")
    away = form[form["is_home"] == 0].set_index("game_id")
    ids = home.index.intersection(away.index)
    home, away = home.loc[ids], away.loc[ids]
    df = pd.DataFrame(index=ids)
    for s in STATS:
        df[f"LOCAL_{s.upper()}_avg10"] = home[s]
        df[f"VISIT_{s.upper()}_avg10"] = away[s]
        df[f"DIFF_{s.upper()}"] = home[s] - away[s]
    df["TARGET"] = (home["pts"] > home["opp_pts"]).astype(int)
    df["season"] = home["season"]
    df["season_type"] = home["season_type"]
    df["date_utc"] = home["date_utc"]
    df["home_team_id"] = home["team_id"]
    df["away_team_id"] = away["team_id"]
    df["home_pts"] = home["pts"]
    df["away_pts"] = home["opp_pts"]
    df = df.dropna(subset=FEATURES)
    return df.reset_index(names="game_id").sort_values("date_utc").reset_index(drop=True)
