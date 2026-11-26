"""Almacenamiento en CSV versionado en git (el historial de commits sirve de auditoría)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import espn

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data" / "live"
TEAM_GAMES = DATA / "team_games.csv"
PREDICTIONS = DATA / "predictions_log.csv"
OUTPUT = RAIZ / "output" / "predictions.json"
MODEL = RAIZ / "models" / "live_model.joblib"
MODEL_INFO = RAIZ / "models" / "live_model.json"
WORKERS = 4


def load_team_games() -> pd.DataFrame:
    if TEAM_GAMES.exists():
        return pd.read_csv(TEAM_GAMES, dtype={"game_id": str, "team_id": str, "opp_id": str})
    return pd.DataFrame()


def save_team_games(df: pd.DataFrame) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates(["game_id", "team_id"], keep="last").sort_values(["date_utc", "game_id", "is_home"])
    df.to_csv(TEAM_GAMES, index=False)


def add_boxscores(df: pd.DataFrame, games: list[dict], season: int, log_every: int = 50) -> pd.DataFrame:
    """Descarga los boxscores de los partidos terminados que aún no están en df."""
    vistos = set(df["game_id"]) if len(df) else set()
    pendientes = [g for g in games if g["completed"] and g["game_id"] not in vistos]
    nuevas: list[dict] = []
    def bajar(g: dict) -> list[dict]:
        try:
            return espn.boxscore(g, season)
        except (ValueError, KeyError, LookupError) as e:
            print(f"  ! {g['game_id']}: {e}")
            return []

    # Pocas descargas en paralelo (cada una con su pausa) para no saturar la API
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, filas in enumerate(pool.map(bajar, pendientes), 1):
            nuevas.extend(filas)
            if i % log_every == 0:
                print(f"  {season}: {i}/{len(pendientes)} boxscores")
                if nuevas:  # guarda avance por si se interrumpe
                    df = pd.concat([df, pd.DataFrame(nuevas)], ignore_index=True)
                    save_team_games(df)
                    nuevas = []
    if nuevas:
        df = pd.concat([df, pd.DataFrame(nuevas)], ignore_index=True)
    return df
