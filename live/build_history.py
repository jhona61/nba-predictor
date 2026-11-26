"""Descarga (una sola vez) el historial de partidos para entrenar el modelo.

Uso:  python -m live.build_history 2024 2025 2026 2027
Es incremental: si se interrumpe, al volver a correrlo continúa donde se quedó.
"""
from __future__ import annotations

import sys

from . import espn, store


def main(seasons: list[int]) -> None:
    df = store.load_team_games()
    for season in seasons:
        print(f"Temporada {espn.season_label(season)}: listando partidos...")
        games = espn.season_games(season)
        print(f"  {len(games)} partidos ({sum(g['completed'] for g in games)} terminados)")
        df = store.add_boxscores(df, games, season)
        store.save_team_games(df)
        print(f"  guardado: {len(df)} filas en total")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [2024, 2025, 2026, 2027])
