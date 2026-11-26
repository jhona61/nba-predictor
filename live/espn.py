"""Cliente mínimo de la API pública de ESPN para la NBA.

Se usa ESPN (y no stats.nba.com / cdn.nba.com) porque responde de forma
confiable desde servidores en la nube como GitHub Actions.

Temporadas: ESPN identifica cada temporada por el año en que termina
(2027 = temporada 2026-27).
"""
from __future__ import annotations

import time
from datetime import date

import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
HEADERS = {"User-Agent": "nba-predictor/1.0 (proyecto de portafolio)"}
PAUSA_S = 0.35  # pausa entre peticiones para no saturar la API

# Tipos de temporada de ESPN: 1 = pretemporada, 2 = regular, 3 = playoffs, 5 = play-in
TIPOS_VALIDOS = {2, 3, 5}

_session = requests.Session()
_session.headers.update(HEADERS)


def _get(path: str, params: dict | None = None, intentos: int = 4) -> dict:
    url = f"{BASE}/{path}"
    for i in range(intentos):
        try:
            r = _session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                time.sleep(PAUSA_S)
                return r.json()
            if r.status_code == 404:
                raise LookupError(f"404 en {url}")
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"No se pudo obtener {url} tras {intentos} intentos")


def season_label(season: int) -> str:
    """2027 -> '2026-27'."""
    return f"{season - 1}-{str(season)[-2:]}"


def teams() -> list[dict]:
    data = _get("teams")
    return [
        {"id": t["team"]["id"], "abbr": t["team"]["abbreviation"], "name": t["team"]["displayName"]}
        for t in data["sports"][0]["leagues"][0]["teams"]
    ]


def _parse_event(ev: dict) -> dict | None:
    comp = ev["competitions"][0]
    # schedule por equipo trae "seasonType"; scoreboard trae "season.type"
    tipo = ev.get("seasonType") or {}
    tipo_id = int(tipo.get("type") or tipo.get("id") or ev.get("season", {}).get("type") or 0)
    if tipo_id not in TIPOS_VALIDOS:
        return None
    lados = {c["homeAway"]: c for c in comp["competitors"]}
    if "home" not in lados or "away" not in lados:
        return None
    estado = comp["status"]["type"]

    def lado(c: dict) -> dict:
        score = c.get("score")
        if isinstance(score, dict):
            score = score.get("value")
        return {
            "id": str(c["team"]["id"]),
            "abbr": c["team"]["abbreviation"],
            "name": c["team"].get("displayName", c["team"]["abbreviation"]),
            "score": int(float(score)) if score not in (None, "") else None,
        }

    return {
        "game_id": str(ev["id"]),
        "date_utc": ev["date"],
        "season_type": tipo_id,
        "status": estado["name"],
        "completed": bool(estado.get("completed")),
        "home": lado(lados["home"]),
        "away": lado(lados["away"]),
    }


def season_games(season: int) -> list[dict]:
    """Todos los partidos de una temporada (regular + play-in + playoffs), sin duplicados."""
    juegos: dict[str, dict] = {}
    for t in teams():
        for tipo in (2, 3, 5):
            try:
                data = _get(f"teams/{t['id']}/schedule", {"season": season, "seasontype": tipo})
            except LookupError:
                continue
            for ev in data.get("events", []):
                g = _parse_event(ev)
                if g:
                    juegos[g["game_id"]] = g
    return sorted(juegos.values(), key=lambda g: g["date_utc"])


def games_on(day: date) -> list[dict]:
    """Partidos de una fecha (calendario de ESPN, hora del Este de EE. UU.)."""
    data = _get("scoreboard", {"dates": day.strftime("%Y%m%d"), "limit": 50})
    return [g for g in (_parse_event(ev) for ev in data.get("events", [])) if g]


def _num(stats: dict, key: str) -> float:
    return float(stats[key])


def _par(stats: dict, key: str) -> tuple[float, float]:
    hechos, intentos = stats[key].split("-")
    return float(hechos), float(intentos)


def boxscore(game: dict, season: int) -> list[dict]:
    """Estadísticas de equipo de un partido terminado: una fila por equipo."""
    data = _get("summary", {"event": game["game_id"]})
    equipos = data["boxscore"]["teams"]
    if len(equipos) != 2:
        raise ValueError(f"Boxscore incompleto en {game['game_id']}")
    filas = []
    for t in equipos:
        s = {x["name"]: x["displayValue"] for x in t["statistics"]}
        fgm, fga = _par(s, "fieldGoalsMade-fieldGoalsAttempted")
        f3m, f3a = _par(s, "threePointFieldGoalsMade-threePointFieldGoalsAttempted")
        ftm, fta = _par(s, "freeThrowsMade-freeThrowsAttempted")
        team_id = str(t["team"]["id"])
        es_local = team_id == game["home"]["id"]
        propio, rival = (game["home"], game["away"]) if es_local else (game["away"], game["home"])
        filas.append({
            "game_id": game["game_id"],
            "season": season,
            "season_type": game["season_type"],
            "date_utc": game["date_utc"],
            "team_id": team_id,
            "team": propio["abbr"],
            "opp_id": rival["id"],
            "is_home": int(es_local),
            "pts": propio["score"],
            "opp_pts": rival["score"],
            "fgm": fgm, "fga": fga,
            "fg3m": f3m, "fg3a": f3a,
            "ftm": ftm, "fta": fta,
            "reb": _num(s, "totalRebounds"),
            "ast": _num(s, "assists"),
            "stl": _num(s, "steals"),
            "blk": _num(s, "blocks"),
            "tov": _num(s, "totalTurnovers"),
        })
    return filas
