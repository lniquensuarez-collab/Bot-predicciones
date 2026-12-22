"""Obtención de cuotas prepartido desde la API documentada de PropLine."""
import math
import re
import unicodedata
from datetime import datetime

import requests

from .resumen_mercados import catalogo_mercados
from .data_bot import ALIAS_EQUIPOS

VERSION_CUOTAS = 3
BASE = "https://api.prop-line.com/v1"
# Claves verificadas contra /v1/sports de PropLine.
SPORT_KEYS = {
    "E0": "soccer_epl", "E1": "soccer_championship",
    "D1": "soccer_bundesliga", "SP1": "soccer_la_liga",
    "I1": "soccer_serie_a", "F1": "soccer_ligue_1",
    "P1": "soccer_primeira_liga", "N1": "soccer_eredivisie",
    "B1": "soccer_belgium_pro_league", "T1": "soccer_turkey_super_lig",
    "SC0": "soccer_scottish_premiership", "G1": "soccer_greek_super_league",
    "BRA": "soccer_brasileirao", "ARG": "soccer_argentina_primera",
    "JPN": "soccer_japan_j_league", "USA": "soccer_mls",
    "UCL": "soccer_uefa_champions_league", "UEL": "soccer_uefa_europa_league",
    "UECL": "soccer_uefa_conference_league", "LIB": "soccer_copa_libertadores",
    "SUD": "soccer_copa_sudamericana",
}
FIFA_KEYS = {
    "fifa.world": "soccer_fifa_world_cup",
    "uefa.nations": "soccer_uefa_nations_league",
}
# Casas deportivas conocidas. Se excluyen exchanges y productos DFS.
CASAS_PREDETERMINADAS = (
    "betano,bet365,betway,betway_za,unibet,pinnacle,draftkings,fanduel,betmgm,"
    "bovada,williamhill,betclic,betclic_pt,codere,coderemx,bwin,betonlineag,"
    "betfair_sportsbook,fanatics,betcris,betsson,betnacional"
)

MERCADOS = "h2h,totals,spreads,both_teams_to_score,double_chance,total_corners,total_shots_on_target,total_fouls"


def _texto_base(s):
    texto = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    palabras = re.findall(r"[a-z0-9]+", texto)
    while palabras and palabras[-1] in ("fc", "cf", "afc"):
        palabras.pop()
    return " ".join(palabras)


_ALIAS = {_texto_base(k): _texto_base(v) for k, v in ALIAS_EQUIPOS.items()}


# Equivalencias adicionales observadas entre PropLine y los historiales.
_EQUIVALENCIAS = {
    "estoril praia": "estoril", "sporting cp": "sp lisbon",
    "sporting clube de portugal": "sp lisbon", "sporting lisbon": "sp lisbon",
    "sc braga": "sp braga", "sporting braga": "sp braga", "braga": "sp braga",
}


def _normalizar(s):
    texto = _texto_base(s)
    texto = _ALIAS.get(texto, texto)
    if texto in _EQUIVALENCIAS:
        return _EQUIVALENCIAS[texto]
    palabras = texto.split()
    while len(palabras) > 1 and palabras[0] in ("fc", "cf", "afc", "sc", "ac", "rc", "ud"):
        palabras.pop(0)
    texto = " ".join(palabras)
    return _EQUIVALENCIAS.get(texto, texto)


def equipo_historico(nombre, equipos):
    """Devuelve un equipo solo si la equivalencia es única."""
    objetivo = _normalizar(nombre)
    encontrados = [e for e in equipos if _normalizar(e) == objetivo]
    return encontrados[0] if objetivo and len(encontrados) == 1 else None


def partidos_fecha(eventos, fecha, ahora):
    """Lista encuentros prepartido del día local solicitado."""
    if not isinstance(eventos, list) or ahora.tzinfo is None:
        return []
    salida = []
    for e in eventos:
        if not isinstance(e, dict) or e.get("live") or e.get("is_outright"):
            continue
        inicio = _fecha(e.get("commence_time"))
        if (inicio and inicio > ahora and inicio.astimezone(ahora.tzinfo).date() == fecha
                and e.get("home_team") and e.get("away_team")):
            salida.append(e)
    return sorted(salida, key=lambda e: _fecha(e["commence_time"]))


def fechas_disponibles(eventos, ahora):
    fechas = set()
    for e in eventos if isinstance(eventos, list) else []:
        if isinstance(e, dict) and not e.get("live") and not e.get("is_outright"):
            inicio = _fecha(e.get("commence_time"))
            if inicio and inicio > ahora:
                fechas.add(inicio.astimezone(ahora.tzinfo).date())
    return sorted(fechas)


def _decimal(outcome):
    # PropLine entrega precios americanos. Nunca interpretar +100 como cuota decimal.
    try:
        p = float(outcome["price"])
        if not math.isfinite(p) or abs(p) < 100:
            return None
        return 1 + (p / 100 if p > 0 else 100 / -p)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _fecha(s):
    if not isinstance(s, str):
        return None
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return d if d.tzinfo is not None else None
    except ValueError:
        return None


def _clave(mercado, outcome, local, visita):
    nombre = _normalizar(outcome.get("name", ""))
    punto = outcome.get("point")
    if mercado == "h2h":
        return {"draw": "Resultado|Empate", "tie": "Resultado|Empate",
                _normalizar(local): "Resultado|Local",
                _normalizar(visita): "Resultado|Visita"}.get(nombre)
    if mercado == "both_teams_to_score":
        return {"yes": "Ambos marcan|Sí", "no": "Ambos marcan|No"}.get(nombre)
    if mercado == "spreads":
        try:
            p = float(punto)
        except (TypeError, ValueError):
            return None
        lado = "Local" if nombre == _normalizar(local) else "Visita" if nombre == _normalizar(visita) else None
        return f"Hándicap|{lado} {p:+g}" if lado and math.isfinite(p) else None
    familias = {"totals": "Goles", "total_corners": "Córners",
                "total_shots_on_target": "Tiros a puerta", "total_fouls": "Faltas"}
    if mercado in familias:
        try:
            p = float(punto)
        except (TypeError, ValueError):
            return None
        lado = {"over": "Más de", "under": "Menos de"}.get(nombre)
        return f"{familias[mercado]}|{lado} {p:g}" if lado and math.isfinite(p) else None
    if mercado == "double_chance":
        h, a = _normalizar(local), _normalizar(visita)
        n = str(outcome.get("name", "")).lower().replace(" or ", "/").replace(" & ", "/")
        partes = {_normalizar(p) for p in n.split("/")}
        if partes in ({"1x"}, {h, "draw"}, {"home", "draw"}):
            return "Doble oportunidad|1X"
        if partes in ({"x2"}, {a, "draw"}, {"away", "draw"}):
            return "Doble oportunidad|X2"
        if partes in ({"12"}, {h, a}, {"home", "away"}):
            return "Doble oportunidad|12"
    return None


def extraer_cuotas(eventos, local, visita, fecha_partido, ahora, casas):
    """Une por equipos, orden y fecha local. Rechaza eventos ambiguos o iniciados."""
    if not isinstance(eventos, list) or ahora.tzinfo is None:
        return [], "Respuesta de eventos inválida."
    coincidencias = []
    for e in eventos:
        if not isinstance(e, dict):
            continue
        inicio = _fecha(e.get("commence_time"))
        if (inicio and inicio > ahora and inicio.astimezone(ahora.tzinfo).date() == fecha_partido
            and _normalizar(e.get("home_team", "")) == _normalizar(local)
            and _normalizar(e.get("away_team", "")) == _normalizar(visita)
            and not e.get("live") and not e.get("is_outright")):
            coincidencias.append(e)
    if len(coincidencias) != 1:
        return [], ("No se encontró el partido con nombres, orden y fecha coincidentes."
                    if not coincidencias else "Hay varios eventos coincidentes; se omitieron las cuotas.")
    catalogo = set(catalogo_mercados())
    permitidas = {x.strip().lower() for x in casas.split(",") if x.strip()}
    filas = []
    for casa in coincidencias[0].get("bookmakers") or []:
        if not isinstance(casa, dict) or str(casa.get("key", "")).lower() not in permitidas:
            continue
        for m in casa.get("markets") or []:
            if not isinstance(m, dict) or m.get("period") is not None or m.get("team"):
                continue
            actualizado = _fecha(m.get("last_update"))
            if actualizado is None:
                continue
            for o in m.get("outcomes") or []:
                if not isinstance(o, dict) or o.get("restricted") or o.get("decided"):
                    continue
                clave = _clave(m.get("key"), o, local, visita)
                cuota = _decimal(o)
                if clave not in catalogo or cuota is None:
                    continue
                filas.append({"local": local, "visita": visita, "fecha_partido": fecha_partido.isoformat(),
                              "mercado": clave, "cuota": cuota, "casa": casa.get("title") or casa["key"],
                              "capturada_en": actualizado.isoformat(), "disponible": True})
    if filas:
        return filas, None
    disponibles = sorted({str(c.get("key")) for c in coincidencias[0].get("bookmakers") or []
                          if isinstance(c, dict) and c.get("key")})
    detalle = ", ".join(disponibles[:25]) or "ninguna"
    return [], f"No hay mercados compatibles en las casas elegidas. Casas listadas por PropLine: {detalle}."


def consultar_deportes(api_key):
    """Catálogo de competiciones del proveedor."""
    if not api_key:
        return [], "Configura una clave gratuita de PropLine."
    try:
        r = requests.get(f"{BASE}/sports", headers={"X-API-Key": api_key},
                         timeout=20, allow_redirects=False)
        if not r.ok:
            return [], f"No se pudo consultar el catálogo de PropLine (HTTP {r.status_code})."
        datos = r.json()
        return (datos, None) if isinstance(datos, list) else ([], "Catálogo de PropLine inválido.")
    except (requests.RequestException, ValueError):
        return [], "No se pudo conectar con el catálogo de PropLine."


def consultar(sport_key, api_key):
    """Una petición por competición. Los errores no incluyen la clave."""
    if not re.fullmatch(r"soccer_[a-z0-9_]+", sport_key or ""):
        return [], "Identificador de competición inválido."
    if not api_key:
        return [], "Configura una clave gratuita de PropLine."
    try:
        respuesta = requests.get(f"{BASE}/sports/{sport_key}/odds",
            params={"markets": MERCADOS, "includePregameOnly": "true"},
            headers={"X-API-Key": api_key}, timeout=20, allow_redirects=False)
        if respuesta.status_code == 401 or respuesta.status_code == 403:
            return [], "La clave fue rechazada o no tiene acceso a estos mercados."
        if respuesta.status_code == 429:
            return [], "Se alcanzó el límite de consultas del proveedor. Intenta después del reinicio."
        if respuesta.status_code == 404:
            return [], "PropLine no reconoce esta competición."
        if not respuesta.ok:
            return [], f"PropLine respondió con HTTP {respuesta.status_code}."
        datos = respuesta.json()
        if not isinstance(datos, list):
            return [], "PropLine devolvió un formato inesperado."
        return datos, None
    except (requests.RequestException, ValueError):
        return [], "No se pudo conectar con PropLine o leer su respuesta."
