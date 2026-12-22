"""Copas nacionales y divisiones auxiliares para analizar cruces del mismo país."""
import re
import unicodedata

from .config import LIGAS

# Las claves solo se utilizan si aparecen en el catálogo actual de PropLine.
_COPAS = {
    "E0": {
        "Carabao Cup / EFL Cup": ("soccer_england_efl_cup",),
        "FA Cup": ("soccer_fa_cup",),
        "Community Shield": ("soccer_england_community_shield", "soccer_community_shield"),
    },
    "SP1": {
        "Copa del Rey": ("soccer_spain_copa_del_rey",),
        "Supercopa de España": ("soccer_spain_supercopa", "soccer_spain_super_cup"),
    },
    "D1": {
        "DFB-Pokal": ("soccer_germany_dfb_pokal",),
        "Supercopa de Alemania": ("soccer_germany_super_cup", "soccer_germany_supercup"),
    },
    "I1": {
        "Coppa Italia": ("soccer_italy_coppa_italia",),
        "Supercoppa Italiana": ("soccer_italy_super_cup", "soccer_italy_supercoppa"),
    },
    "F1": {
        "Coupe de France": ("soccer_france_coupe_de_france",),
        "Trophée des Champions": ("soccer_france_trophee_des_champions",),
    },
    "P1": {
        "Taça de Portugal": ("soccer_portugal_taca_de_portugal",),
        "Taça da Liga": ("soccer_portugal_taca_da_liga",),
        "Supertaça de Portugal": ("soccer_portugal_super_cup", "soccer_portugal_supertaca"),
    },
    "N1": {
        "KNVB Beker": ("soccer_netherlands_knvb_beker",),
        "Johan Cruyff Shield": ("soccer_netherlands_super_cup",),
    },
    "B1": {
        "Copa de Bélgica": ("soccer_belgium_cup",),
        "Supercopa de Bélgica": ("soccer_belgium_super_cup",),
    },
    "T1": {
        "Türkiye Kupası": ("soccer_turkey_cup",),
        "Supercopa de Turquía": ("soccer_turkey_super_cup",),
    },
    "SC0": {
        "Scottish Cup": ("soccer_scotland_cup",),
        "Scottish League Cup": ("soccer_scotland_league_cup",),
    },
    "G1": {
        "Copa de Grecia": ("soccer_greece_cup",),
        "Supercopa de Grecia": ("soccer_greece_super_cup",),
    },
    "BRA": {
        "Copa do Brasil": ("soccer_brazil_copa_do_brasil",),
        "Supercopa do Brasil": ("soccer_brazil_super_cup",),
    },
    "ARG": {
        "Copa Argentina": ("soccer_argentina_copa_argentina", "soccer_argentina_copa"),
        "Supercopa Argentina": ("soccer_argentina_super_cup",),
    },
    "JPN": {
        "Copa del Emperador": ("soccer_japan_emperors_cup",),
        "J League Cup": ("soccer_japan_j_league_cup",),
        "Japanese Super Cup": ("soccer_japan_super_cup",),
    },
    "USA": {
        "US Open Cup": ("soccer_usa_open_cup",),
        "MLS Cup": ("soccer_mls_cup",),
    },
    "PER": {
        "Copa Bicentenario": ("soccer_peru_copa_bicentenario",),
        "Supercopa de Perú": ("soccer_peru_super_cup",),
    },
    "CHN": {
        "Copa de China": ("soccer_china_fa_cup",),
        "Supercopa de China": ("soccer_china_super_cup",),
    },
}
COPAS = {**_COPAS, "E1": _COPAS["E0"]}

# Fuentes de resultados para equipos de categorías inferiores. No aparecen como ligas en el menú.
_AUX = {
    "E0": [("E2", "League One", -400), ("E3", "League Two", -500)],
    "E1": [("E2", "League One", -400), ("E3", "League Two", -500)],
    "SP1": [("SP2", "Segunda División", -225)],
    "D1": [("D2", "2. Bundesliga", -245)],
    "I1": [("I2", "Serie B", -255)],
    "F1": [("F2", "Ligue 2", -240)],
    "SC0": [("SC1", "Scottish Championship", -360)],
}


def pais_grupo(codigo):
    return "E0" if codigo in ("E0", "E1") else codigo


def fuentes_pais(codigo):
    """Configuración de ligas principales y auxiliares del mismo país."""
    grupo = pais_grupo(codigo)
    principales = {v["codigo"]: v for v in LIGAS.values()
                   if pais_grupo(v["codigo"]) == grupo}
    for cod, nombre, fuerza in _AUX.get(grupo, []):
        principales[cod] = dict(codigo=cod, nombre=nombre, fuente="csv", europa=True, fuerza=fuerza)
    return principales


def _titulo(texto):
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", texto))


# Títulos completos y específicos para resolver cambios de identificador del proveedor.
_TITULOS = {
    ("E0", "Carabao Cup / EFL Cup"): ("EFL Cup", "Carabao Cup", "England EFL Cup"),
    ("E0", "FA Cup"): ("FA Cup", "England FA Cup"),
    ("E0", "Community Shield"): ("FA Community Shield", "Community Shield"),
    ("SP1", "Copa del Rey"): ("Copa del Rey", "Spain Copa del Rey"),
    ("SP1", "Supercopa de España"): ("Supercopa de España", "Spanish Super Cup", "Spain Super Cup"),
    ("D1", "DFB-Pokal"): ("DFB-Pokal", "German Cup"),
    ("D1", "Supercopa de Alemania"): ("German Super Cup", "DFL Supercup"),
    ("I1", "Coppa Italia"): ("Coppa Italia",),
    ("I1", "Supercoppa Italiana"): ("Supercoppa Italiana", "Italian Super Cup"),
    ("F1", "Coupe de France"): ("Coupe de France",),
    ("F1", "Trophée des Champions"): ("Trophée des Champions", "French Super Cup"),
    ("P1", "Taça de Portugal"): ("Taça de Portugal", "Portugal Cup"),
    ("P1", "Taça da Liga"): ("Taça da Liga", "Portuguese League Cup"),
    ("P1", "Supertaça de Portugal"): ("Supertaça de Portugal", "Portuguese Super Cup"),
    ("T1", "Türkiye Kupası"): ("Turkish Cup", "Türkiye Kupası"),
    ("N1", "KNVB Beker"): ("KNVB Beker", "Dutch Cup"),
    ("N1", "Johan Cruyff Shield"): ("Johan Cruyff Shield",),
    ("B1", "Copa de Bélgica"): ("Belgian Cup", "Croky Cup"),
    ("B1", "Supercopa de Bélgica"): ("Belgian Super Cup",),
    ("T1", "Supercopa de Turquía"): ("Turkish Super Cup",),
    ("SC0", "Scottish Cup"): ("Scottish Cup",),
    ("SC0", "Scottish League Cup"): ("Scottish League Cup",),
    ("G1", "Copa de Grecia"): ("Greek Cup",),
    ("G1", "Supercopa de Grecia"): ("Greek Super Cup",),
    ("BRA", "Copa do Brasil"): ("Copa do Brasil", "Brazil Cup"),
    ("BRA", "Supercopa do Brasil"): ("Supercopa do Brasil", "Brazilian Super Cup"),
    ("ARG", "Copa Argentina"): ("Copa Argentina",),
    ("ARG", "Supercopa Argentina"): ("Supercopa Argentina", "Argentine Super Cup"),
    ("JPN", "Copa del Emperador"): ("Emperor's Cup", "Japan Emperor's Cup"),
    ("JPN", "J League Cup"): ("J League Cup", "J.League Cup"),
    ("JPN", "Japanese Super Cup"): ("Japanese Super Cup", "Japan Super Cup"),
    ("USA", "US Open Cup"): ("US Open Cup", "US Lamar Hunt Open Cup"),
    ("USA", "MLS Cup"): ("MLS Cup",),
    ("PER", "Copa Bicentenario"): ("Copa Bicentenario", "Peru Copa Bicentenario"),
    ("PER", "Supercopa de Perú"): ("Peruvian Super Cup", "Supercopa Peruana"),
    ("CHN", "Copa de China"): ("Chinese FA Cup", "China FA Cup"),
    ("CHN", "Supercopa de China"): ("Chinese Super Cup",),
}


def resolver_copa(codigo, nombre, deportes):
    """Resuelve solo una copa del país presente en el catálogo del proveedor."""
    candidatos = _COPAS.get(pais_grupo(codigo), {}).get(nombre, ())
    if not candidatos or not isinstance(deportes, list):
        return None
    disponibles = {d["key"]: d for d in deportes if isinstance(d, dict)
                   and str(d.get("key", "")).startswith("soccer_")}
    for clave in candidatos:
        if clave in disponibles:
            return clave
    titulos = {_titulo(t) for t in _TITULOS.get((pais_grupo(codigo), nombre), ())}
    coincidencias = [k for k, d in disponibles.items() if _titulo(d.get("title", "")) in titulos]
    return coincidencias[0] if len(coincidencias) == 1 else None


def fuente_equipo(con, equipo, codigos):
    """Categoría del partido doméstico más reciente registrado para el equipo."""
    codigos = list(codigos)
    if not codigos or not equipo:
        return None
    marcas = ",".join("?" for _ in codigos)
    filas = con.execute(
        f"SELECT competicion, MAX(fecha) AS ultima FROM partidos "
        f"WHERE competicion IN ({marcas}) AND (local=? OR visita=?) "
        "AND goles_l IS NOT NULL AND goles_v IS NOT NULL GROUP BY competicion ORDER BY ultima DESC",
        [*codigos, equipo, equipo],
    ).fetchall()
    if not filas:
        return None
    mejores = [r[0] for r in filas if r[1] == filas[0][1]]
    return next((c for c in codigos if c in mejores), None)
