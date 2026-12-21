"""Ingeniería de características SIN fuga de información: las features de cada partido
se calculan con el estado previo y recién después se actualiza el estado."""
import math

import numpy as np
import pandas as pd

from .config import ELO_A_LOG
from .elo_system import EloSystem

FEATS = ["elo_diff", "att_diff", "def_diff", "sot_diff", "cor_diff", "form_diff", "rest_diff"]


def _f(r, k):
    v = r.get(k, np.nan)
    try:
        return np.nan if v is None else float(v)
    except (TypeError, ValueError):
        return np.nan


def _media(vals):
    v = [x for x in vals if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


class Estado:
    """Estado acumulado por equipo de UNA liga (EWMA local/visita, Elo, forma, descanso)."""

    def __init__(self, alpha=0.25, elo=None):
        self.alpha = alpha
        self.elo = elo or EloSystem()
        self.ewma, self.n, self.pts, self.last = {}, {}, {}, {}

    def valor(self, t, lado, stat):
        return self.ewma.get((t, lado, stat), np.nan)

    def features(self, h, a, fecha):
        def diff(s):
            x = self.valor(h, "H", s) - self.valor(a, "A", s)
            return 0.0 if np.isnan(x) else x

        def descanso(t):
            l = self.last.get(t)
            return min((fecha - l).days, 14) if l is not None else 7

        return {
            "elo_diff": self.elo.rating(h) - self.elo.rating(a),
            "att_diff": diff("GF"), "def_diff": diff("GC"), "sot_diff": diff("ST"), "cor_diff": diff("C"),
            "form_diff": sum(self.pts.get(h, [])[-5:]) - sum(self.pts.get(a, [])[-5:]),
            "rest_diff": descanso(h) - descanso(a),
            "n_prev": min(self.n.get(h, 0), self.n.get(a, 0)),
        }

    def esperado_conteo(self, h, a, favor, contra):
        return (_media([self.valor(h, "H", favor), self.valor(a, "A", contra)]),
                _media([self.valor(a, "A", favor), self.valor(h, "H", contra)]))

    def update(self, r):
        h, a = r["HomeTeam"], r["AwayTeam"]
        gl, gv = float(r["FTHG"]), float(r["FTAG"])
        # F/Y/R = faltas, amarillas y rojas del propio equipo; FA/YA/RA = las del rival en esos partidos
        vh = {"GF": gl, "GC": gv, "ST": _f(r, "HST"), "STA": _f(r, "AST"), "C": _f(r, "HC"), "CA": _f(r, "AC"),
              "F": _f(r, "HF"), "FA": _f(r, "AF"), "Y": _f(r, "HY"), "YA": _f(r, "AY"),
              "R": _f(r, "HR"), "RA": _f(r, "AR")}
        va = {"GF": gv, "GC": gl, "ST": _f(r, "AST"), "STA": _f(r, "HST"), "C": _f(r, "AC"), "CA": _f(r, "HC"),
              "F": _f(r, "AF"), "FA": _f(r, "HF"), "Y": _f(r, "AY"), "YA": _f(r, "HY"),
              "R": _f(r, "AR"), "RA": _f(r, "HR")}
        for t, lado, vals in ((h, "H", vh), (a, "A", va)):
            for s, v in vals.items():
                if np.isnan(v):
                    continue
                old = self.valor(t, lado, s)
                self.ewma[(t, lado, s)] = v if np.isnan(old) else self.alpha * v + (1 - self.alpha) * old
        self.elo.update(h, a, gl, gv)
        ph, pa = {"H": (3, 0), "D": (1, 1), "A": (0, 3)}[r["FTR"]]
        self.pts.setdefault(h, []).append(ph)
        self.pts.setdefault(a, []).append(pa)
        self.last[h] = self.last[a] = r["Date"]
        self.n[h] = self.n.get(h, 0) + 1
        self.n[a] = self.n.get(a, 0) + 1


def esperado_conteo_cruzado(est_h, est_a, h, a, favor, contra):
    """Conteo esperado (córners, tiros) cuando local y visita vienen de ligas distintas."""
    return (_media([est_h.valor(h, "H", favor), est_a.valor(a, "A", contra)]),
            _media([est_a.valor(a, "A", favor), est_h.valor(h, "H", contra)]))


def capacidades(df, minimo=100):
    """Qué estadísticas permite el archivo de la liga (datos reales, no suposiciones).
    Brasil, Argentina, Japón, China y EE. UU. no traen ninguna -> modo básico (ganador y goles)."""
    def ok(*cols):
        return all(c in df.columns and df[c].notna().sum() >= minimo for c in cols)
    return {"corners": ok("HC", "AC"), "tiros": ok("HST", "AST"), "faltas": ok("HF", "AF"),
            "tarjetas": ok("HY", "AY"), "rojas": ok("HR", "AR")}


# ------------------------ Ascendidos (equipos nuevos en la liga) ------------------------
MIN_ASCENDIDOS = 6          # mínimo de equipos-temporada observados para fiarse del perfil medio


def _temporadas_completas(df):
    """Temporadas con al menos el 80 % de los partidos de una temporada típica (excluye la actual a medias)."""
    if "Season" not in df.columns or df["Season"].isna().all():
        return [], {}
    cuenta = df.dropna(subset=["Season"]).groupby(df["Season"].astype(str)).size()
    tipica = float(cuenta.median())
    return [t for t in sorted(cuenta.index) if cuenta[t] >= 0.8 * tipica], cuenta.to_dict()


def nuevos_por_temporada(df):
    """dict temporada -> equipos que juegan esa temporada y no jugaron la inmediatamente anterior de la base."""
    if "Season" not in df.columns or df["Season"].isna().all():
        return {}
    d = df.dropna(subset=["Season"]).assign(_s=lambda x: x["Season"].astype(str))
    temps = sorted(d["_s"].unique())
    eq = {t: set(d.loc[d["_s"] == t, "HomeTeam"]) | set(d.loc[d["_s"] == t, "AwayTeam"]) for t in temps}
    return {cur: eq[cur] - eq[prev] for prev, cur in zip(temps[:-1], temps[1:])}


def equipos_nuevos(df):
    """Equipos de la temporada más reciente de df que no jugaron la anterior (ascendidos o que vuelven)."""
    nz = nuevos_por_temporada(df)
    if not nz:
        return set()
    return nz[sorted(nz)[-1]]


def prior_ascendidos(df, min_partidos=10):
    """Perfil medio (ataque0, defensa0, n) de un equipo en su 1ª temporada tras no jugar la anterior, medido en
    temporadas COMPLETAS ya terminadas (y con la anterior también completa): log(goles a favor / media de liga) y
    -log(goles en contra / media de liga). Es la misma escala que los parámetros de Dixon-Coles (defensa positiva =
    buena). n = equipos-temporada usados."""
    if "Season" not in df.columns or df["Season"].isna().all():
        return 0.0, 0.0, 0
    completas = set(_temporadas_completas(df)[0])
    nz = nuevos_por_temporada(df)
    d = df.dropna(subset=["Season"]).assign(_s=lambda x: x["Season"].astype(str))
    temps = sorted(d["_s"].unique())
    la, ld = [], []
    for prev, cur in zip(temps[:-1], temps[1:]):
        if cur not in completas or prev not in completas:
            continue
        ds = d[d["_s"] == cur]
        media = (ds["FTHG"].sum() + ds["FTAG"].sum()) / (2 * len(ds))
        for t in nz.get(cur, ()):
            h, a = ds[ds["HomeTeam"] == t], ds[ds["AwayTeam"] == t]
            n = len(h) + len(a)
            if n < min_partidos:
                continue
            gf, gc = (h["FTHG"].sum() + a["FTAG"].sum()) / n, (h["FTAG"].sum() + a["FTHG"].sum()) / n
            if gf > 0 and gc > 0 and media > 0:
                la.append(math.log(gf / media))
                ld.append(-math.log(gc / media))
    if not la:
        return 0.0, 0.0, 0
    return float(np.mean(la)), float(np.mean(ld)), len(la)



def _elo_ascendidos(est, pasado, nuevos, equipos_temp):
    """Al empezar una temporada, los equipos que no jugaron la anterior parten del Elo medio de la liga más el
    desplazamiento que corresponde al perfil medio de ascendidos (medido solo con el pasado; acotado a [-250, +50])."""
    att0, dfn0, n = prior_ascendidos(pasado)
    if n < MIN_ASCENDIDOS:
        return
    desplazamiento = float(np.clip((att0 + dfn0) / (2 * ELO_A_LOG), -250, 50))
    base = [est.elo.rating(t) for t in equipos_temp - nuevos]
    base = float(np.mean(base)) if base else est.elo.inicial
    for t in nuevos:
        est.elo.ratings[t] = base + desplazamiento


def construir_features(df):
    """Recorre el historial en orden cronológico. Devuelve (DataFrame de features, Estado final)."""
    est, filas = Estado(), []
    nz = nuevos_por_temporada(df)
    temp_actual = None
    for i, r in enumerate(df.to_dict("records")):
        s = r.get("Season")
        s = None if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
        if s is not None and s != temp_actual:
            if temp_actual is not None and nz.get(s):
                m = df["Season"].astype(str) == s
                eq = set(df.loc[m, "HomeTeam"]) | set(df.loc[m, "AwayTeam"])
                _elo_ascendidos(est, df.iloc[:i], nz[s], eq)
            temp_actual = s
        filas.append(est.features(r["HomeTeam"], r["AwayTeam"], r["Date"]))  # ANTES de actualizar
        est.update(r)
    return pd.DataFrame(filas, index=df.index), est


def arbitros_vigentes(df, dias=450, minimo=3):
    """Árbitros con partidos recientes en la liga, ordenados por número de partidos."""
    if "Referee" not in df.columns:
        return []
    d = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=dias)]
    c = d["Referee"].dropna().value_counts()
    return [a for a, n in c.items() if n >= minimo]


def factor_arbitro(df, arbitro, cols, k=20):
    """Multiplicador del árbitro sobre el total de un conteo (p. ej. cols=('HY','AY')): media del árbitro frente a
    la media de la liga, encogida hacia 1 con k partidos de peso (heurística: valida k con un backtest).
    Devuelve (factor, nº de partidos del árbitro)."""
    if not arbitro or "Referee" not in df.columns or any(c not in df.columns for c in cols):
        return 1.0, 0
    d = df.dropna(subset=list(cols))
    tot = d[cols[0]] + d[cols[1]]
    media_liga = tot.mean()
    m = d["Referee"] == arbitro
    n = int(m.sum())
    if n == 0 or not media_liga > 0:
        return 1.0, 0
    return float(((n * tot[m].mean() + k * media_liga) / (n + k)) / media_liga), n
