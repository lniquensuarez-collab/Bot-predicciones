"""Ingeniería de características SIN fuga de información: las features de cada partido
se calculan con el estado previo y recién después se actualiza el estado."""
import numpy as np
import pandas as pd

from .elo_system import EloSystem

FEATS = [
    "elo_diff", "elo_mean", "att_diff", "def_diff", "xg_diff", "xga_diff",
    "sot_diff", "cor_diff", "dom_diff", "luck_xg_diff", "volatilidad_goles",
    "form_diff", "momentum_diff", "h2h_diff", "rest_diff",
]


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
    """Estado acumulado por equipo de UNA liga (EWMA híbrida local/visita + global, Elo, forma, descanso)."""

    def __init__(self, alpha=0.25, peso_lado=0.70, elo=None):
        self.alpha = alpha
        self.peso_lado = peso_lado
        self.elo = elo or EloSystem()
        self.ewma, self.n, self.pts, self.last = {}, {}, {}, {}
        self.h2h = {}                      # Historial de enfrentamientos directos (H2H) sin fuga
        self.g_sum, self.g_count = {}, {}  # Para promedios globales de la liga
        self.ref_stats = {}                # Estadísticas acumuladas por árbitro
        self.temporada_actual = None

    def arbitros_disponibles(self, min_partidos=3):
        return sorted(k for k, v in self.ref_stats.items() if v["n"] >= min_partidos)

    def factor_arbitro(self, arbitro, prior_n=10.0):
        """Multiplicador bayesiano de rigor arbitral (faltas, amarillas, rojas) respecto a la media de la liga."""
        if not arbitro or arbitro not in self.ref_stats:
            return {"faltas": 1.0, "amarillas": 1.0, "rojas": 1.0, "partidos": 0}
        st = self.ref_stats[arbitro]
        out = {"partidos": int(st["n"])}
        for clave, stat in (("faltas", "F"), ("amarillas", "Y"), ("rojas", "R")):
            n_s = st[f"n_{stat}"]
            tot_liga = self.g_sum.get(("H", stat), 0.0) + self.g_sum.get(("A", stat), 0.0)
            cnt_liga = max(1, min(self.g_count.get(("H", stat), 0), self.g_count.get(("A", stat), 0)))
            mu_liga = tot_liga / cnt_liga if cnt_liga > 0 else 0.0
            if n_s > 0 and mu_liga > 1e-6:
                media_arb = (st[stat] + prior_n * mu_liga) / (n_s + prior_n)
                out[clave] = float(np.clip(media_arb / mu_liga, 0.65, 1.50))
            else:
                out[clave] = 1.0
        return out

    def valor(self, t, lado, stat):
        """Combina EWMA específica de lado (H/A) con EWMA general del equipo (ALL) para reducir varianza."""
        v_lado = self.ewma.get((t, lado, stat), np.nan)
        v_all = self.ewma.get((t, "ALL", stat), np.nan)
        if not np.isnan(v_lado) and not np.isnan(v_all):
            return self.peso_lado * v_lado + (1.0 - self.peso_lado) * v_all
        return v_lado if not np.isnan(v_lado) else v_all

    def media_liga(self, lado, stat):
        c = self.g_count.get((lado, stat), 0)
        return self.g_sum.get((lado, stat), 0.0) / c if c > 0 else np.nan

    def resumen_xg(self, t):
        """Devuelve promedios recientes (EWMA global) de xGF, xGA, GF, GC y el diferencial de suerte (GF - xGF)."""
        xgf = self.ewma.get((t, "ALL", "xGF"), np.nan)
        xga = self.ewma.get((t, "ALL", "xGA"), np.nan)
        gf = self.ewma.get((t, "ALL", "GF"), np.nan)
        gc = self.ewma.get((t, "ALL", "GC"), np.nan)
        suerte = (gf - xgf) if (not np.isnan(gf) and not np.isnan(xgf)) else 0.0
        return {"xGF": xgf, "xGA": xga, "GF": gf, "GC": gc, "suerte": float(suerte)}

    def features(self, h, a, fecha):
        def _val_imputado(eq, lado, s):
            v = self.valor(eq, lado, s)
            if np.isnan(v):
                v = self.g_sum.get((lado, s), 0.0) / max(1, self.g_count.get((lado, s), 0))
            return float(0.0 if np.isnan(v) else v)

        def diff(s):
            return _val_imputado(h, "H", s) - _val_imputado(a, "A", s)

        def descanso(t):
            l = self.last.get(t)
            return min((fecha - l).days, 14) if l is not None else 7

        def _momentum(t):
            p = self.pts.get(t, [])
            if len(p) < 3:
                return 0.0
            corta = float(np.mean(p[-3:]))
            larga = float(np.mean(p[-12:]))
            return corta - larga

        elo_h, elo_a = self.elo.rating(h), self.elo.rating(a)
        gf_h, gc_h = _val_imputado(h, "H", "GF"), _val_imputado(h, "H", "GC")
        gf_a, gc_a = _val_imputado(a, "A", "GF"), _val_imputado(a, "A", "GC")
        xgf_h = _val_imputado(h, "H", "xGF")
        xgf_a = _val_imputado(a, "A", "xGF")

        # Dominio territorial y amenaza a balón parado (Tiros a puerta + Córners a favor vs concedidos)
        dom_h = (_val_imputado(h, "H", "ST") + 0.65 * _val_imputado(h, "H", "C")) - (
            _val_imputado(h, "H", "STA") + 0.65 * _val_imputado(h, "H", "CA")
        )
        dom_a = (_val_imputado(a, "A", "ST") + 0.65 * _val_imputado(a, "A", "C")) - (
            _val_imputado(a, "A", "STA") + 0.65 * _val_imputado(a, "A", "CA")
        )

        # Enfrentamientos directos (H2H) con suavizado bayesiano (prior = 3 partidos)
        par_key = tuple(sorted((h, a)))
        reg_h2h = self.h2h.get(par_key, {"n": 0, h: 0.0, a: 0.0})
        h2h_diff = float((reg_h2h.get(h, 0.0) - reg_h2h.get(a, 0.0)) / (reg_h2h.get("n", 0) + 3.0))

        return {
            "elo_diff": elo_h - elo_a,
            "elo_mean": 0.5 * (elo_h + elo_a) - 1500.0,
            "att_diff": gf_h - gf_a,
            "def_diff": gc_h - gc_a,
            "xg_diff": diff("xGF"),
            "xga_diff": diff("xGA"),
            "sot_diff": diff("ST"),
            "cor_diff": diff("C"),
            "dom_diff": dom_h - dom_a,
            "luck_xg_diff": ((gf_h - self.valor(h, "H", "xGF")) if not np.isnan(self.valor(h, "H", "xGF")) else 0.0)
                            - ((gf_a - self.valor(a, "A", "xGF")) if not np.isnan(self.valor(a, "A", "xGF")) else 0.0),
            "volatilidad_goles": 0.5 * (gf_h + gc_h + gf_a + gc_a),
            "form_diff": sum(self.pts.get(h, [])[-5:]) - sum(self.pts.get(a, [])[-5:]),
            "momentum_diff": _momentum(h) - _momentum(a),
            "h2h_diff": h2h_diff,
            "rest_diff": descanso(h) - descanso(a),
            "n_prev": min(self.n.get(h, 0), self.n.get(a, 0)),
        }

    def esperado_conteo(self, h, a, favor, contra):
        return esperado_conteo_cruzado(self, self, h, a, favor, contra)

    def update(self, r):
        temp = r.get("Season") or r.get("temporada")
        if temp is not None:
            if self.temporada_actual is not None and temp != self.temporada_actual:
                self.elo.regresion_temporada()
            self.temporada_actual = temp

        h, a = r["HomeTeam"], r["AwayTeam"]
        gl, gv = float(r["FTHG"]), float(r["FTAG"])
        xgh, xga = _f(r, "xGH"), _f(r, "xGA")
        vh = {"GF": gl, "GC": gv, "xGF": xgh, "xGA": xga,
              "ST": _f(r, "HST"), "STA": _f(r, "AST"), "C": _f(r, "HC"), "CA": _f(r, "AC"),
              "F": _f(r, "HF"), "FA": _f(r, "AF"), "Y": _f(r, "HY"), "YA": _f(r, "AY"), "R": _f(r, "HR"), "RA": _f(r, "AR")}
        va = {"GF": gv, "GC": gl, "xGF": xga, "xGA": xgh,
              "ST": _f(r, "AST"), "STA": _f(r, "HST"), "C": _f(r, "AC"), "CA": _f(r, "HC"),
              "F": _f(r, "AF"), "FA": _f(r, "HF"), "Y": _f(r, "AY"), "YA": _f(r, "HY"), "R": _f(r, "AR"), "RA": _f(r, "HR")}

        for t, lado, vals in ((h, "H", vh), (a, "A", va)):
            for s, v in vals.items():
                if np.isnan(v):
                    continue
                old = self.ewma.get((t, lado, s), np.nan)
                self.ewma[(t, lado, s)] = v if np.isnan(old) else self.alpha * v + (1 - self.alpha) * old

                old_all = self.ewma.get((t, "ALL", s), np.nan)
                self.ewma[(t, "ALL", s)] = v if np.isnan(old_all) else self.alpha * v + (1 - self.alpha) * old_all

                # Actualizar promedios globales
                self.g_sum[(lado, s)] = self.g_sum.get((lado, s), 0.0) + v
                self.g_count[(lado, s)] = self.g_count.get((lado, s), 0) + 1

        ref = r.get("Referee") or r.get("arbitro")
        if isinstance(ref, str) and ref.strip() and ref.strip().lower() != "nan":
            ref = ref.strip()
            rs = self.ref_stats.setdefault(ref, {"n": 0, "F": 0.0, "n_F": 0, "Y": 0.0, "n_Y": 0, "R": 0.0, "n_R": 0})
            rs["n"] += 1
            for s_k, c_h, c_a in (("F", "HF", "AF"), ("Y", "HY", "AY"), ("R", "HR", "AR")):
                v_tot = _f(r, c_h) + _f(r, c_a)
                if not np.isnan(v_tot):
                    rs[s_k] += v_tot
                    rs[f"n_{s_k}"] += 1

        neutral = r.get("neutral", 0) == 1
        self.elo.update(h, a, gl, gv, xg_l=xgh, xg_v=xga, neutral=neutral)
        ph, pa = {"H": (3, 0), "D": (1, 1), "A": (0, 3)}[r["FTR"]]
        self.pts.setdefault(h, []).append(ph)
        self.pts.setdefault(a, []).append(pa)
        par_key = tuple(sorted((h, a)))
        reg_h2h = self.h2h.setdefault(par_key, {"n": 0})
        reg_h2h["n"] = reg_h2h.get("n", 0) + 1
        reg_h2h[h] = 0.85 * reg_h2h.get(h, 0.0) + float(ph)
        reg_h2h[a] = 0.85 * reg_h2h.get(a, 0.0) + float(pa)
        self.last[h] = self.last[a] = r["Date"]
        self.n[h] = self.n.get(h, 0) + 1
        self.n[a] = self.n.get(a, 0) + 1


def esperado_conteo_cruzado(est_h, est_a, h, a, favor, contra):
    """Conteo esperado combinando EWMA de creación propia y concesión del rival."""
    eh = _media([est_h.valor(h, "H", favor), est_a.valor(a, "A", contra)])
    ea = _media([est_a.valor(a, "A", favor), est_h.valor(h, "H", contra)])
    return eh, ea


def construir_features(df, alpha=0.25):
    """Todos los partidos de un día usan el estado anterior a ese día."""
    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Los partidos deben estar ordenados por fecha")
    est = Estado(alpha=alpha)
    filas = []
    for fecha, grupo in df.groupby(df["Date"].dt.normalize(), sort=False):
        registros = grupo.to_dict("records")
        for r in registros:
            filas.append(est.features(r["HomeTeam"], r["AwayTeam"], fecha))
        for r in registros:
            est.update(r)
    return pd.DataFrame(filas, index=df.index), est


def capacidades(df, min_partidos=30):
    """Detecta qué mercados estadísticos secundarios tienen suficientes datos reales en la liga."""
    def tiene(c1, c2):
        return (c1 in df.columns and c2 in df.columns
                and int(df[c1].notna().sum()) >= min_partidos
                and int(df[c2].notna().sum()) >= min_partidos)

    return {
        "corners": tiene("HC", "AC"),
        "tiros": tiene("HST", "AST"),
        "faltas": tiene("HF", "AF"),
        "tarjetas": tiene("HY", "AY"),
        "rojas": tiene("HR", "AR"),
    }
