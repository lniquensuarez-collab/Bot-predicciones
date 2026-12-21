"""Modelos: Dixon-Coles (con gradiente analítico), clasificador logístico y mercados derivados."""
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom, poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    ALTITUD_PERU,
    ALTITUD_SELECCIONES,
    CALOR_NORTE_PERU,
    CALOR_SELECCIONES,
    COMPETENCIAS_FIFA,
    ELO_A_LOG,
    EQUIPOS_INVITADOS,
    LIGAS,
    RANKING_FIFA_PUNTOS,
)
from .elo_system import prob_cruzada
from .features import FEATS

MAX_GOLES = 8
ETIQ = {"H": 0, "D": 1, "A": 2}


# ----------------------------- Dixon-Coles -----------------------------------
def preparar_dc(df, fecha_ref, half_life, reg=0.5, peso_xg=0.0):
    """Función objetivo (valor + gradiente analítico). Parámetros: ataque(n), defensa(n), ventaja local,
    rho (marcadores bajos) y c (intercepto = nivel de goles de la liga).
    Si existen xGH/xGA post-partido, suaviza los goles observados (65% goles + 35% xG) para reducir el factor suerte."""
    dias = (fecha_ref - df["Date"]).dt.days.to_numpy(float).clip(min=0)
    w = np.exp(-np.log(2) / half_life * dias)
    d = df[w > 1e-4]
    w = w[w > 1e-4]

    equipos = sorted(set(d["HomeTeam"]) | set(d["AwayTeam"]))
    idx = {t: i for i, t in enumerate(equipos)}
    n = len(equipos)
    hi, ai = d["HomeTeam"].map(idx).to_numpy(), d["AwayTeam"].map(idx).to_numpy()
    x_gol, y_gol = d["FTHG"].to_numpy(float), d["FTAG"].to_numpy(float)
    m00, m01 = (x_gol == 0) & (y_gol == 0), (x_gol == 0) & (y_gol == 1)
    m10, m11 = (x_gol == 1) & (y_gol == 0), (x_gol == 1) & (y_gol == 1)

    if peso_xg > 0 and "xGH" in d.columns and "xGA" in d.columns:
        xgh = pd.to_numeric(d["xGH"], errors="coerce").to_numpy(float)
        xga = pd.to_numeric(d["xGA"], errors="coerce").to_numpy(float)
        ok_xg = ~np.isnan(xgh) & ~np.isnan(xga)
        x = np.where(ok_xg, (1.0 - peso_xg) * x_gol + peso_xg * xgh, x_gol)
        y = np.where(ok_xg, (1.0 - peso_xg) * y_gol + peso_xg * xga, y_gol)
    else:
        x, y = x_gol, y_gol

    localia = (1.0 - d["neutral"].fillna(0).to_numpy(float)) if "neutral" in d else np.ones(len(d))
    lgx, lgy = gammaln(x + 1), gammaln(y + 1)

    def fun(p):
        att = p[:n] - p[:n].mean()
        dfn = p[n:2 * n] - p[n:2 * n].mean()
        ha, rho, c = p[2 * n], p[2 * n + 1], p[2 * n + 2]
        lam = np.exp(c + ha * localia + att[hi] - dfn[ai])
        mu = np.exp(c + att[ai] - dfn[hi])
        tau = np.ones_like(lam)
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
        tau[m01] = 1 + lam[m01] * rho
        tau[m10] = 1 + mu[m10] * rho
        tau[m11] = 1 - rho
        # Extensión diferenciable de log(tau) fuera del dominio válido.
        eps = 1e-4
        segura = np.maximum(tau, eps)
        z = np.minimum((tau - eps) / eps, 0.0)
        log_tau = np.log(segura) + z - 0.5 * z**2
        inv_tau = np.where(tau >= eps, 1.0 / segura, (1.0 - z) / eps)
        ll = log_tau + x * np.log(lam) - lam - lgx + y * np.log(mu) - mu - lgy
        val = -(w * ll).sum() + reg * (att @ att + dfn @ dfn)

        tl, tm, tr = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
        tl[m00] = -lam[m00] * mu[m00] * rho * inv_tau[m00]
        tm[m00] = tl[m00]
        tr[m00] = -lam[m00] * mu[m00] * inv_tau[m00]
        tl[m01] = lam[m01] * rho * inv_tau[m01]
        tr[m01] = lam[m01] * inv_tau[m01]
        tm[m10] = mu[m10] * rho * inv_tau[m10]
        tr[m10] = mu[m10] * inv_tau[m10]
        tr[m11] = -inv_tau[m11]
        gl, gm = w * (x - lam + tl), w * (y - mu + tm)
        g_att = -(np.bincount(hi, gl, n) + np.bincount(ai, gm, n)) + 2 * reg * att
        g_dfn = (np.bincount(ai, gl, n) + np.bincount(hi, gm, n)) + 2 * reg * dfn
        g_att -= g_att.mean()
        g_dfn -= g_dfn.mean()
        grad = np.concatenate([g_att, g_dfn, [-(gl * localia).sum(), -(w * tr).sum(), -(gl.sum() + gm.sum())]])
        return val, grad

    p0 = np.zeros(2 * n + 3)
    p0[2 * n] = 0.2
    p0[2 * n + 2] = math.log(max(0.3, float(np.average((x + y) / 2, weights=w))))
    bounds = [(None, None)] * (2 * n + 1) + [(-0.3, 0.3), (None, None)]
    if not np.any(localia):
        p0[2 * n] = 0.0
        bounds[2 * n] = (0.0, 0.0)
    return fun, p0, bounds, equipos


def ajustar_dc(df, fecha_ref, half_life, reg=0.5, p0_prev=None):
    fun, p0, bounds, equipos = preparar_dc(df, fecha_ref, half_life, reg)
    n = len(equipos)
    if p0_prev is not None:
        p0[:n] = [p0_prev["att"].get(t, 0.0) for t in equipos]
        p0[n:2 * n] = [p0_prev["dfn"].get(t, 0.0) for t in equipos]
        p0[2 * n] = float(p0_prev.get("ha", p0[2 * n]))
        p0[2 * n + 1] = float(np.clip(p0_prev.get("rho", 0.0), -0.29, 0.29))
        p0[2 * n + 2] = float(p0_prev.get("c", p0[2 * n + 2]))
    resultado = minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    if not resultado.success:
        resultado = minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                             options={"maxiter": 1000, "maxls": 40})
    if not resultado.success or not np.isfinite(resultado.fun) or not np.isfinite(resultado.x).all():
        raise RuntimeError("Dixon-Coles no convergió. Revisa los datos y el ajuste.")
    p = resultado.x
    att, dfn = p[:n] - p[:n].mean(), p[n:2 * n] - p[n:2 * n].mean()
    return {"att": dict(zip(equipos, att)), "dfn": dict(zip(equipos, dfn)),
            "ha": float(p[2 * n]), "rho": float(p[2 * n + 1]), "c": float(p[2 * n + 2])}


def ajuste_altura_peru(h, a):
    """Calcula el ajuste fisiológico por diferencial de altitud (Altura vs Llano) en clubes peruanos."""
    if h not in ALTITUD_PERU and a not in ALTITUD_PERU:
        return {"activo": False, "msnm_h": 0, "msnm_a": 0, "mult_h": 1.0, "mult_a": 1.0, "resumen": ""}
    mh = int(ALTITUD_PERU.get(h, 150))
    ma = int(ALTITUD_PERU.get(a, 150))
    if mh >= 1800 and ma < 1000:
        f = np.clip((mh - 1500.0) / 2000.0, 0.25, 1.25)
        mult_h = float(1.0 + 0.09 * f)
        mult_a = float(1.0 - 0.11 * f)
        res = (f"🏔️ Altura a favor del local: **{h}** ({mh:,} msnm) recibe a club del Llano "
               f"(**{a}**, {ma:,} msnm) → Ataque local `+{ (mult_h - 1) * 100:.1f}%`, Visita `{(mult_a - 1) * 100:.1f}%`.")
        return {"activo": True, "msnm_h": mh, "msnm_a": ma, "mult_h": mult_h, "mult_a": mult_a, "resumen": res}
    if mh >= 2200 and ma >= 2200:
        mult_h, mult_a = 0.95, 1.06
        res = (f"🏔️ Duelo entre clubes de Altura: **{h}** ({mh:,} msnm) vs **{a}** ({ma:,} msnm) → "
               f"Visitante aclimatado (ventaja geográfica neutralizada: local `-5.0%`, visita `+6.0%`).")
        return {"activo": True, "msnm_h": mh, "msnm_a": ma, "mult_h": mult_h, "mult_a": mult_a, "resumen": res}
    if mh < 1000 and ma >= 2200:
        if h in CALOR_NORTE_PERU:
            mult_h, mult_a = 1.07, 0.92
            res = (f"☀️ Calor norteño / Llano: **{h}** ({mh} msnm) recibe a club de Altura (**{a}**, {ma:,} msnm) → "
                   f"Ataque local `+7.0%`, Visita `-8.0%`.")
        else:
            mult_h, mult_a = 1.04, 0.95
            res = (f"🌊 Llano vs Altura: **{h}** ({mh} msnm) recibe a club de Altura (**{a}**, {ma:,} msnm) → "
                   f"Ataque local `+4.0%`, Visita `-5.0%`.")
        return {"activo": True, "msnm_h": mh, "msnm_a": ma, "mult_h": mult_h, "mult_a": mult_a, "resumen": res}
    res = f"🌊 Duelo en el Llano: **{h}** ({mh} msnm) vs **{a}** ({ma} msnm) → Sin diferencial de altitud."
    return {"activo": True, "msnm_h": mh, "msnm_a": ma, "mult_h": 1.0, "mult_a": 1.0, "resumen": res}


def ajuste_contexto_seleccion(h, a, torneo_nombre=None, fase="Grupos", neutral=False):
    """Calcula el ajuste integral para un duelo de Selecciones FIFA:
    1) Diferencial de Puntos del Ranking FIFA (prior bayesiano de jerarquía mundial).
    2) Altitud extrema y clima de sede nacional (El Alto/La Paz, Quito, CDMX, Bogotá/Barranquilla) si no es sede neutral.
    3) Importancia del torneo (Amistoso, Nations League, Eliminatorias, Copa Continental, Mundial) y Fase (Grupos vs Mata-Mata)."""
    es_sel = (h in RANKING_FIFA_PUNTOS or a in RANKING_FIFA_PUNTOS
              or h in ALTITUD_SELECCIONES or a in ALTITUD_SELECCIONES
              or (torneo_nombre in COMPETENCIAS_FIFA))
    if not es_sel:
        return {
            "activo": False, "pts_fifa_h": 0, "pts_fifa_a": 0, "msnm_h": 0, "msnm_a": 0,
            "mult_h": 1.0, "mult_a": 1.0, "mult_tarj": 1.0, "resumen": "", "notas": [],
        }

    pts_h = int(RANKING_FIFA_PUNTOS.get(h, 1380))
    pts_a = int(RANKING_FIFA_PUNTOS.get(a, 1380))
    diff_pts = float(pts_h - pts_a)
    # Suavizado logarítmico por diferencial de Ranking FIFA (acotado a ±16% para complementar al DC y Elo)
    delta_fifa = float(np.clip(diff_pts / 2600.0, -0.15, 0.15))
    mult_h = math.exp(delta_fifa)
    mult_a = math.exp(-delta_fifa)
    notas = [f"🌐 **Ranking FIFA**: **{h}** (`{pts_h} pts`) vs **{a}** (`{pts_a} pts`, dif `{diff_pts:+.0f} pts`)."]

    mh = int(ALTITUD_SELECCIONES.get(h, 120)) if not neutral else 120
    ma = int(ALTITUD_SELECCIONES.get(a, 120))
    if not neutral:
        if mh >= 2000 and ma < 1200:
            f = float(np.clip((mh - 1400.0) / 2200.0, 0.25, 1.30))
            m_alt_h = 1.0 + 0.11 * f
            m_alt_a = 1.0 - 0.13 * f
            mult_h *= m_alt_h
            mult_a *= m_alt_a
            notas.append(
                f"🏔️ **Altura de Eliminatoria**: **{h}** ({mh:,} msnm) recibe a selección de llano (**{a}**, {ma} msnm) "
                f"→ Ataque local `+{(m_alt_h - 1) * 100:.1f}%`, Visita `{(m_alt_a - 1) * 100:.1f}%`."
            )
        elif mh >= 2000 and ma >= 2000:
            mult_h *= 0.96
            mult_a *= 1.05
            notas.append(
                f"🏔️ **Duelo Andino de Altura**: **{h}** ({mh:,} msnm) vs **{a}** ({ma:,} msnm) → Rival aclimatado."
            )
        elif h in CALOR_SELECCIONES and ma >= 2200:
            mult_h *= 1.05
            mult_a *= 0.94
            notas.append(f"☀️ **Calor / Humedad Local**: **{h}** recibe a selección de altura (**{a}**).")
    else:
        notas.append("🏟️ **Sede Neutral**: Sin ventaja geográfica ni de localía.")

    cfg_t = COMPETENCIAS_FIFA.get(torneo_nombre, {}) if torneo_nombre else {}
    mult_gol_t = float(cfg_t.get("mult_goles", 1.0))
    mult_tarj = float(cfg_t.get("mult_tarjetas", 1.0))

    es_matamata = any(k in str(fase).lower() for k in ("mata", "eliminaci", "octavos", "cuartos", "semi", "final", "playoff"))
    if es_matamata:
        # En fase de eliminación directa (Mata-Mata) los equipos arriesgan menos en los 90' (+empates, -goles, +tarjetas)
        mult_gol_t *= 0.91
        mult_tarj *= 1.12
        notas.append("⚔️ **Fase Mata-Mata (Eliminación Directa)**: Mayor cautela táctica en los 90' (`-9%` goles, `+12%` tarjetas).")
    elif torneo_nombre:
        imp = float(cfg_t.get("importancia", 25.0))
        notas.append(f"🏆 **Torneo**: {torneo_nombre} (Factor FIFA `I={imp:.0f}`).")

    mult_h *= mult_gol_t
    mult_a *= mult_gol_t
    return {
        "activo": True,
        "pts_fifa_h": pts_h,
        "pts_fifa_a": pts_a,
        "msnm_h": mh,
        "msnm_a": ma,
        "mult_h": float(mult_h),
        "mult_a": float(mult_a),
        "mult_tarj": float(mult_tarj),
        "es_matamata": es_matamata,
        "resumen": " · ".join(notas),
        "notas": notas,
    }


def probabilidad_clasificacion_matamata(p_fin, h, a, lam, mu):
    """Escenario de partido unico con prorroga y penales 50/50."""
    ph, pd_90, pa = map(float, p_fin)
    # Prorroga de 30 minutos con tasas proporcionales, supuesto sin validar.
    goles = np.arange(10)
    extra = np.outer(poisson.pmf(goles, lam / 3), poisson.pmf(goles, mu / 3))
    extra /= extra.sum()
    eh, ed, ea = probs_1x2(extra)
    p_et_h, p_et_a = pd_90 * eh, pd_90 * ea
    p_pen_h = p_pen_a = pd_90 * ed * 0.5
    clas_h = ph + p_et_h + p_pen_h
    clas_a = pa + p_et_a + p_pen_a
    return {
        "clasifica_h": clas_h, "clasifica_a": clas_a,
        "cuota_justa_clas_h": round(1 / max(clas_h, 1e-9), 2),
        "cuota_justa_clas_a": round(1 / max(clas_a, 1e-9), 2),
        "gana_90_h": ph, "gana_90_a": pa,
        "gana_et_h": p_et_h, "gana_et_a": p_et_a,
        "gana_pen_h": p_pen_h, "gana_pen_a": p_pen_a,
    }


def beneficio_pago_anticipado_2g(M, p_fin):
    raise NotImplementedError("Se requieren secuencias de goles y reglas verificadas de la casa.")


def tasas_dc(m, h, a, neutral=False, torneo_fifa=None, fase_fifa="Grupos", aplicar_altura=False):
    """Equipos sin historial usan 0 = media de la liga. En cancha neutral no hay ventaja de local."""
    ha = 0.0 if neutral else m["ha"]
    lam = math.exp(m["c"] + ha + m["att"].get(h, 0.0) - m["dfn"].get(a, 0.0))
    mu = math.exp(m["c"] + m["att"].get(a, 0.0) - m["dfn"].get(h, 0.0))
    if aplicar_altura and not neutral and (h in ALTITUD_PERU or a in ALTITUD_PERU):
        aj = ajuste_altura_peru(h, a)
        lam *= aj["mult_h"]
        mu *= aj["mult_a"]
    elif torneo_fifa:
        aj_f = ajuste_contexto_seleccion(h, a, torneo_nombre=torneo_fifa, fase=fase_fifa, neutral=neutral)
        if aj_f["activo"]:
            lam *= aj_f["mult_h"]
            mu *= aj_f["mult_a"]
    return lam, mu


def tasas_cruzadas(m_h, m_a, h, a, delta_h, delta_a, neutral=False):
    """Partido entre equipos de ligas distintas (Champions/Europa/Conference).
    delta_* = fuerza de la liga en escala log (puntos Elo * ELO_A_LOG), sumada al ataque y a la defensa.
    Si ambos equipos fueran de la misma liga, los delta se cancelan y da lo mismo que tasas_dc."""
    c = (m_h["c"] + m_a["c"]) / 2
    ha = 0.0 if neutral else m_h["ha"]
    att_h, dfn_h = m_h["att"].get(h, 0.0) + delta_h, m_h["dfn"].get(h, 0.0) + delta_h
    att_a, dfn_a = m_a["att"].get(a, 0.0) + delta_a, m_a["dfn"].get(a, 0.0) + delta_a
    return math.exp(c + ha + att_h - dfn_a), math.exp(c + att_a - dfn_h), (m_h["rho"] + m_a["rho"]) / 2


def matriz(lam, mu, rho, k=MAX_GOLES):
    if not (np.isfinite(lam) and np.isfinite(mu) and lam > 0 and mu > 0 and np.isfinite(rho)):
        raise ValueError("Las tasas deben ser positivas y finitas")
    # Mantener positivas las cuatro correcciones para este encuentro.
    rho = float(np.clip(rho, max(-1 / lam, -1 / mu) + 1e-8,
                        min(1.0, 1 / (lam * mu)) - 1e-8))
    g = np.arange(k + 1)
    M = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    M[0, 0] *= max(1e-6, 1.0 - lam * mu * rho)
    M[0, 1] *= max(1e-6, 1.0 + lam * rho)
    M[1, 0] *= max(1e-6, 1.0 + mu * rho)
    M[1, 1] *= max(1e-6, 1.0 - rho)
    M = np.clip(M, 0.0, None)
    return M / M.sum()


def probs_1x2(M):
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])


def reconciliar_matriz(M, p_1x2):
    """Redistribuye masa por resultado para compartir una matriz entre mercados."""
    p = np.asarray(p_1x2, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("Probabilidades 1X2 inválidas")
    p = p / p.sum()
    base = probs_1x2(M)
    if np.any((base <= 0) & (p > 0)):
        raise ValueError("La matriz no tiene soporte para el resultado solicitado")
    i, j = np.indices(M.shape)
    region = np.where(i > j, 0, np.where(i == j, 1, 2))
    factores = np.divide(p, base, out=np.zeros(3), where=base > 0)
    return M * factores[region]


def mercados_goles(M):
    G = np.add.outer(np.arange(M.shape[0]), np.arange(M.shape[1]))
    btts = M[1:, 1:].sum()
    return {"Over 1.5": M[G > 1].sum(), "Under 1.5": M[G <= 1].sum(),
            "Over 2.5": M[G > 2].sum(), "Under 2.5": M[G <= 2].sum(),
            "Over 3.5": M[G > 3].sum(), "Under 3.5": M[G <= 3].sum(),
            "Ambos marcan (BTTS)": btts, "No BTTS": 1 - btts}


def top_marcadores(M, n=5):
    flat = [(f"{i} - {j}", M[i, j]) for i in range(M.shape[0]) for j in range(M.shape[1])]
    return sorted(flat, key=lambda t: t[1], reverse=True)[:n]


# ------------------------ Clasificador y conteos -----------------------------
class ClasificadorHibrido:
    """Super-clasificador tabular híbrido (55% Regresión Logística L2 + 45% Gradient Boosting Regularizado).
    Combina la calibración global lineal de la Regresión Logística con las interacciones no lineales
    de árboles potenciados por gradiente (estilo LightGBM/XGBoost) sin sobreajustar."""

    def __init__(self, pipe_lr, gbm=None, peso_lr=0.55):
        self.pipe_lr = pipe_lr
        self.gbm = gbm
        self.peso_lr = float(peso_lr)
        self.classes_ = pipe_lr.classes_

    def predict_proba(self, X):
        p_lr = self.pipe_lr.predict_proba(X)
        if self.gbm is None:
            return p_lr
        p_gb = self.gbm.predict_proba(X)
        if p_gb.shape != p_lr.shape:
            return p_lr
        p = self.peso_lr * p_lr + (1.0 - self.peso_lr) * p_gb
        return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


def entrenar_lr(X, y, sample_weight=None):
    pipe_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)).fit(
        X, y, logisticregression__sample_weight=sample_weight
    )
    gbm = None
    clases_unicas = np.unique(y)
    if len(X) >= 120 and len(clases_unicas) == 3:
        try:
            gbm = HistGradientBoostingClassifier(
                max_depth=3,
                max_iter=55,
                learning_rate=0.045,
                l2_regularization=4.0,
                min_samples_leaf=25,
                random_state=42,
            ).fit(X, y, sample_weight=sample_weight)
            if not np.array_equal(gbm.classes_, pipe_lr.classes_):
                gbm = None
        except Exception:
            gbm = None
    return ClasificadorHibrido(pipe_lr, gbm=gbm, peso_lr=0.55)


def predecir_lr(pipe, X):
    out = np.zeros((len(X), 3))
    out[:, pipe.classes_] = pipe.predict_proba(X)
    return out

def entrenar_produccion(df, feats, half_life):
    fecha_ref = df["Date"].max() + pd.Timedelta(days=1)
    dc = ajustar_dc(df, fecha_ref, half_life)
    y = df["FTR"].map(ETIQ).to_numpy()
    ok = (feats["n_prev"] >= 5).to_numpy()
    
    # Decaimiento exponencial idéntico a Dixon-Coles
    dias = (fecha_ref - df.loc[ok, "Date"]).dt.days.to_numpy(float).clip(min=0)
    w = np.exp(-np.log(2) / half_life * dias)
    
    return dc, entrenar_lr(feats.loc[ok, FEATS], y[ok], sample_weight=w)

def dispersion_nb(total, weights=None, min_muestras=15):
    s = pd.Series(total).dropna()
    if len(s) < min_muestras:
        return 1e6
    vals = s.to_numpy(float)
    if weights is not None:
        w = np.asarray(weights, dtype=float)[s.index] if hasattr(s, "index") and len(weights) == len(total) else np.asarray(weights, dtype=float)
        w = w / w.sum()
        mu = float(np.sum(w * vals))
        denom = 1.0 - float(np.sum(w ** 2))
        var = float(np.sum(w * (vals - mu) ** 2)) / max(denom, 1e-6)
    else:
        mu, var = float(vals.mean()), float(vals.var(ddof=1))
    return mu * mu / (var - mu) if var > mu else 1e6


def prob_over_nb(mu, r, lineas):
    p = r / (r + mu)
    return {l: float(1 - nbinom.cdf(math.floor(l), r, p)) for l in lineas}


def _resolver_linea_asiatica(M, diff_mat, linea):
    """Evalúa una línea asiática (entera, .5, .25 o .75) sobre una matriz de diferencias diff_mat."""
    frac = round((linea % 1.0 + 1.0) % 1.0, 2)
    if frac in (0.25, 0.75):
        g1, n1, p1 = _resolver_linea_asiatica(M, diff_mat, linea - 0.25)[:3]
        g2, n2, p2 = _resolver_linea_asiatica(M, diff_mat, linea + 0.25)[:3]
        gana, nula, pierde = 0.5 * (g1 + g2), 0.5 * (n1 + n2), 0.5 * (p1 + p2)
    else:
        s = diff_mat + linea
        gana = float(M[s > 1e-9].sum())
        nula = float(M[np.abs(s) <= 1e-9].sum())
        pierde = float(M[s < -1e-9].sum())
    exito_ef = gana / max(gana + pierde, 1e-6)
    no_pierde = gana + nula
    cuota = 1.0 + pierde / max(gana, 1e-6)
    return gana, nula, pierde, exito_ef, no_pierde, cuota


def detalle_liquidacion_asiatica(M, diff_mat, linea):
    """Probabilidades de liquidación completa y parcial para una línea asiática."""
    if int(round(linea * 4)) % 2:
        resultado = (np.sign(diff_mat + linea - 0.25) + np.sign(diff_mat + linea + 0.25)) / 2
    else:
        resultado = np.sign(diff_mat + linea)
    masas = [float(M[resultado == x].sum()) for x in (1, 0.5, 0, -0.5, -1)]
    gc, mg, nula, mp, pc = masas
    gana = gc + 0.5 * mg
    pierde = pc + 0.5 * mp
    return {
        "Ganancia completa %": 100 * gc, "Media ganancia %": 100 * mg,
        "Nula %": 100 * nula, "Media pérdida %": 100 * mp, "Pérdida completa %": 100 * pc,
        "Cuota justa": round(1 + pierde / gana, 2) if gana > 0 else np.inf,
    }


def mercados_asiaticos(M, p_fin=None, home="Local", away="Visita"):
    """Calcula Draw No Bet (Empate No Acción), Hándicaps Asiáticos de resultado y Líneas de Goles Asiáticas."""
    p = probs_1x2(M) if p_fin is None else np.asarray(p_fin, dtype=float)
    if p_fin is not None:
        M = reconciliar_matriz(M, p)
    idx = np.arange(M.shape[0])
    D = np.subtract.outer(idx, idx)  # goles_local - goles_visita
    G = np.add.outer(idx, idx)       # goles totales

    filas_ah = []
    # DNB (AH 0.0) usando probabilidades finales del ensemble
    for eq, p_g, p_p, diff in ((f"{home} DNB (AH 0.0)", p[0], p[2], D), (f"{away} DNB (AH 0.0)", p[2], p[0], -D)):
        exito = float(p_g / max(p_g + p_p, 1e-6))
        filas_ah.append({
            "Mercado": eq,
            **detalle_liquidacion_asiatica(M, diff, 0),
            "Éxito sin empate %": exito * 100,
        })

    # Hándicaps asiáticos de resultado desde la matriz M
    for eq, mat_d, lns in ((home, D, [-1.0, -0.75, -0.5, -0.25, 0.25, 0.5]),
                           (away, -D, [-0.5, -0.25, 0.25, 0.5, 0.75, 1.0])):
        for h in lns:
            signo = f"+{h:g}" if h > 0 else f"{h:g}"
            filas_ah.append({
                "Mercado": f"{eq} AH {signo}",
                **detalle_liquidacion_asiatica(M, mat_d, h),
            })

    filas_goles = []
    for tipo, mat_g, lns in (("Over", G, [1.75, 2.0, 2.25, 2.75, 3.0]),
                             ("Under", -G, [2.0, 2.25, 2.75, 3.0, 3.25])):
        for l in lns:
            linea_eval = -l if tipo == "Over" else l
            filas_goles.append({
                "Mercado": f"{tipo} {l:g} goles (asiático)",
                **detalle_liquidacion_asiatica(M, mat_g, linea_eval),
            })

    return {"handicap": pd.DataFrame(filas_ah).set_index("Mercado"),
            "goles": pd.DataFrame(filas_goles).set_index("Mercado")}


def calcular_kelly_ev(prob_media, prob_p25, cuota, fraccion=0.25, max_stake=5.0):
    """Calcula Valor Esperado (EV%) y Stake sugerido (% de banca) con Kelly Fraccionario Conservador."""
    p = float(prob_media)
    p25 = float(prob_p25)
    o = float(cuota)
    if o <= 1.0 or np.isnan(p) or np.isnan(o):
        return {"EV %": 0.0, "EV conservador %": 0.0, "Stake Kelly 1/4 %": 0.0, "Señal": "—"}
    ev = (p * o - 1.0) * 100.0
    ev_c = (p25 * o - 1.0) * 100.0
    # Probabilidad prudente (50% estimación central + 50% percentil 25 de Monte Carlo)
    p_prud = 0.5 * p + 0.5 * p25
    kelly_puro = max(0.0, (p_prud * o - 1.0) / max(o - 1.0, 1e-6))
    stake = min(float(max_stake), float(fraccion) * kelly_puro * 100.0)
    if ev >= 5.0 and ev_c > 0.0:
        senal = "🔥 Valor alto"
    elif ev >= 1.5 and stake > 0.1:
        senal = "✅ Valor positivo"
    elif ev > -1.5:
        senal = "⚪ Cuota justa (sin ventaja)"
    else:
        senal = "❌ Sin valor (EV negativo)"
    return {"EV %": round(ev, 2), "EV conservador %": round(ev_c, 2),
            "Stake Kelly 1/4 %": round(stake, 2), "Señal": senal}


def actualizar_prob_bayesiana_mercado(p_modelo, p_mercado, n_h=20, n_a=20, spread_pp=5.0):
    """Fusión Bayesiana entre la probabilidad del Ensemble y el prior implícito del mercado (desmargenado).
    Pondera dinámicamente según el tamaño de muestra efectivo de los equipos y el consenso entre submodelos."""
    p_mod = np.clip(np.asarray(p_modelo, dtype=float), 1e-4, 1.0 - 1e-4)
    p_mkt = np.clip(np.asarray(p_mercado, dtype=float), 1e-4, 1.0 - 1e-4)
    if np.any(np.isnan(p_mkt)):
        return {"p_post": p_mod, "w_modelo": 1.0, "w_mercado": 0.0}

    n_ef = float(min(max(n_h, 1), max(n_a, 1)))
    f_muestra = n_ef / (n_ef + 12.0)                  # 0.50 con 12 PJ, 0.76 con 38 PJ
    f_consenso = float(np.clip(1.0 - max(0.0, float(spread_pp) - 3.0) / 28.0, 0.40, 1.0))
    w_mod = float(np.clip(0.35 + 0.45 * f_muestra * f_consenso, 0.35, 0.75))
    w_mkt = 1.0 - w_mod

    # Fusión log-lineal (pooling geométrico bayesiano en espacio de probabilidades)
    log_post = w_mod * np.log(p_mod) + w_mkt * np.log(p_mkt)
    p_post = np.exp(log_post - np.max(log_post))
    p_post = p_post / p_post.sum()
    return {
        "p_post": p_post,
        "w_modelo": round(w_mod, 3),
        "w_mercado": round(w_mkt, 3),
    }


def diagnosticar_consenso(p_dc, p_elo, p_lr, n_h, n_a):
    """Evalúa el acuerdo entre Dixon-Coles, Elo y el Clasificador para detectar 'Partidos Trampa'."""
    modelos = [np.asarray(m, dtype=float) for m in (p_dc, p_elo, p_lr)
               if m is not None and not np.any(np.isnan(m))]
    if len(modelos) < 2:
        return {"estado": "🟡 Modelo único", "spread_pp": 0.0, "es_trampa": False,
                "mensaje": "Un solo modelo activo.", "penalizacion": 0.0}
    mat = np.vstack(modelos)
    spread_pp = float((mat.max(axis=0) - mat.min(axis=0)).max() * 100.0)
    favs = {int(np.argmax(m)) for m in modelos}
    pocos_datos = min(n_h, n_a) < 10

    if spread_pp >= 13.0 or (len(favs) > 1 and spread_pp >= 9.0) or pocos_datos:
        motivo = []
        if spread_pp >= 9.0:
            motivo.append(f"discrepancia de {spread_pp:.1f} pp entre modelos")
        if len(favs) > 1:
            motivo.append("distinto favorito según el modelo")
        if pocos_datos:
            motivo.append(f"muestra corta ({min(n_h, n_a)} PJ)")
        return {
            "estado": "🔴 Alta discrepancia o muestra corta",
            "spread_pp": round(spread_pp, 1),
            "es_trampa": True,
            "mensaje": "⚠️ Precaución (No-Bet o reducir stake): " + ", ".join(motivo) + ".",
            "penalizacion": 0.04,
        }
    if spread_pp <= 6.5 and len(favs) == 1:
        return {
            "estado": "🟢 Alto Consenso entre Modelos",
            "spread_pp": round(spread_pp, 1),
            "es_trampa": False,
            "mensaje": f"✅ Dixon-Coles, Elo y el Clasificador coinciden estrechamente (dif. máx. {spread_pp:.1f} pp).",
            "penalizacion": 0.0,
        }
    return {
        "estado": "🟡 Consenso Moderado",
        "spread_pp": round(spread_pp, 1),
        "es_trampa": False,
        "mensaje": f"Acuerdo normal entre modelos (diferencia máx. {spread_pp:.1f} pp).",
        "penalizacion": 0.01,
    }


def selecciones_bajo_riesgo(home, away, p_fin, s_1x2, mk, s_mk, secundarios=None, basico=False, max_picks=3, penalizacion_consenso=0.0):
    """Ordena estimaciones por categoría y sensibilidad. No certifica riesgo ni independencia."""
    candidatos = []

    def agregar(familia, nombre, prob, muestras, penalizacion=0.0):
        prob = float(prob)
        p10, p90 = float(np.percentile(muestras, 10)), float(np.percentile(muestras, 90))
        score = p10 - 0.25 * (p90 - p10) - penalizacion - penalizacion_consenso
        if 0.58 <= prob <= 1:
            riesgo = "Sin validar"
            candidatos.append({
                "Selección": nombre,
                "Categoría": familia,
                "Probabilidad": prob,
                "P10": p10,
                "P90": p90,
                "Cuota justa": round(1.0 / max(prob, 1e-6), 2),
                "Riesgo": riesgo,
                "_score": score,
            })

    # 1. Familia Resultado (1X2, Doble Oportunidad y Draw No Bet / Empate No Acción)
    p_h, p_d, p_a = float(p_fin[0]), float(p_fin[1]), float(p_fin[2])
    agregar("Resultado", f"Gana {home}", p_h, s_1x2[:, 0])
    agregar("Resultado", f"Gana {away}", p_a, s_1x2[:, 2])
    etq_1x = f"{home} o Empate" if basico else f"1X ({home} o Empate)"
    etq_x2 = f"{away} o Empate" if basico else f"X2 ({away} o Empate)"
    etq_12 = f"{home} o {away} (sin empate)" if basico else f"12 ({home} o {away})"
    # Si un equipo ya es claro favorito (>=70%), priorizar su victoria directa sin diluir la cuota en 1X/X2/DNB
    if p_h < 0.70:
        agregar("Resultado", etq_1x, p_h + p_d, s_1x2[:, 0] + s_1x2[:, 1])
    if p_a < 0.70:
        agregar("Resultado", etq_x2, p_d + p_a, s_1x2[:, 1] + s_1x2[:, 2])
    # 12 (Local o Visita) solo tiene sentido táctico en duelos abiertos y parejos donde el empate es el menos probable
    if min(p_h, p_a) >= 0.24 and max(p_h, p_a) <= 0.55 and p_d < min(p_h, p_a):
        agregar("Resultado", etq_12, p_h + p_a, s_1x2[:, 0] + s_1x2[:, 2], 0.025)
    # 2. Familia Goles (Over / Under)
    for k, etq in (("Over 1.5", "Over 1.5 goles"), ("Over 2.5", "Over 2.5 goles"),
                   ("Under 2.5", "Under 2.5 goles"), ("Under 3.5", "Under 3.5 goles")):
        agregar("Goles", etq, mk[k], [m[k] for m in s_mk])

    # 3. Familia Ambos Marcan (solo modo completo)
    if not basico:
        agregar("Ambos marcan", "Ambos marcan (Sí)", mk["Ambos marcan (BTTS)"], [m["Ambos marcan (BTTS)"] for m in s_mk], 0.01)
        agregar("Ambos marcan", "Ambos marcan (No)", mk["No BTTS"], [m["No BTTS"] for m in s_mk], 0.01)

    # 4. Familia Estadísticas secundarias (córners, tiros, amarillas - solo modo completo)
    if not basico and secundarios:
        for item in secundarios:
            agregar(item["familia"], item["nombre"], item["prob"], item["muestras"], penalizacion=0.03)

    # Elegir máximo 1 por categoría (el de mayor _score) para no repetir mercados correlacionados
    mejores_por_cat = {}
    for c in candidatos:
        cat = c["Categoría"]
        if cat not in mejores_por_cat or c["_score"] > mejores_por_cat[cat]["_score"]:
            mejores_por_cat[cat] = c

    seleccionados = sorted(mejores_por_cat.values(), key=lambda x: x["_score"], reverse=True)[:max_picks]
    # Si solo hay 1 categoría (ej. modo básico tiene Resultado y Goles, o si falta un 3ro), permitir un 2do de otra línea distinta
    if len(seleccionados) < 2 and len(candidatos) >= 2:
        usados = {s["Selección"] for s in seleccionados}
        for c in sorted(candidatos, key=lambda x: x["_score"], reverse=True):
            if c["Selección"] not in usados:
                seleccionados.append(c)
                if len(seleccionados) >= 2:
                    break

    for s in seleccionados:
        s.pop("_score", None)
    return seleccionados


def escanear_jornada(partidos, P_liga, fecha, w_dc=0.6, sigma=0.12, basico=False):
    """Evalúa múltiples cruces [(local, visita), ...] o dicts multiliga/internacionales
    [{'codigo', 'codigo_a', 'liga', 'local', 'visita', 'elo_ext_h', 'elo_ext_a'}, ...],
    los ordena de menor a mayor riesgo y construye las mejores Combinadas Doble (2), Triple (3) y Picante (5.0+)."""
    es_multiliga = isinstance(P_liga, dict) and "estado" not in P_liga
    mapa_fuerza = {v["codigo"]: float(v.get("fuerza", 0.0)) for v in LIGAS.values()}
    rng = np.random.default_rng(42)
    filas = []

    def _resolver_lado(eq, cod, elo_ext):
        P_eq = P_liga.get(cod) if es_multiliga else P_liga
        if cod and cod != "EXT" and P_eq is not None:
            return (P_eq["dc"], P_eq["estado"].elo.rating(eq),
                    mapa_fuerza.get(cod, 0.0), P_eq["estado"].n.get(eq, 20), False)
        elo_ef = float(elo_ext or EQUIPOS_INVITADOS.get(eq, {}).get("elo") or (1500.0 + mapa_fuerza.get(cod, -120.0)))
        dc_virt = {"att": {eq: 0.0}, "dfn": {eq: 0.0}, "ha": 0.22, "rho": -0.08, "c": 0.18}
        return dc_virt, 1500.0, elo_ef - 1500.0, 14, True

    for item in partidos:
        if isinstance(item, dict):
            h, a = item["local"], item["visita"]
            cod_h = item.get("codigo")
            cod_a = item.get("codigo_a") or cod_h
            nom_liga = item.get("liga", cod_h or "")
            elo_ext_h = item.get("elo_ext_h")
            elo_ext_a = item.get("elo_ext_a")
            f_partido = pd.Timestamp(item.get("fecha", fecha))
            neutral_partido = bool(item.get("neutral", cod_h == "FIFA"))
        else:
            h, a = item
            cod_h = cod_a = None
            nom_liga = ""
            elo_ext_h = elo_ext_a = None
            f_partido = pd.Timestamp(fecha)
            neutral_partido = False

        if h == a:
            continue

        P_actual = (P_liga.get(cod_h) if es_multiliga else P_liga) if cod_h == cod_a and cod_h != "EXT" else None
        es_cruzado = (cod_h != cod_a) or (cod_h == "EXT") or (cod_a == "EXT") or (P_actual is None and es_multiliga)

        if not es_cruzado:
            if P_actual is None:
                continue
            est, dc, lr, df = P_actual["estado"], P_actual["dc"], P_actual["lr"], P_actual["df"]
            tasa_emp = float((df["FTR"] == "D").mean())
            lam, mu = tasas_dc(dc, h, a, neutral_partido)
            rho = dc["rho"]
            M = matriz(lam, mu, rho)
            p_dc = probs_1x2(M)
            p_elo = est.elo.prob_1x2(h, a, neutral_partido, tasa_empate=tasa_emp)
            f = est.features(h, a, f_partido)
            p_lr = predecir_lr(lr, pd.DataFrame([f])[FEATS])[0]
            p_sec = p_elo if neutral_partido else p_lr
            p_fin = w_dc * p_dc + (1.0 - w_dc) * p_sec
            n_h, n_a = est.n.get(h, 0), est.n.get(a, 0)
            cons = diagnosticar_consenso(p_dc, p_elo, p_lr, n_h, n_a)
            sigma_ef = sigma
        else:
            dc_h, elo_h, fz_h, n_h, inv_h = _resolver_lado(h, cod_h, elo_ext_h)
            dc_a, elo_a, fz_a, n_a, inv_a = _resolver_lado(a, cod_a, elo_ext_a)
            lam, mu, rho = tasas_cruzadas(dc_h, dc_a, h, a, fz_h * ELO_A_LOG, fz_a * ELO_A_LOG, False)
            M = matriz(lam, mu, rho)
            p_dc = probs_1x2(M)
            p_elo = prob_cruzada(elo_h + fz_h, elo_a + fz_a, neutral=False)
            p_sec = p_elo
            p_fin = w_dc * p_dc + (1.0 - w_dc) * p_sec
            cons = diagnosticar_consenso(p_dc, p_elo, None, max(n_h, 12), max(n_a, 12))
            sigma_ef = sigma + (0.04 if (inv_h or inv_a) else 0.015)

        f_h = float(np.clip(math.sqrt(38.0 / max(n_h, 5)), 0.7, 2.0))
        f_a = float(np.clip(math.sqrt(38.0 / max(n_a, 5)), 0.7, 2.0))
        s_lam = sigma_ef * math.sqrt(0.7 * f_h**2 + 0.3 * f_a**2)
        s_mu = sigma_ef * math.sqrt(0.7 * f_a**2 + 0.3 * f_h**2)

        s_1x2, s_mk = [], []
        for _ in range(200):
            pl = lam * math.exp(rng.normal(-0.5 * s_lam**2, s_lam))
            pm = mu * math.exp(rng.normal(-0.5 * s_mu**2, s_mu))
            Ms = matriz(pl, pm, rho)
            s_1x2.append(w_dc * probs_1x2(Ms) + (1.0 - w_dc) * p_sec)
            s_mk.append(mercados_goles(reconciliar_matriz(Ms, s_1x2[-1])))
        s_1x2 = np.array(s_1x2)
        mk = mercados_goles(reconciliar_matriz(M, p_fin))
        picks = selecciones_bajo_riesgo(h, a, p_fin, s_1x2, mk, s_mk, basico=basico,
                                        max_picks=2, penalizacion_consenso=cons["penalizacion"])
        if not picks:
            continue
        mejor = picks[0]

        fila = {}
        if nom_liga:
            fila["Liga"] = nom_liga
        fila.update({
            "Partido": f"{h} vs {a}",
            "Mejor selección": mejor["Selección"],
            "Categoría": mejor["Categoría"],
            "Probabilidad %": round(mejor["Probabilidad"] * 100, 1),
            "Sensibilidad P10 % ": round(mejor["P10"] * 100, 1),
            "Cuota justa": mejor["Cuota justa"],
            "Cuota valor (EV≥2%)": round(1.02 / max(mejor["Probabilidad"], 1e-6), 2),
            "Riesgo": mejor["Riesgo"],
            "Consenso": cons["estado"],
            "_p": mejor["Probabilidad"],
            "_p10": mejor["P10"],
            "_trampa": cons["es_trampa"],
        })
        filas.append(fila)

    filas.sort(key=lambda x: (not x["_trampa"], x["_p10"], x["_p"]), reverse=True)
    combinada, triple, picante = None, None, None
    picantes = []
    no_trampa = [x for x in filas if not x["_trampa"]]
    aptos_doble = no_trampa
    if len(aptos_doble) >= 2:
        a1, a2 = aptos_doble[0], aptos_doble[1]
        p_comb = a1["_p"] * a2["_p"]
        p10_comb = a1["_p10"] * a2["_p10"]
        combinada = {
            "Selección 1": f"{a1['Partido']}: {a1['Mejor selección']} ({a1['Probabilidad %']:.1f}%)",
            "Selección 2": f"{a2['Partido']}: {a2['Mejor selección']} ({a2['Probabilidad %']:.1f}%)",
            "Probabilidad conjunta %": round(p_comb * 100.0, 1),
            "Producto sensibilidad P10 %": round(p10_comb * 100.0, 1),
            "Cuota justa combinada": round(1.0 / max(p_comb, 1e-6), 2),
            "Cuota con valor (EV≥2%)": round(1.02 / max(p_comb, 1e-6), 2),
        }
    aptos_triple = no_trampa
    if len(aptos_triple) >= 3:
        a1, a2, a3 = aptos_triple[0], aptos_triple[1], aptos_triple[2]
        p_tri = a1["_p"] * a2["_p"] * a3["_p"]
        p10_tri = a1["_p10"] * a2["_p10"] * a3["_p10"]
        triple = {
            "Selección 1": f"{a1['Partido']}: {a1['Mejor selección']} ({a1['Probabilidad %']:.1f}%)",
            "Selección 2": f"{a2['Partido']}: {a2['Mejor selección']} ({a2['Probabilidad %']:.1f}%)",
            "Selección 3": f"{a3['Partido']}: {a3['Mejor selección']} ({a3['Probabilidad %']:.1f}%)",
            "Probabilidad conjunta %": round(p_tri * 100.0, 1),
            "Producto sensibilidad P10 %": round(p10_tri * 100.0, 1),
            "Cuota justa combinada": round(1.0 / max(p_tri, 1e-6), 2),
            "Cuota con valor (EV≥2%)": round(1.02 / max(p_tri, 1e-6), 2),
        }

    for x in filas:
        for k in ("_p", "_p10", "_trampa"):
            x.pop(k, None)
    return {"ranking": pd.DataFrame(filas), "combinada": combinada, "triple": triple,
            "picante": picante, "picantes": picantes}
