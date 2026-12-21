"""Modelos: Dixon-Coles (con gradiente analítico), clasificador logístico y mercados derivados."""
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .elo_system import prob_esperada
from .features import FEATS, MIN_ASCENDIDOS, equipos_nuevos, prior_ascendidos

MAX_GOLES = 8
ETIQ = {"H": 0, "D": 1, "A": 2}


# ----------------------------- Dixon-Coles -----------------------------------
def preparar_dc(df, fecha_ref, half_life, reg=0.5, prior=None):
    """Función objetivo (valor + gradiente analítico). Parámetros: ataque(n), defensa(n), ventaja local,
    rho (marcadores bajos) y c (intercepto = nivel de goles de la liga). Separada para poder testear el gradiente.
    prior: dict equipo -> (ataque0, defensa0). La regularización ridge encoge hacia ese valor (0 si el equipo no figura),
    en lugar de hacia la media de la liga: así un recién ascendido no parte como un equipo medio."""
    dias = (fecha_ref - df["Date"]).dt.days.to_numpy(float).clip(min=0)
    w = np.exp(-np.log(2) / half_life * dias)
    d = df[w > 1e-4]
    w = w[w > 1e-4]

    equipos = sorted(set(d["HomeTeam"]) | set(d["AwayTeam"]))
    idx = {t: i for i, t in enumerate(equipos)}
    n = len(equipos)
    hi, ai = d["HomeTeam"].map(idx).to_numpy(), d["AwayTeam"].map(idx).to_numpy()
    x, y = d["FTHG"].to_numpy(float), d["FTAG"].to_numpy(float)
    m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
    m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
    lgx, lgy = gammaln(x + 1), gammaln(y + 1)
    a0 = np.array([(prior or {}).get(t, (0.0, 0.0))[0] for t in equipos])
    d0 = np.array([(prior or {}).get(t, (0.0, 0.0))[1] for t in equipos])

    def fun(p):
        att = p[:n] - p[:n].mean()
        dfn = p[n:2 * n] - p[n:2 * n].mean()
        ha, rho, c = p[2 * n], p[2 * n + 1], p[2 * n + 2]
        lam = np.exp(c + ha + att[hi] - dfn[ai])
        mu = np.exp(c + att[ai] - dfn[hi])
        tau = np.ones_like(lam)
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
        tau[m01] = 1 + lam[m01] * rho
        tau[m10] = 1 + mu[m10] * rho
        tau[m11] = 1 - rho
        tau = np.clip(tau, 1e-6, None)
        ll = np.log(tau) + x * np.log(lam) - lam - lgx + y * np.log(mu) - mu - lgy
        da, dd = att - a0, dfn - d0
        val = -(w * ll).sum() + reg * (da @ da + dd @ dd)

        tl, tm, tr = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
        tl[m00] = -lam[m00] * mu[m00] * rho / tau[m00]
        tm[m00] = tl[m00]
        tr[m00] = -lam[m00] * mu[m00] / tau[m00]
        tl[m01] = lam[m01] * rho / tau[m01]
        tr[m01] = lam[m01] / tau[m01]
        tm[m10] = mu[m10] * rho / tau[m10]
        tr[m10] = mu[m10] / tau[m10]
        tr[m11] = -1 / tau[m11]
        gl, gm = w * (x - lam + tl), w * (y - mu + tm)
        g_att = -(np.bincount(hi, gl, n) + np.bincount(ai, gm, n)) + 2 * reg * da
        g_dfn = (np.bincount(ai, gl, n) + np.bincount(hi, gm, n)) + 2 * reg * dd
        g_att -= g_att.mean()
        g_dfn -= g_dfn.mean()
        grad = np.concatenate([g_att, g_dfn, [-gl.sum(), -(w * tr).sum(), -(gl.sum() + gm.sum())]])
        return val, grad

    p0 = np.zeros(2 * n + 3)
    p0[2 * n] = 0.2
    p0[2 * n + 2] = math.log(max(0.3, float(np.average((x + y) / 2, weights=w))))
    bounds = [(None, None)] * (2 * n + 1) + [(-0.3, 0.3), (None, None)]
    return fun, p0, bounds, equipos


def ajustar_dc(df, fecha_ref, half_life, reg=0.5, ascendidos=True):
    """ascendidos=True: los equipos sin la temporada anterior en la liga se encogen hacia el perfil medio de los
    ascendidos de esa liga (estimado SOLO con temporadas completas anteriores), no hacia la media."""
    prior, att0, dfn0, n_pri, nuevos = {}, 0.0, 0.0, 0, []
    if ascendidos:
        att0, dfn0, n_pri = prior_ascendidos(df)
        nuevos = sorted(equipos_nuevos(df))
        if n_pri >= MIN_ASCENDIDOS:
            prior = {t: (att0, dfn0) for t in nuevos}
        else:
            att0 = dfn0 = 0.0
    fun, p0, bounds, equipos = preparar_dc(df, fecha_ref, half_life, reg, prior)
    n = len(equipos)
    p = minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400}).x
    att, dfn = p[:n] - p[:n].mean(), p[n:2 * n] - p[n:2 * n].mean()
    return {"att": dict(zip(equipos, att)), "dfn": dict(zip(equipos, dfn)),
            "ha": float(p[2 * n]), "rho": float(p[2 * n + 1]), "c": float(p[2 * n + 2]),
            "att0": att0, "dfn0": dfn0, "n_prior": n_pri, "nuevos": nuevos if prior else []}


def tasas_dc(m, h, a, neutral=False):
    """Equipos sin historial en la liga usan el perfil medio de ascendidos (att0, dfn0; 0 si no hay datos suficientes).
    En cancha neutral no hay ventaja de local."""
    ha = 0.0 if neutral else m["ha"]
    a0, d0 = m.get("att0", 0.0), m.get("dfn0", 0.0)
    lam = math.exp(m["c"] + ha + m["att"].get(h, a0) - m["dfn"].get(a, d0))
    mu = math.exp(m["c"] + m["att"].get(a, a0) - m["dfn"].get(h, d0))
    return lam, mu


def tasas_cruzadas(m_h, m_a, h, a, delta_h, delta_a, neutral=False):
    """Partido entre equipos de ligas distintas (Champions/Europa/Conference).
    delta_* = fuerza de la liga en escala log (puntos Elo * ELO_A_LOG), sumada al ataque y a la defensa.
    Si ambos equipos fueran de la misma liga, los delta se cancelan y da lo mismo que tasas_dc."""
    c = (m_h["c"] + m_a["c"]) / 2
    ha = 0.0 if neutral else m_h["ha"]
    att_h = m_h["att"].get(h, m_h.get("att0", 0.0)) + delta_h
    dfn_h = m_h["dfn"].get(h, m_h.get("dfn0", 0.0)) + delta_h
    att_a = m_a["att"].get(a, m_a.get("att0", 0.0)) + delta_a
    dfn_a = m_a["dfn"].get(a, m_a.get("dfn0", 0.0)) + delta_a
    return math.exp(c + ha + att_h - dfn_a), math.exp(c + att_a - dfn_h), (m_h["rho"] + m_a["rho"]) / 2


# ------------------------ Conversión puntos Elo <-> escala log ------------------------
def elo_a_log_teorico(lam0=1.5, mu0=1.15, rho=-0.08, ventaja=60.0, max_delta=300):
    """Constante k tal que desplazar ln(λ) en +k·Δ y ln(μ) en -k·Δ mueve la expectativa de resultado de
    Dixon-Coles lo mismo que Elo para Δ puntos (ajuste por mínimos cuadrados de 0 a max_delta puntos).
    Se compara el INCREMENTO respecto a Δ=0 para no mezclar la ventaja de local de cada modelo."""
    ds = np.arange(0, max_delta + 1, 10)

    def e_dc(k, d):
        p = probs_1x2(matriz(lam0 * math.exp(k * d), mu0 * math.exp(-k * d), rho))
        return p[0] + 0.5 * p[1]

    e_elo = np.array([prob_esperada(d, 0.0, ventaja) for d in ds])

    def costo(k):
        e = np.array([e_dc(k, d) for d in ds])
        return float(np.sum(((e - e[0]) - (e_elo - e_elo[0])) ** 2))

    return float(minimize_scalar(costo, bounds=(1e-4, 0.01), method="bounded").x)


def elo_a_log_para(dcs):
    """Valor teórico de k para una o varias ligas, usando su nivel de goles, ventaja de local y ρ."""
    ks = [elo_a_log_teorico(math.exp(m["c"] + m["ha"]), math.exp(m["c"]), m["rho"]) for m in dcs]
    return float(np.mean(ks))


def estimar_elo_a_log(dc, ratings, minimo=12):
    """Contraste empírico dentro de UNA liga: pendiente de la calidad Dixon-Coles (ataque+defensa) frente al Elo de
    cada equipo, dividida por 2 (el desplazamiento se suma a ataque y a defensa). Ambos están medidos con ruido, así
    que la pendiente tiende a quedar corta: úsalo como referencia, no como valor exacto."""
    ts = [t for t in dc["att"] if t in ratings]
    if len(ts) < minimo:
        return None
    q = np.array([dc["att"][t] + dc["dfn"][t] for t in ts])
    e = np.array([ratings[t] for t in ts])
    q, e = q - q.mean(), e - e.mean()
    if e @ e <= 0:
        return None
    return {"k": float((q @ e) / (e @ e) / 2), "n": len(ts), "r": float(np.corrcoef(q, e)[0, 1])}



def matriz(lam, mu, rho, k=MAX_GOLES):
    g = np.arange(k + 1)
    M = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    M[0, 0] *= 1 - lam * mu * rho
    M[0, 1] *= 1 + lam * rho
    M[1, 0] *= 1 + mu * rho
    M[1, 1] *= 1 - rho
    return M / M.sum()


def probs_1x2(M):
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])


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
def entrenar_lr(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)).fit(X, y)


def predecir_lr(pipe, X):
    out = np.zeros((len(X), 3))
    out[:, pipe.classes_] = pipe.predict_proba(X)
    return out


def entrenar_produccion(df, feats, half_life):
    dc = ajustar_dc(df, df["Date"].max() + pd.Timedelta(days=1), half_life)
    y = df["FTR"].map(ETIQ).to_numpy()
    ok = (feats["n_prev"] >= 5).to_numpy()
    return dc, entrenar_lr(feats.loc[ok, FEATS], y[ok])


def dispersion_nb(total):
    s = total.dropna()
    if len(s) < 30:
        return 1e6
    mu, var = s.mean(), s.var()
    return mu * mu / (var - mu) if var > mu else 1e6


def prob_over_nb(mu, r, lineas):
    p = r / (r + mu)
    return {l: float(1 - nbinom.cdf(math.floor(l), r, p)) for l in lineas}


# ------------------- Coherencia del ensemble y mercados derivados -------------------
def ajustar_a_1x2(M, p_obj):
    """Reescala la matriz de marcadores para que su 1X2 sea exactamente p_obj (el ensemble).
    Así Over/Under, BTTS, hándicaps y marcadores salen del MISMO 1X2 que se muestra."""
    p = probs_1x2(M)
    f = np.where(p > 0, np.asarray(p_obj, dtype=float) / p, 1.0)
    i, j = np.indices(M.shape)
    S = np.where(i > j, f[0], np.where(i == j, f[1], f[2]))
    Mn = M * S
    return Mn / Mn.sum()


def mercados_extendidos(M, handicaps=(-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0)):
    """Todos los mercados que se pueden derivar de la matriz de goles. Devuelve (grupos, hándicap asiático).
    Hándicap asiático: línea h sumada al LOCAL -> (gana, devuelve, pierde)."""
    i, j = np.indices(M.shape)            # i = goles local, j = goles visita
    G, D = i + j, i - j
    ph, pe, pa = probs_1x2(M)
    g = {}

    tot = {}
    for l in (0.5, 1.5, 2.5, 3.5, 4.5):
        tot[f"Over {l}"], tot[f"Under {l}"] = M[G > l].sum(), M[G < l].sum()
    g["Goles totales"] = tot

    por_eq = {}
    for l in (0.5, 1.5, 2.5):
        por_eq[f"Local Over {l}"] = M[i > l].sum()
        por_eq[f"Visita Over {l}"] = M[j > l].sum()
    g["Goles por equipo"] = por_eq

    btts = M[1:, 1:].sum()
    g["BTTS y portería a cero"] = {
        "Ambos marcan (BTTS Sí)": btts, "BTTS No": 1 - btts,
        "Portería a cero local": M[:, 0].sum(), "Portería a cero visita": M[0, :].sum(),
        "Local gana sin recibir": M[1:, 0].sum(), "Visita gana sin recibir": M[0, 1:].sum()}

    g["Combinados y otros"] = {
        "Local + BTTS": M[(D > 0) & (i >= 1) & (j >= 1)].sum(),
        "Visita + BTTS": M[(D < 0) & (i >= 1) & (j >= 1)].sum(),
        "Local + Over 2.5": M[(D > 0) & (G > 2)].sum(),
        "Visita + Over 2.5": M[(D < 0) & (G > 2)].sum(),
        "Empate + Under 2.5": M[(D == 0) & (G < 3)].sum(),
        "BTTS + Over 2.5": M[(i >= 1) & (j >= 1) & (G > 2)].sum(),
        "Empate sin apuesta · local": ph / (ph + pa) if ph + pa > 0 else np.nan,
        "Empate sin apuesta · visita": pa / (ph + pa) if ph + pa > 0 else np.nan,
        "Total de goles par": M[G % 2 == 0].sum(), "Total de goles impar": M[G % 2 == 1].sum()}

    g["Total exacto de goles"] = {**{f"{k} goles": M[G == k].sum() for k in range(5)}, "5 o más goles": M[G >= 5].sum()}

    ah = {}
    for h in handicaps:
        r = D + h
        ah[h] = (M[r > 0].sum(), M[r == 0].sum(), M[r < 0].sum())
    return g, ah


def prop_primer_tiempo(df, minimo=100):
    """Fracción de los goles de local y de visita que cae en el 1er tiempo (media de la liga). None si no hay datos."""
    if not {"HTHG", "HTAG", "FTHG", "FTAG"} <= set(df.columns):
        return None
    d = df.dropna(subset=["HTHG", "HTAG"])
    if len(d) < minimo or d["FTHG"].sum() == 0 or d["FTAG"].sum() == 0:
        return None
    return float(d["HTHG"].sum() / d["FTHG"].sum()), float(d["HTAG"].sum() / d["FTAG"].sum())


def mercados_mitades(lam, mu, fh, fa, k=7):
    """Modelo de mitades independientes: 1T ~ Poisson(lam*fh, mu*fa), 2T ~ Poisson(lam-lam*fh, mu-mu*fa).
    APROXIMACIÓN: no usa el ajuste de ρ ni el ensemble, solo las tasas λ y μ."""
    l1, m1, l2, m2 = lam * fh, mu * fa, lam * (1 - fh), mu * (1 - fa)
    g = np.arange(k + 1)
    H1 = np.outer(poisson.pmf(g, l1), poisson.pmf(g, m1))
    H2 = np.outer(poisson.pmf(g, l2), poisson.pmf(g, m2))
    H1, H2 = H1 / H1.sum(), H2 / H2.sum()
    ht = probs_1x2(H1)
    htft = np.zeros((3, 3))                         # filas: resultado al descanso (1,X,2); columnas: final (1,X,2)
    a1, b1 = np.indices(H1.shape)
    r1 = np.where(a1 > b1, 0, np.where(a1 == b1, 1, 2))
    for a2 in range(k + 1):
        for b2 in range(k + 1):
            fin = np.sign((a1 + a2) - (b1 + b2))    # 1 local, 0 empate, -1 visita
            col = np.where(fin > 0, 0, np.where(fin == 0, 1, 2))
            np.add.at(htft, (r1.ravel(), col.ravel()), (H1 * H2[a2, b2]).ravel())
    t = np.arange(16)
    T1, T2 = poisson.pmf(t, l1 + m1), poisson.pmf(t, l2 + m2)
    P = np.outer(T1, T2)
    mitad = {"1er tiempo con más goles": P[np.add.outer(t, -t) > 0].sum(),
             "Igual en ambos": P[np.add.outer(t, -t) == 0].sum(),
             "2º tiempo con más goles": P[np.add.outer(t, -t) < 0].sum()}
    s = sum(mitad.values())
    mitad = {k_: v / s for k_, v in mitad.items()}
    lineas = {f"1T Over {l}": float(1 - poisson.cdf(math.floor(l), l1 + m1)) for l in (0.5, 1.5)}
    return {"ht_1x2": ht, "htft": htft / htft.sum(), "mitad": mitad, "lineas_1t": lineas}


def quitar_margen_potencia(cuotas):
    """Probabilidades implícitas sin margen por el método de la potencia (reparte el margen mejor que
    la normalización proporcional, que castiga de más al favorito)."""
    inv = 1.0 / np.asarray(cuotas, dtype=float)
    if inv.sum() <= 1:
        return inv / inv.sum()
    lo, hi = 1.0, 10.0
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if (inv ** c).sum() > 1 else (lo, c)
    p = inv ** ((lo + hi) / 2)
    return p / p.sum()
