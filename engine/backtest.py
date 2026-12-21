"""Backtest walk-forward: en cada bloque se reentrena solo con el pasado.
Evalúa 1X2 (Log Loss, Brier, RPS, Accuracy), Over 2.5 y BTTS, compara half-life y calibra."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from .elo_system import esperado_a_1x2
from .features import FEATS, nuevos_por_temporada
from .models import ETIQ, ajustar_dc, entrenar_lr, matriz, predecir_lr, probs_1x2, tasas_dc


# ------------------------------- métricas ------------------------------------
def metricas(P, y):
    P = np.clip(P, 1e-9, 1)
    P = P / P.sum(axis=1, keepdims=True)
    oh = np.eye(3)[y]
    rps = 0.5 * np.sum((np.cumsum(P, axis=1)[:, :2] - np.cumsum(oh, axis=1)[:, :2]) ** 2, axis=1)
    return {"Log Loss": -np.mean(np.log(P[np.arange(len(y)), y])),
            "Brier": np.mean(np.sum((P - oh) ** 2, axis=1)),
            "RPS": np.mean(rps),
            "Accuracy": np.mean(P.argmax(axis=1) == y)}


def metricas_binario(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return {"Log Loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
            "Brier": np.mean((p - y) ** 2), "Accuracy": np.mean((p > 0.5) == (y > 0.5))}


def tabla_calibracion(P, y):
    oh, p = np.eye(3)[y].ravel(), P.ravel()
    cat = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    t = (pd.DataFrame({"p": p, "o": oh, "c": cat}).groupby("c", observed=True)
         .agg(Predicho=("p", "mean"), Observado=("o", "mean"), N=("o", "size")).reset_index(drop=True))
    t["Ideal"] = t["Predicho"]
    return t


# ------------------------------- calibración ---------------------------------
def _temperatura(P, T):
    Q = np.clip(P, 1e-9, 1) ** (1.0 / T)
    return Q / Q.sum(axis=1, keepdims=True)


def ajustar_calibrador(P, y, metodo):
    """metodo: 'Temperatura' (1 parámetro, robusto con pocos partidos) o 'Isotónica' (flexible, pide más datos)."""
    if metodo == "Temperatura":
        r = minimize_scalar(lambda T: metricas(_temperatura(P, T), y)["Log Loss"], bounds=(0.5, 2.0), method="bounded")
        return {"metodo": metodo, "T": float(r.x)}
    cals = [IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(P[:, k], (y == k).astype(float))
            for k in range(3)]
    return {"metodo": metodo, "iso": cals}


def aplicar_calibrador(cal, P):
    P = np.atleast_2d(P)
    if cal["metodo"] == "Temperatura":
        return _temperatura(P, cal["T"])
    Q = np.column_stack([c.predict(P[:, k]) for k, c in enumerate(cal["iso"])])
    return Q / Q.sum(axis=1, keepdims=True)


def evaluar_calibracion(P, y):
    """Ajusta cada método con la 1ª mitad (cronológica) del backtest y lo evalúa en la 2ª: así no se premia el
    sobreajuste. Devuelve (tabla de métricas, nombre del mejor método, calibrador ajustado con TODO el backtest).
    Si ningún método mejora el Log Loss de la 2ª mitad, el mejor es 'Sin calibrar' y el calibrador es None."""
    n = len(y)
    if n < 120:
        return None, "Sin calibrar", None
    h = n // 2
    filas = {"Sin calibrar": metricas(P[h:], y[h:])}
    for m in ("Temperatura", "Isotónica"):
        c = ajustar_calibrador(P[:h], y[:h], m)
        filas[m] = metricas(aplicar_calibrador(c, P[h:]), y[h:])
    tabla = pd.DataFrame(filas).T
    mejor = tabla["Log Loss"].idxmin()
    if mejor == "Sin calibrar" or tabla.loc[mejor, "Log Loss"] > tabla.loc["Sin calibrar", "Log Loss"] - 0.002:
        return tabla, "Sin calibrar", None
    return tabla, mejor, ajustar_calibrador(P, y, mejor)


# ------------------------------- walk-forward --------------------------------
def _bloques(df, n_test, bloque_dias):
    ini = len(df) - n_test
    bloque_id = ((df["Date"] - df["Date"].iloc[ini]).dt.days // bloque_dias).to_numpy()
    out = []
    for b in np.unique(bloque_id[ini:]):
        te = np.where(bloque_id == b)[0]
        te = te[te >= ini]
        out.append(te)
    return out


def correr_backtest(df, feats, half_life, w_dc, n_test, bloque_dias=21, progreso=None, ventaja_elo=60.0,
                    ascendidos=True):
    y_all = df["FTR"].map(ETIQ).to_numpy()
    tot_all = (df["FTHG"] + df["FTAG"]).to_numpy()
    o25_all = (tot_all > 2).astype(float)
    btts_all = ((df["FTHG"] > 0) & (df["FTAG"] > 0)).to_numpy().astype(float)
    ok_train = (feats["n_prev"] >= 5).to_numpy()
    bloques = _bloques(df, n_test, bloque_dias)
    P_dc, P_lr, P_base, idxs = [], [], [], []
    p_o25, p_btts, b_o25, b_btts = [], [], [], []
    G = np.add.outer(np.arange(9), np.arange(9))

    for k, te in enumerate(bloques):
        corte = te[0]
        dc = ajustar_dc(df.iloc[:corte], df["Date"].iloc[corte], half_life, ascendidos=ascendidos)
        tr = np.where(ok_train[:corte])[0]
        lr = entrenar_lr(feats.iloc[tr][FEATS], y_all[tr])
        for i in te:
            lam, mu = tasas_dc(dc, df["HomeTeam"].iloc[i], df["AwayTeam"].iloc[i])
            M = matriz(lam, mu, dc["rho"])
            P_dc.append(probs_1x2(M))
            p_o25.append(M[G > 2].sum())
            p_btts.append(M[1:, 1:].sum())
        P_lr.append(predecir_lr(lr, feats.iloc[te][FEATS]))
        P_base.extend([np.bincount(y_all[:corte], minlength=3) / corte] * len(te))
        b_o25.extend([o25_all[:corte].mean()] * len(te))
        b_btts.extend([btts_all[:corte].mean()] * len(te))
        idxs.extend(te)
        if progreso:
            progreso((k + 1) / len(bloques))

    idxs = np.array(idxs)
    P_dc, P_lr = np.array(P_dc), np.vstack(P_lr)
    diff = feats["elo_diff"].to_numpy()[idxs] + ventaja_elo
    return {"y": y_all[idxs], "base": np.array(P_base), "elo": esperado_a_1x2(1 / (1 + 10 ** (-diff / 400))),
            "dc": P_dc, "lr": P_lr, "ens": w_dc * P_dc + (1 - w_dc) * P_lr,
            "mercado": df[["mH", "mD", "mA"]].iloc[idxs].to_numpy(),
            "o25": np.array(p_o25), "o25_base": np.array(b_o25), "y_o25": o25_all[idxs],
            "o25_mercado": df["mO"].to_numpy()[idxs] if "mO" in df.columns else np.full(len(idxs), np.nan),
            "btts": np.array(p_btts), "btts_base": np.array(b_btts), "y_btts": btts_all[idxs]}


def tabla_mercados_goles(R):
    """Over 2.5 y BTTS: modelo (Dixon-Coles) frente a la frecuencia histórica y, si hay, al mercado."""
    filas = {}
    mo = R["o25_mercado"]
    m_ok = ~np.isnan(mo)
    usar_m = m_ok.sum() >= 50
    s = m_ok if usar_m else np.ones(len(mo), bool)
    filas["Over 2.5 · Línea base"] = metricas_binario(R["o25_base"][s], R["y_o25"][s])
    filas["Over 2.5 · Dixon-Coles"] = metricas_binario(R["o25"][s], R["y_o25"][s])
    if usar_m:
        filas["Over 2.5 · Cuotas de mercado"] = metricas_binario(mo[s], R["y_o25"][s])
    filas["BTTS · Línea base"] = metricas_binario(R["btts_base"], R["y_btts"])
    filas["BTTS · Dixon-Coles"] = metricas_binario(R["btts"], R["y_btts"])
    return pd.DataFrame(filas).T, usar_m


def comparar_half_life(df, halves, n_test, bloque_dias=21, progreso=None):
    """Solo Dixon-Coles (rápido): Log Loss y RPS en el mismo tramo de prueba para cada vida media."""
    y_all = df["FTR"].map(ETIQ).to_numpy()
    bloques = _bloques(df, n_test, bloque_dias)
    filas, total, paso = {}, len(halves) * len(bloques), 0
    for hl in halves:
        P, idxs = [], []
        for te in bloques:
            dc = ajustar_dc(df.iloc[:te[0]], df["Date"].iloc[te[0]], hl)
            for i in te:
                lam, mu = tasas_dc(dc, df["HomeTeam"].iloc[i], df["AwayTeam"].iloc[i])
                P.append(probs_1x2(matriz(lam, mu, dc["rho"])))
            idxs.extend(te)
            paso += 1
            if progreso:
                progreso(paso / total)
        m = metricas(np.array(P), y_all[np.array(idxs)])
        filas[f"{hl} días"] = {k: m[k] for k in ("Log Loss", "RPS", "Brier")}
    return pd.DataFrame(filas).T


def comparar_ascendidos(df, half_life, n_test, bloque_dias=21, progreso=None):
    """Dixon-Coles con y sin el prior de ascendidos, sobre el mismo tramo de prueba. Además del total, mide solo los
    partidos en los que juega un equipo que no estuvo en la temporada anterior de la liga."""
    y_all = df["FTR"].map(ETIQ).to_numpy()
    nz = nuevos_por_temporada(df)
    temp = df["Season"].astype(str).to_numpy() if "Season" in df.columns else np.full(len(df), "")
    con_nuevo = np.array([(df["HomeTeam"].iloc[i] in nz.get(temp[i], ())) or (df["AwayTeam"].iloc[i] in nz.get(temp[i], ()))
                          for i in range(len(df))])
    bloques = _bloques(df, n_test, bloque_dias)
    filas, total, paso = {}, 2 * len(bloques), 0
    for nombre, flag in (("Sin prior de ascendidos", False), ("Con prior de ascendidos", True)):
        P, idxs = [], []
        for te in bloques:
            dc = ajustar_dc(df.iloc[:te[0]], df["Date"].iloc[te[0]], half_life, ascendidos=flag)
            for i in te:
                lam, mu = tasas_dc(dc, df["HomeTeam"].iloc[i], df["AwayTeam"].iloc[i])
                P.append(probs_1x2(matriz(lam, mu, dc["rho"])))
            idxs.extend(te)
            paso += 1
            if progreso:
                progreso(paso / total)
        P, idxs = np.array(P), np.array(idxs)
        m_all = metricas(P, y_all[idxs])
        sel = con_nuevo[idxs]
        fila = {"Log Loss (todos)": m_all["Log Loss"], "RPS (todos)": m_all["RPS"], "Partidos": len(idxs)}
        if sel.sum() >= 15:
            m_n = metricas(P[sel], y_all[idxs][sel])
            fila.update({"Log Loss (con ascendido)": m_n["Log Loss"], "RPS (con ascendido)": m_n["RPS"],
                         "Partidos con ascendido": int(sel.sum())})
        filas[nombre] = fila
    return pd.DataFrame(filas).T
