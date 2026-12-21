"""Backtest walk-forward: en cada bloque se reentrena solo con el pasado."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .elo_system import esperado_a_1x2
from .features import FEATS
from .models import ETIQ, ajustar_dc, entrenar_lr, matriz, predecir_lr, probs_1x2, tasas_dc


def metricas(P, y):
    P = np.clip(P, 1e-9, 1)
    P = P / P.sum(axis=1, keepdims=True)
    oh = np.eye(3)[y]
    return {"Log Loss": -np.mean(np.log(P[np.arange(len(y)), y])),
            "Brier": np.mean(np.sum((P - oh) ** 2, axis=1)),
            "Accuracy": np.mean(P.argmax(axis=1) == y)}


def tabla_calibracion(P, y):
    oh, p = np.eye(3)[y].ravel(), P.ravel()
    cat = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    t = (pd.DataFrame({"p": p, "o": oh, "c": cat}).groupby("c", observed=True)
         .agg(Predicho=("p", "mean"), Observado=("o", "mean"), N=("o", "size")).reset_index(drop=True))
    t["Ideal"] = t["Predicho"]
    return t


def aplicar_temperatura(P, temperatura):
    """Escala logits de probabilidades 1X2 manteniendo suma uno."""
    if not np.isfinite(temperatura) or temperatura <= 0:
        raise ValueError("Temperatura inválida")
    logits = np.log(np.clip(np.asarray(P, dtype=float), 1e-12, 1)) / temperatura
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def evaluar_calibracion_temporal(P, y, fraccion=0.35, minimo=50):
    """Ajusta en el tramo inicial y evalúa en el tramo posterior, en orden temporal."""
    P, y = np.asarray(P, float), np.asarray(y, int)
    corte = int(len(y) * fraccion)
    if corte < minimo or len(y) - corte < minimo:
        return None
    def perdida(log_t):
        p = aplicar_temperatura(P[:corte], np.exp(log_t))
        return -np.log(p[np.arange(corte), y[:corte]]).mean()
    ajuste = minimize_scalar(perdida, bounds=(np.log(0.5), np.log(3.0)), method="bounded")
    if not ajuste.success:
        return None
    t = float(np.exp(ajuste.x))
    return {"temperatura": t, "n_ajuste": corte, "n_prueba": len(y) - corte,
            "original": metricas(P[corte:], y[corte:]),
            "calibrado": metricas(aplicar_temperatura(P[corte:], t), y[corte:])}


def simular_apuestas(P, cuotas, y, ev_min=0.02, prob_min=0.55, kelly_frac=0.25):
    """Simula apuestas de valor (EV >= ev_min y P >= prob_min) con stake plano (1 u) y Kelly fraccionario."""
    P = np.asarray(P, dtype=float)
    cuotas = np.asarray(cuotas, dtype=float)
    y = np.asarray(y, dtype=int)
    pl_plano = []
    aciertos, cuotas_ap = [], []
    banca_kelly = 100.0

    for i in range(len(y)):
        c_row = cuotas[i]
        if np.any(np.isnan(c_row)) or np.any(c_row <= 1.0):
            continue
        p_row = P[i]
        evs = p_row * c_row - 1.0
        # Filtrar opciones que cumplen tanto probabilidad mínima como valor esperado mínimo
        cand = [j for j in range(3) if p_row[j] >= prob_min and evs[j] >= ev_min]
        if not cand:
            continue
        j = max(cand, key=lambda idx: evs[idx])
        gano = (y[i] == j)
        cuota_j = float(c_row[j])
        ganancia_u = (cuota_j - 1.0) if gano else -1.0
        pl_plano.append(ganancia_u)
        aciertos.append(1.0 if gano else 0.0)
        cuotas_ap.append(cuota_j)

        f_k = min(0.05, kelly_frac * max(0.0, evs[j] / max(cuota_j - 1.0, 1e-6)))
        banca_kelly *= (1.0 + f_k * (cuota_j - 1.0)) if gano else (1.0 - f_k)

    n_ap = len(pl_plano)
    if n_ap == 0:
        return {
            "resumen": {"Apuestas": 0, "Acierto %": 0.0, "Cuota media": 0.0,
                        "Beneficio plano (u)": 0.0, "Yield / ROI %": 0.0,
                        "Max Drawdown (u)": 0.0, "Kelly 1/4 ROI %": 0.0},
            "curva": np.array([0.0]),
        }
    curva = np.concatenate([[0.0], np.cumsum(pl_plano)])
    picos = np.maximum.accumulate(curva)
    max_dd = float(np.max(picos - curva))
    benef = float(curva[-1])
    return {
        "resumen": {
            "Apuestas": int(n_ap),
            "Acierto %": float(np.mean(aciertos) * 100.0),
            "Cuota media": float(np.mean(cuotas_ap)),
            "Beneficio plano (u)": round(benef, 2),
            "Yield / ROI %": round(benef / n_ap * 100.0, 2),
            "Max Drawdown (u)": round(max_dd, 2),
            "Kelly 1/4 ROI %": round(banca_kelly - 100.0, 2),
        },
        "curva": curva,
    }


def correr_backtest(df, feats, half_life, w_dc, n_test, bloque_dias=21, progreso=None, ventaja_elo=60.0):
    y_all = df["FTR"].map(ETIQ).to_numpy()
    ini = len(df) - n_test
    bloque_id = ((df["Date"] - df["Date"].iloc[ini]).dt.days // bloque_dias).to_numpy()
    ok_train = (feats["n_prev"] >= 5).to_numpy()
    ids = np.unique(bloque_id[ini:])
    P_dc, P_lr, P_base, P_elo, idxs = [], [], [], [], []
    dc_prev = None
    homes = df["HomeTeam"].to_numpy()
    aways = df["AwayTeam"].to_numpy()
    elo_diffs = feats["elo_diff"].to_numpy()

    for k, b in enumerate(ids):
        te = np.where(bloque_id == b)[0]
        te = te[te >= ini]
        # El corte es el inicio del día, incluso si el test empieza a mitad del día.
        corte = int(df["Date"].searchsorted(df["Date"].iloc[te[0]].normalize()))

        fecha_ref = df["Date"].iloc[corte]
        dc = ajustar_dc(df.iloc[:corte], fecha_ref, half_life, p0_prev=dc_prev)
        dc_prev = dc
        tr = np.where(ok_train[:corte])[0]

        # Recalcular el decaimiento relativo al día del corte del backtest
        dias = (fecha_ref - df["Date"].iloc[tr]).dt.days.to_numpy(float).clip(min=0)
        w = np.exp(-np.log(2) / half_life * dias)

        lr = entrenar_lr(feats.iloc[tr][FEATS], y_all[tr], sample_weight=w)
        freq_base = np.bincount(y_all[:corte], minlength=3) / corte
        tasa_emp = float(freq_base[1])

        for i in te:
            neutral = bool(df["neutral"].iloc[i] == 1) if "neutral" in df else False
            lam, mu = tasas_dc(dc, homes[i], aways[i], neutral=neutral)
            P_dc.append(probs_1x2(matriz(lam, mu, dc["rho"])))
        P_lr.append(predecir_lr(lr, feats.iloc[te][FEATS]))
        P_base.extend([freq_base] * len(te))
        localia = 1 - df["neutral"].iloc[te].fillna(0).to_numpy(float) if "neutral" in df else 1
        diff_b = elo_diffs[te] + ventaja_elo * localia
        P_elo.append(esperado_a_1x2(1.0 / (1.0 + 10.0 ** (-diff_b / 400.0)), tasa_empate=tasa_emp))
        idxs.extend(te)
        if progreso:
            progreso((k + 1) / len(ids))

    idxs = np.array(idxs)
    P_dc, P_lr, P_elo = np.array(P_dc), np.vstack(P_lr), np.vstack(P_elo)
    cols_c = ["cuota_l", "cuota_e", "cuota_v"]
    cuotas = df[cols_c].iloc[idxs].to_numpy(float) if all(c in df.columns for c in cols_c) else np.full((len(idxs), 3), np.nan)
    neutral_test = (df["neutral"].iloc[idxs].to_numpy() == 1) if "neutral" in df else np.zeros(len(idxs), bool)
    secundario = np.where(neutral_test[:, None], P_elo, P_lr)
    return {"y": y_all[idxs], "base": np.array(P_base), "elo": P_elo,
            "dc": P_dc, "lr": P_lr, "ens": w_dc * P_dc + (1 - w_dc) * secundario,
            "mercado": df[["mH", "mD", "mA"]].iloc[idxs].to_numpy(),
            "cuotas": cuotas}
