"""Resumen individual con evidencia temporal por mercado."""
import math
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from . import models as md
from .features import Estado, FEATS, construir_features, esperado_conteo_cruzado


def catalogo_mercados():
    claves = list(_eventos(*np.indices((2, 2))))
    for familia, lineas in (
        ("Córners", (8.5, 9.5, 10.5, 11.5)), ("Tiros a puerta", (6.5, 7.5, 8.5, 9.5)),
        ("Amarillas", (2.5, 3.5, 4.5, 5.5)), ("Faltas", (20.5, 22.5, 24.5, 26.5)),
    ):
        claves.extend(f"{familia}|{lado} {linea}" for linea in lineas for lado in ("Más de", "Menos de"))
    return claves


def etiqueta_mercado(clave, home, away):
    familia, nombre = clave.split("|", 1)
    nombre = (nombre.replace("Local", home).replace("Visita", away)
              .replace("local", home).replace("visita", away))
    return f"{familia} · {nombre}"


def plantilla_cotizaciones(local, visita, fecha_partido):
    return pd.DataFrame([{
        "local": local, "visita": visita, "fecha_partido": fecha_partido.isoformat(),
        "mercado": k, "cuota": "", "casa": "", "capturada_en": "", "disponible": "",
    } for k in catalogo_mercados()])


def validar_cotizaciones(registros, local, visita, fecha_partido, ahora, max_edad_min=30):
    """Acepta solo precios decimales declarados disponibles para este partido."""
    validas, avisos = {}, []
    catalogo = set(catalogo_mercados())
    for r in registros:
        try:
            clave = str(r["mercado"]).strip()
            if clave not in catalogo:
                raise ValueError("mercado desconocido")
            if (str(r["local"]).strip().casefold() != str(local).strip().casefold()
                    or str(r["visita"]).strip().casefold() != str(visita).strip().casefold()
                    or date.fromisoformat(str(r["fecha_partido"])[:10]) != fecha_partido):
                raise ValueError("partido distinto")
            if str(r.get("disponible", "")).strip().lower() not in ("true", "1", "sí", "si"):
                raise ValueError("disponibilidad sin confirmar")
            casa = str(r["casa"]).strip()
            if not casa or casa.lower() == "nan":
                raise ValueError("falta la casa")
            cuota = float(r["cuota"])
            if not math.isfinite(cuota) or cuota <= 1:
                raise ValueError("cuota decimal inválida")
            capturada = pd.Timestamp(r["capturada_en"])
            if pd.isna(capturada) or capturada.tzinfo is None or ahora.tzinfo is None:
                raise ValueError("la hora necesita zona horaria")
            edad = (pd.Timestamp(ahora) - capturada).total_seconds() / 60
            if edad < 0 or edad > max_edad_min:
                raise ValueError("cuota vencida o con hora futura")
            if fecha_partido < ahora.date():
                raise ValueError("partido pasado")
            dato = {"cuota": cuota, "casa": casa, "capturada_en": capturada.isoformat()}
            if clave not in validas or cuota > validas[clave]["cuota"]:
                validas[clave] = dato
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            avisos.append(str(exc))
    return validas, avisos


def _eventos(i, j):
    """Máscaras de mercados binarios, expresadas en roles local/visita."""
    eventos = {
        "Resultado|Local": i > j, "Resultado|Empate": i == j, "Resultado|Visita": i < j,
        "Doble oportunidad|1X": i >= j, "Doble oportunidad|X2": i <= j,
        "Doble oportunidad|12": i != j,
        "Ambos marcan|Sí": (i > 0) & (j > 0), "Ambos marcan|No": (i == 0) | (j == 0),
        "Equipo|Solo anota local": (i > 0) & (j == 0),
        "Equipo|Solo anota visita": (j > 0) & (i == 0),
        "Equipo|Local anota": i > 0, "Equipo|Visita anota": j > 0,
        "Equipo|Local no anota": i == 0, "Equipo|Visita no anota": j == 0,
    }
    for linea in (1.5, 2.5, 3.5, 4.5):
        eventos[f"Goles|Más de {linea}"] = i + j > linea
        eventos[f"Goles|Menos de {linea}"] = i + j < linea
    # Líneas de medio gol, sin devoluciones ni liquidaciones parciales.
    for lado, diff in (("Local", i - j), ("Visita", j - i)):
        for linea in (-1.5, 0.5, 1.5):
            eventos[f"Hándicap|{lado} {linea:+g}"] = diff + linea > 0
    return eventos


def probabilidades_marcador(M):
    i, j = np.indices(M.shape)
    return {k: float(M[v].sum()) for k, v in _eventos(i, j).items()}


def conteos(estado, historial, home, away, fecha, half_life):
    """Mismo estimador de conteos para el resumen actual y su prueba histórica."""
    salida = {}
    for familia, favor, contra, ch, ca, lineas in (
        ("Córners", "C", "CA", "HC", "AC", (8.5, 9.5, 10.5, 11.5)),
        ("Tiros a puerta", "ST", "STA", "HST", "AST", (6.5, 7.5, 8.5, 9.5)),
        ("Amarillas", "Y", "YA", "HY", "AY", (2.5, 3.5, 4.5, 5.5)),
        ("Faltas", "F", "FA", "HF", "AF", (20.5, 22.5, 24.5, 26.5)),
    ):
        if ch not in historial or ca not in historial:
            continue
        validos = historial[[ch, ca, "Date", "HomeTeam", "AwayTeam"]].dropna()
        if len(validos) < 50:
            continue
        # Exigir observaciones reales suficientes de ambos equipos.
        def n_equipo(eq):
            return int(((validos.HomeTeam == eq) | (validos.AwayTeam == eq)).sum())
        if min(n_equipo(home), n_equipo(away)) < 5:
            continue
        eh, ea = esperado_conteo_cruzado(estado, estado, home, away, favor, contra)
        if not np.isfinite(eh + ea) or eh + ea <= 0:
            continue
        mask = (validos.HomeTeam.isin([home, away]) | validos.AwayTeam.isin([home, away]))
        sub = validos.loc[mask] if mask.sum() >= 15 else validos
        dias = (pd.Timestamp(fecha) - sub.Date).dt.days.to_numpy(float).clip(min=0)
        pesos = np.exp(-np.log(2) * dias / half_life)
        if pesos.sum() <= 0:
            continue
        r = md.dispersion_nb((sub[ch] + sub[ca]).reset_index(drop=True), weights=pesos)
        for linea in lineas:
            p = md.prob_over_nb(eh + ea, r, [linea])[linea]
            for lado, prob in (("Más de", p), ("Menos de", 1 - p)):
                salida[f"{familia}|{lado} {linea}"] = {
                    "prob": float(prob), "media": float(eh + ea), "r": float(r),
                    "linea": linea, "mas": lado == "Más de",
                }
    return salida


def candidatos(M, s_matrices, estado, historial, home, away, fecha, half_life, sigma_mult):
    """Devuelve estimaciones individuales y sensibilidad de cada mercado."""
    p = probabilidades_marcador(M)
    simuladas = [probabilidades_marcador(m) for m in s_matrices]
    out = {k: {"prob": v, "muestras": [s[k] for s in simuladas]} for k, v in p.items()}
    for k, c in conteos(estado, historial, home, away, fecha, half_life).items():
        medias = c["media"] * np.asarray(sigma_mult, float)
        ps = nbinom.sf(math.floor(c["linea"]), c["r"], c["r"] / (c["r"] + medias))
        ps = ps.tolist()
        out[k] = {"prob": c["prob"], "muestras": ps if c["mas"] else [1 - x for x in ps]}
    return out


def evidencia_temporal(df, half_life, w_dc, n_test=180):
    """Reserva el último tramo completo para evaluar modelos ajustados en el pasado."""
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    if len(df) < 350:
        return {}
    fecha_corte = df.Date.iloc[max(0, len(df) - n_test)].normalize()
    corte = int(df.Date.searchsorted(fecha_corte))
    if corte < 200 or len(df) - corte < 80:
        return {}
    train = df.iloc[:corte].reset_index(drop=True)
    feats, _ = construir_features(df)
    dc, lr = md.entrenar_produccion(train, feats.iloc[:corte].reset_index(drop=True), half_life)
    estado = Estado()
    registros = {}
    for fecha, grupo in df.groupby(df.Date.dt.normalize(), sort=False):
        for idx, r in grupo.iterrows():
            if idx < corte:
                continue
            h, a = r.HomeTeam, r.AwayTeam
            neutral = bool(r.get("neutral", 0) == 1)
            lam, mu = md.tasas_dc(dc, h, a, neutral=neutral)
            M = md.matriz(lam, mu, dc["rho"])
            if neutral:
                otro = estado.elo.prob_1x2(h, a, True, tasa_empate=float((train.FTR == "D").mean()))
            else:
                otro = md.predecir_lr(lr, feats.loc[[idx], FEATS])[0]
            M = md.reconciliar_matriz(M, w_dc * md.probs_1x2(M) + (1 - w_dc) * otro)
            probs = probabilidades_marcador(M)
            gl, gv = int(r.FTHG), int(r.FTAG)
            aciertos = _eventos(np.array(gl), np.array(gv))
            for k, p in probs.items():
                registros.setdefault(k, []).append((p, float(aciertos[k])))
            previos = df.iloc[:int(grupo.index[0])]
            cs = conteos(estado, previos, h, a, fecha, half_life)
            for k, c in cs.items():
                col = {"Córners": ("HC", "AC"), "Tiros a puerta": ("HST", "AST"),
                       "Amarillas": ("HY", "AY"), "Faltas": ("HF", "AF")}[k.split("|")[0]]
                if pd.isna(r[col[0]]) or pd.isna(r[col[1]]):
                    continue
                total = r[col[0]] + r[col[1]]
                y = total > c["linea"] if c["mas"] else total < c["linea"]
                registros.setdefault(k, []).append((c["prob"], float(y)))
        for r in grupo.to_dict("records"):
            estado.update(r)
    return {k: np.asarray(v, float) for k, v in registros.items()}


def evaluar_cotizada(clave, c, datos, precio, minimo=80, cuota_min=1.30, cuota_max=3.50, ev_min=0.03):
    """Devuelve el diagnóstico de una cuota validada y el motivo de descarte."""
    if c is None:
        return {"Motivo": "Sin datos para estimar este mercado"}
    prob, cuota = float(c["prob"]), float(precio["cuota"])
    fila = {"clave": clave, "Categoría": clave.split("|")[0], "Probabilidad": prob,
            "Cuota": cuota, "Casa": precio["casa"], "Capturada": precio["capturada_en"],
            "Prob. implícita": 1 / cuota, "EV modelo": prob * cuota - 1}
    if not cuota_min <= cuota <= cuota_max:
        return {**fila, "Motivo": "Cuota fuera del rango elegido"}
    if datos is None or len(datos) < minimo:
        return {**fila, "Motivo": "Historial insuficiente"}
    p, y = datos[:, 0], datos[:, 1]
    brier = float(np.mean((p - y) ** 2))
    base = float(np.mean((y - y.mean()) ** 2))
    skill = 1 - brier / base if base > 0 else -1.0
    muestras = np.asarray(c["muestras"], float)
    if not np.isfinite(muestras).all() or not np.isfinite(prob):
        return {**fila, "Motivo": "Estimación inválida"}
    p10, p90 = np.percentile(muestras, [10, 90])
    cerca = np.abs(p - prob) <= 0.12
    n = int(cerca.sum())
    fila.update({"P10": float(p10), "P90": float(p90), "N histórico": len(y),
                 "N comparable": n, "Brier": brier, "Habilidad Brier": skill})
    if n < 20:
        return {**fila, "Motivo": "Menos de 20 casos históricos comparables"}
    if prob < 0.45 or p10 < 0.45:
        return {**fila, "Motivo": "Probabilidad prudente inferior al 45%"}
    if skill < 0.02:
        return {**fila, "Motivo": "El modelo no supera la frecuencia base en Brier"}
    observado, esperado = float(y[cerca].mean()), float(p[cerca].mean())
    z = 1.96
    inferior = (observado + z*z/(2*n) - z*math.sqrt(observado*(1-observado)/n + z*z/(4*n*n))) / (1 + z*z/n)
    if abs(observado - esperado) > 0.12 or inferior < 0.50:
        return {**fila, "Motivo": "Calibración comparable insuficiente"}
    # Reducción heurística por sensibilidad y calibración histórica.
    p_prudente = max(0.0, min(prob, float(p10), prob + inferior - esperado))
    ev_prudente = p_prudente * cuota - 1
    fila.update({"P10": float(p10), "P90": float(p90), "N histórico": len(y),
                 "N comparable": n, "Frecuencia observada": observado, "Brier": brier,
                 "Habilidad Brier": skill, "Error calibración": abs(observado - esperado),
                 "Prob. prudente": p_prudente, "EV prudente": ev_prudente})
    if prob - 1 / cuota > 0.20:
        return {**fila, "Motivo": "Diferencia con la cuota demasiado grande"}
    if ev_prudente < ev_min:
        return {**fila, "Motivo": "EV prudente insuficiente"}
    return {**fila, "Motivo": "Cumple filtros", "_score": ev_prudente}


def seleccionar(candidatos_actuales, evidencia, max_picks=3, minimo=80, M=None,
                cuotas=None, cuota_min=1.30, cuota_max=3.50, ev_min=0.03):
    """Evalúa solo mercados con cotización validada y valor esperado conservador."""
    if max_picks <= 0:
        return []
    elegibles = []
    for clave, precio in (cuotas or {}).items():
        fila = evaluar_cotizada(clave, candidatos_actuales.get(clave), evidencia.get(clave), precio,
                                minimo, cuota_min, cuota_max, ev_min)
        if fila["Motivo"] == "Cumple filtros":
            elegibles.append(fila)
    elegibles.sort(key=lambda x: x["_score"], reverse=True)
    elegidos, familias = [], set()
    mascaras = _eventos(*np.indices(M.shape)) if M is not None else {}
    for c in elegibles:
        if c["Categoría"] in familias:
            continue
        if c["clave"] in mascaras:
            actual = mascaras[c["clave"]]
            repetido = False
            for previo in elegidos:
                if previo["clave"] not in mascaras:
                    continue
                otra = mascaras[previo["clave"]]
                union = float(M[actual | otra].sum())
                if union > 0 and float(M[actual & otra].sum()) / union >= 0.85:
                    repetido = True
                    break
            if repetido:
                continue
        familias.add(c["Categoría"])
        elegidos.append(c)
        if len(elegidos) >= max_picks:
            break
    return elegidos

def semaforo(candidatos_actuales, evidencia, cuotas, M=None, cuota_min=1.30,
             cuota_max=3.50, ev_min=0.03, contexto_validado=True):
    """Devuelve opciones respaldadas o una alternativa orientativa claramente clasificada."""
    diagnosticos = []
    for clave, precio in (cuotas or {}).items():
        c = candidatos_actuales.get(clave)
        if not c:
            continue
        prob = float(c["prob"])
        muestras = np.asarray(c.get("muestras", []), dtype=float)
        cuota = float(precio["cuota"])
        if (not np.isfinite(prob) or not 0 <= prob <= 1 or not np.isfinite(cuota)
                or cuota <= 1 or muestras.size == 0 or not np.isfinite(muestras).all()
                or np.any((muestras < 0) | (muestras > 1))):
            continue
        d = evaluar_cotizada(clave, c, evidencia.get(clave), precio,
                             cuota_min=cuota_min, cuota_max=cuota_max, ev_min=ev_min)
        p10, p90 = np.percentile(muestras, [10, 90])
        ev = prob * cuota - 1
        rango = cuota_min <= cuota <= cuota_max
        diferencia = prob - 1 / cuota
        if contexto_validado and d["Motivo"] == "Cumple filtros":
            luz, motivo_luz = "Verde", "Cumple filtros históricos y de precio"
        elif rango and prob >= 0.45 and p10 >= 0.45 and ev >= ev_min and diferencia <= 0.20:
            luz = "Amarillo"
            motivo_luz = d["Motivo"] if contexto_validado else "Contexto sin validación histórica equivalente"
        else:
            luz = "Rojo"
            if not rango:
                motivo_luz = "Cuota fuera del rango configurado"
            elif prob < 0.45 or p10 < 0.45:
                motivo_luz = "Probabilidad o sensibilidad inferior al 45%"
            elif diferencia > 0.20:
                motivo_luz = "Diferencia excesiva entre modelo y cuota"
            else:
                motivo_luz = "Valor esperado estimado inferior al mínimo"
        diagnosticos.append({**d, "clave": clave, "Cuota": cuota, "Casa": precio["casa"],
                             "Capturada": precio["capturada_en"], "Probabilidad": prob,
                             "Prob. implícita": 1 / cuota, "EV modelo": ev,
                             "P10": float(p10), "P90": float(p90), "Luz": luz, "Motivo luz": motivo_luz,
                             "En rango": rango, "Diferencia": diferencia})
    if not diagnosticos:
        return [], []
    por_clave = {d["clave"]: d for d in diagnosticos}
    if contexto_validado:
        precios_validos = {k: cuotas[k] for k in por_clave}
        verdes = seleccionar(candidatos_actuales, evidencia, max_picks=3, M=M, cuotas=precios_validos,
                            cuota_min=cuota_min, cuota_max=cuota_max, ev_min=ev_min)
        if verdes:
            return [por_clave[d["clave"]] for d in verdes], diagnosticos
    # Una alternativa amarilla o roja sirve para explicar el análisis, sin recomendar apostar.
    prioridad = {"Verde": 2, "Amarillo": 1, "Rojo": 0}
    mejor = max(diagnosticos, key=lambda d: (
        prioridad[d["Luz"]], d["En rango"], d["Diferencia"] <= 0.20,
        min(d["Probabilidad"], d["P10"]) * d["Cuota"] - 1,
    ))
    return [mejor], diagnosticos
