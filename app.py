# ==============================================================================
# 📱 ULTIMATE AI V15.1 - Ligas de clubes (football-data.co.uk) + modo europeo
# Mercados coherentes con el 1X2, primer tiempo, árbitro, calibración y valor vs cuotas
# Ejecutar:  streamlit run app.py
# ==============================================================================
import math
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from engine import backtest as bt
from engine import data_bot, db
from engine import features as ft
from engine import models as md
from engine.config import ELO_A_LOG, LIGAS
from engine.elo_system import prob_cruzada

st.set_page_config(page_title="Ultimate AI V15.1", page_icon="⚽", layout="centered")
st.title("⚽ ULTIMATE AI V15.1")
st.caption("Dixon-Coles + Elo + clasificador · Solo ligas de clubes · Datos: football-data.co.uk")

LIGAS_EU = [n for n, c in LIGAS.items() if c["europa"]]
TEMP_EXTRA = 3          # temporadas europeas anteriores a las 2 últimas (más historial = modelo más estable)


# ------------------------------ utilidades -----------------------------------
def ejecutar(fn, *args, **kw):
    barra = st.progress(0.0, text="Iniciando...")
    try:
        res = fn(*args, progreso=lambda f, t="": barra.progress(min(max(f, 0.0), 1.0), text=t), **kw)
    except Exception as e:
        barra.empty()
        st.error(f"{type(e).__name__}: {e}")
        return None
    barra.empty()
    st.cache_data.clear()
    return res


@st.cache_data(show_spinner="Preparando liga (Elo, features, modelos)...")
def preparar_liga(codigo, half_life, n_partidos, ultima_fecha):
    # n_partidos y ultima_fecha solo sirven de clave de caché: si llegan datos nuevos, se recalcula.
    df = db.cargar_partidos(codigo)
    if len(df) < 200:
        return None
    feats, est = ft.construir_features(df)
    dc, lr = md.entrenar_produccion(df, feats, half_life)
    return {"df": df, "feats": feats, "estado": est, "dc": dc, "lr": lr}


def liga_lista(codigo, half_life):
    with db.sesion() as con:
        r = con.execute("SELECT COUNT(*), MAX(fecha) FROM partidos WHERE competicion=?", (codigo,)).fetchone()
    return preparar_liga(codigo, half_life, int(r[0]), str(r[1]))


@st.cache_data(show_spinner=False)
def k_teorico(c1, ha1, rho1, c2, ha2, rho2):
    """Conversión Elo -> escala log que iguala el efecto de Dixon-Coles al de Elo para esta pareja de ligas."""
    return md.elo_a_log_para([dict(c=c1, ha=ha1, rho=rho1), dict(c=c2, ha=ha2, rho=rho2)])


def esperados(est_h, est_a, home, away, favor, contra, dh, ch, da, ca):
    """Conteo esperado de local y visita (EWMA propio + lo que el rival suele provocar); si falta, media de liga."""
    eh, ea = ft.esperado_conteo_cruzado(est_h, est_a, home, away, favor, contra)
    return (dh[ch].mean() if np.isnan(eh) else eh), (da[ca].mean() if np.isnan(ea) else ea)


def tabla_pct(d):
    return pd.DataFrame({"Probabilidad %": {k: v * 100 for k, v in d.items()}}).round(1)


# ------------------------------- sidebar --------------------------------------
with st.sidebar:
    st.header("⚙️ Parámetros")
    half_life = st.slider("Vida media del peso temporal (días)", 90, 900, 365, step=30)
    w_dc = st.slider("Peso de Dixon-Coles en el ensemble", 0.0, 1.0, 0.6, step=0.1)
    liga_principal = st.selectbox("🏆 Liga (ranking y backtest)", list(LIGAS))
    usar_calib = st.checkbox("Aplicar calibración del backtest (si existe)", value=True,
                             help="Se activa cuando el backtest de la liga demuestra que calibrar mejora el Log Loss.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔮 Predicción", "🏅 Ranking Elo", "📈 Backtest", "🗄️ Datos", "ℹ️ Metodología"])

# ------------------------------- primera carga --------------------------------
with db.sesion() as con:
    if db.total_partidos(con) == 0:
        with st.spinner("Primera ejecución: descargando todas las ligas de football-data.co.uk..."):
            n, av = data_bot.ingestar_ligas(con, list(LIGAS), extra_temporadas=TEMP_EXTRA, anios_xlsx=3)
        for a in av:
            st.warning(a)
        st.cache_data.clear()

# Bases creadas con una versión anterior no tienen faltas/tarjetas/1er tiempo/árbitro: se completan una vez por sesión.
if not st.session_state.get("refresco_columnas"):
    st.session_state["refresco_columnas"] = True
    with db.sesion() as con:
        r = con.execute("SELECT COUNT(*), COUNT(faltas_l), COUNT(ht_l), COUNT(arbitro) FROM partidos "
                        "WHERE competicion IN ('E0','E1','D1','SP1','I1','F1','P1','T1')").fetchone()
        if r[0] > 0 and (r[1] == 0 or r[2] == 0 or r[3] == 0):
            pend = [n for n, c in LIGAS.items() if c["fuente"] == "csv"]
            with st.spinner("Actualizando datos (faltas, tarjetas, 1er tiempo, árbitro y cuotas Over/Under)..."):
                data_bot.ingestar_ligas(con, pend, extra_temporadas=TEMP_EXTRA)
            st.cache_data.clear()

# ----------------------------------- DATOS ------------------------------------
with tab4:
    with db.sesion() as con:
        st.dataframe(db.resumen_por_liga(con), use_container_width=True, hide_index=True)
    sel = st.multiselect("Ligas a descargar / actualizar", list(LIGAS), default=list(LIGAS))
    c1, c2 = st.columns(2)
    extra = c1.slider("Temporadas europeas anteriores (además de las 2 últimas)", 0, 5, TEMP_EXTRA,
                      help="Más historial mejora la estabilidad del modelo en las ligas con CSV por temporada.")
    anios = c2.slider("Años de historial (Brasil, Argentina, Japón, China, EE. UU.)", 1, 8, 3)
    if st.button("🔄 Descargar / actualizar", use_container_width=True):
        with db.sesion() as con:
            r = ejecutar(lambda progreso: data_bot.ingestar_ligas(con, sel, extra, anios, progreso))
        if r:
            st.success(f"{r[0]} partidos procesados")
            for a in r[1]:
                st.warning(a)
    if st.button("🧹 Limpiar caché de cálculos"):
        st.cache_data.clear()
        st.rerun()

# ------------------------------ liga principal --------------------------------
P_main = liga_lista(LIGAS[liga_principal]["codigo"], half_life)

# ------------------------------- PREDICCIÓN -----------------------------------
with tab1:
    cruzado = st.checkbox("🌍 Partido europeo entre ligas distintas (Champions / Europa / Conference League)")
    neutral = st.checkbox("Cancha neutral (ej. una final)", value=False)

    if cruzado:
        l1, l2 = st.columns(2)
        lig_h = l1.selectbox("Liga del local", LIGAS_EU, index=0, key="lig_h")
        lig_a = l2.selectbox("Liga de la visita", LIGAS_EU, index=min(3, len(LIGAS_EU) - 1), key="lig_a")
    else:
        lig_h = lig_a = liga_principal

    P_h = P_main if lig_h == liga_principal else liga_lista(LIGAS[lig_h]["codigo"], half_life)
    P_a = P_h if lig_a == lig_h else liga_lista(LIGAS[lig_a]["codigo"], half_life)
    if P_h is None or P_a is None:
        st.info("Una de las ligas no tiene datos suficientes (mínimo 200 partidos). Ve a **🗄️ Datos**.")
        st.stop()

    fuerza, k_elo = {}, ELO_A_LOG
    if cruzado:
        with st.expander("⚖️ Fuerza relativa de las ligas (supuesto editable)"):
            st.caption("Los archivos solo contienen partidos de cada liga contra sí misma, así que la diferencia de "
                       "nivel entre ligas NO se puede estimar con los datos. Estos valores (puntos Elo, Premier = 0) "
                       "son un supuesto inicial: ajústalos según tu criterio; los resultados dependen de ellos.")
            fuerza = {n: st.slider(n, -400, 100, int(LIGAS[n]["fuerza"]), step=5, key=f"fz_{n}") for n in LIGAS_EU}
            d1, d2 = P_h["dc"], P_a["dc"]
            k_teo = k_teorico(d1["c"], d1["ha"], d1["rho"], d2["c"], d2["ha"], d2["rho"])
            k_elo = st.slider("Conversión puntos Elo → goles (escala log)", 0.0005, 0.0040, float(round(k_teo, 4)),
                              step=0.0001, format="%.4f", key=f"kelo_{lig_h}_{lig_a}",
                              help="Con este valor, X puntos Elo de diferencia mueven la probabilidad en Dixon-Coles "
                                   "lo mismo que en el Elo. Por defecto se calcula con el nivel de goles de las dos ligas.")
            emp = [(n, md.estimar_elo_a_log(P["dc"], P["estado"].elo.ratings))
                   for n, P in ((lig_h, P_h), (lig_a, P_a) if lig_a != lig_h else (None, None)) if P is not None]
            txt = " · ".join(f"{LIGAS[n]['codigo']}: {e['k']:.4f} (r={e['r']:.2f}, n={e['n']})" for n, e in emp if e)
            st.caption(f"Valor teórico para este cruce: {k_teo:.4f}."
                       + (f" Contraste empírico dentro de cada liga (calidad Dixon-Coles frente a Elo): {txt}. "
                          "Suele quedar algo por debajo porque ambas medidas tienen ruido." if txt else ""))
    cross = cruzado and lig_h != lig_a

    with db.sesion() as con:
        eq_h = data_bot.obtener_equipos_vigentes(con, LIGAS[lig_h]["codigo"])
        eq_a = data_bot.obtener_equipos_vigentes(con, LIGAS[lig_a]["codigo"])

    c1, c2 = st.columns(2)
    home = c1.selectbox("🏠 Local:", eq_h, index=0)
    away = c2.selectbox("✈️ Visita:", eq_a, index=min(1, len(eq_a) - 1) if eq_a else 0)
    fecha = pd.Timestamp(st.date_input("📅 Fecha del partido", value=date.today()))

    arbitro = None
    if not cross:
        lista_arb = ft.arbitros_vigentes(P_h["df"])
        if lista_arb:
            sel_arb = st.selectbox("🧑‍⚖️ Árbitro (opcional, afecta tarjetas y faltas)", ["(sin dato)"] + lista_arb)
            arbitro = None if sel_arb == "(sin dato)" else sel_arb

    with st.expander("🎛️ Escenario (ajustes manuales)"):
        st.caption("Si modificas algo se usa solo Dixon-Coles (Elo y clasificador no admiten ajustes manuales).")
        s1, s2 = st.columns(2)
        att_h = s1.slider("Ataque local %", -40, 40, 0)
        att_a = s2.slider("Ataque visita %", -40, 40, 0)
        def_h = s1.slider("Debilidad defensa local %", -40, 40, 0)
        def_a = s2.slider("Debilidad defensa visita %", -40, 40, 0)
        sigma = st.slider("Incertidumbre del modelo (σ)", 0.0, 0.30, 0.12, step=0.02)

    with st.expander("💱 Comparar con cuotas (opcional)"):
        q1, q2, q3 = st.columns(3)
        o_h = q1.number_input("Cuota 1", 0.0, 100.0, 0.0, step=0.05)
        o_d = q2.number_input("Cuota X", 0.0, 100.0, 0.0, step=0.05)
        o_a = q3.number_input("Cuota 2", 0.0, 100.0, 0.0, step=0.05)
        q4, q5 = st.columns(2)
        o_ov = q4.number_input("Cuota Over 2.5", 0.0, 100.0, 0.0, step=0.05)
        o_un = q5.number_input("Cuota Under 2.5", 0.0, 100.0, 0.0, step=0.05)

    if st.button("🚀 CALCULAR PARTIDO", use_container_width=True):
        if home == away and not cross:
            st.error("⚠️ Selecciona equipos distintos.")
            st.stop()
        est_h, est_a = P_h["estado"], P_a["estado"]
        dh, da = P_h["df"], P_a["df"]
        fz_h, fz_a = fuerza.get(lig_h, 0), fuerza.get(lig_a, 0)

        # ¿Qué permite el archivo de cada liga? Si no hay ninguna estadística -> modo básico.
        cap_h, cap_a = ft.capacidades(dh), ft.capacidades(da)
        disp = {k: cap_h[k] and cap_a[k] for k in cap_h}
        basico = not any(disp.values())

        if cross:
            lam, mu, rho = md.tasas_cruzadas(P_h["dc"], P_a["dc"], home, away,
                                             fz_h * k_elo, fz_a * k_elo, neutral)
            p_elo = prob_cruzada(est_h.elo.rating(home) + fz_h, est_a.elo.rating(away) + fz_a, neutral)
        else:
            lam, mu = md.tasas_dc(P_h["dc"], home, away, neutral)
            rho = P_h["dc"]["rho"]
            p_elo = est_h.elo.prob_1x2(home, away, neutral)
        lam *= (1 + att_h / 100) * (1 + def_a / 100)
        mu *= (1 + att_a / 100) * (1 + def_h / 100)
        M = md.matriz(lam, mu, rho)
        p_dc = md.probs_1x2(M)

        p_lr = np.full(3, np.nan)
        if not cross:
            f = est_h.features(home, away, fecha)
            p_lr = md.predecir_lr(P_h["lr"], pd.DataFrame([f])[ft.FEATS])[0]

        escenario = any([att_h, att_a, def_h, def_a])
        if escenario:
            p_fin, usado = p_dc, "solo Dixon-Coles (escenario manual)"
        elif cross or neutral:
            p_fin = w_dc * p_dc + (1 - w_dc) * p_elo
            usado = "Dixon-Coles + Elo (el clasificador se entrenó solo con partidos de liga en cancha local)"
        else:
            p_fin, usado = w_dc * p_dc + (1 - w_dc) * p_lr, "Dixon-Coles + clasificador"

        # Calibración aprendida en el backtest de ESTA liga y con estos mismos parámetros
        calib = st.session_state.get("calib")
        calibrado = False
        if (usar_calib and calib and not (cross or neutral or escenario) and lig_h == liga_principal
                and calib["clave"] == (liga_principal, half_life, w_dc)):
            p_fin = bt.aplicar_calibrador(calib["obj"], p_fin)[0]
            calibrado = True
            usado += f" · calibrado ({calib['obj']['metodo']})"

        # La matriz de marcadores se reescala al 1X2 final: todos los mercados cuadran con lo que se muestra.
        M = md.ajustar_a_1x2(M, p_fin)
        grupos, ah = md.mercados_extendidos(M)

        # Incertidumbre de la tasa de goles (Monte Carlo sobre Dixon-Coles)
        rng = np.random.default_rng(0)
        s_1x2, s_o25 = [], []
        for _ in range(300):
            Ms = md.matriz(lam * math.exp(rng.normal(0, sigma)), mu * math.exp(rng.normal(0, sigma)), rho)
            s_1x2.append(md.probs_1x2(Ms))
            s_o25.append(md.mercados_goles(Ms)["Over 2.5"])
        s_1x2 = np.array(s_1x2)
        lo, hi = np.percentile(s_1x2, 10, axis=0), np.percentile(s_1x2, 90, axis=0)

        st.subheader(f"{home} vs {away}")
        for eq_, dcx in ((home, P_h["dc"]), (away, P_a["dc"])):
            if eq_ in dcx.get("nuevos", ()):
                st.caption(f"🆕 {eq_} no jugó la temporada anterior en esta liga: su ataque y su defensa se encogen hacia el "
                           f"perfil medio de los ascendidos de la liga (ataque {dcx['att0']:+.2f}, defensa {dcx['dfn0']:+.2f}, "
                           f"medido con {dcx['n_prior']} equipos-temporada), no hacia un equipo medio.")
        if basico:
            st.caption("Esta liga no incluye estadísticas de córners, tiros, faltas ni tarjetas en los datos: "
                       "se muestran solo la probabilidad de ganador y los mercados que salen de los goles.")
        else:
            st.caption(f"Elo interno: {est_h.elo.rating(home):.0f} vs {est_a.elo.rating(away):.0f}"
                       + (" · cancha neutral" if neutral else "") + f" · Modelo: {usado}")
        if cross:
            st.warning("Partido entre ligas: el resultado depende del supuesto de fuerza relativa de cada liga "
                       "(ver el panel ⚖️). No hay datos propios para validarlo.")

        # ---- Ganador (todas las ligas) ----
        for col, nombre, i in zip(st.columns(3), ["Local", "Empate", "Visita"], range(3)):
            col.metric(nombre, f"{p_fin[i] * 100:.1f}%")
            col.caption(f"incert. λ/μ {lo[i] * 100:.0f}–{hi[i] * 100:.0f}%")
            col.progress(float(p_fin[i]))
        doble = {"1X (local o empate)": p_fin[0] + p_fin[1], "X2 (visita o empate)": p_fin[1] + p_fin[2],
                 "12 (sin empate)": p_fin[0] + p_fin[2]}
        st.dataframe(tabla_pct(doble), use_container_width=True)

        # ---- Goles y mercados derivados (todas las ligas) ----
        st.markdown("#### ⚽ Goles")
        g1, g2, g3 = st.columns(3)
        g1.metric(home[:14], f"{lam:.2f}")
        g2.metric(away[:14], f"{mu:.2f}")
        g3.metric("Total esperado", f"{lam + mu:.2f}")
        st.caption("Todos los mercados de goles salen de una matriz de marcadores reescalada al 1X2 mostrado, "
                   "por eso son coherentes entre sí. "
                   f"Over 2.5 con incertidumbre de λ/μ: rango {np.percentile(s_o25, 10) * 100:.0f}–"
                   f"{np.percentile(s_o25, 90) * 100:.0f}%.")
        cA, cB = st.columns(2)
        cA.markdown("**Goles totales**")
        cA.dataframe(tabla_pct(grupos["Goles totales"]), use_container_width=True)
        cB.markdown("**BTTS y portería a cero**")
        cB.dataframe(tabla_pct(grupos["BTTS y portería a cero"]), use_container_width=True)

        st.markdown("#### 🎯 Marcadores más probables")
        ts = md.top_marcadores(M, 5)
        for col, (sc, pr) in zip(st.columns(len(ts)), ts):
            col.metric(sc, f"{pr * 100:.1f}%")

        with st.expander("➕ Goles por equipo, combinados y total exacto"):
            st.markdown("**Goles por equipo** (local / visita)")
            st.dataframe(tabla_pct(grupos["Goles por equipo"]), use_container_width=True)
            st.markdown("**Combinados y otros**")
            st.dataframe(tabla_pct(grupos["Combinados y otros"]), use_container_width=True)
            st.markdown("**Total exacto de goles**")
            st.dataframe(tabla_pct(grupos["Total exacto de goles"]), use_container_width=True)

        with st.expander("⚖️ Hándicap asiático (línea sumada al LOCAL)"):
            tah = pd.DataFrame({f"Local {h:+.1f}": [a * 100, d * 100, p * 100] for h, (a, d, p) in ah.items()},
                               index=["Gana %", "Devuelve %", "Pierde %"]).T
            st.dataframe(tah.round(1), use_container_width=True)
            st.caption("Para la visita, usa la línea contraria: Visita +1.5 equivale a Local −1.5 invertido (Gana ↔ Pierde).")

        # ---- Primer tiempo (solo ligas con HTHG/HTAG, y no entre ligas) ----
        pt = None if cross else (md.prop_primer_tiempo(dh))
        if pt is not None:
            mit = md.mercados_mitades(lam, mu, pt[0], pt[1])
            with st.expander("⏱️ Primer tiempo (aproximación por mitades independientes)"):
                st.caption(f"En esta liga el {pt[0] * 100:.0f}% de los goles del local y el {pt[1] * 100:.0f}% de los de la "
                           "visita caen en el 1er tiempo. Se usan λ y μ de Dixon-Coles; no incluye el ensemble ni ρ, "
                           "así que el 1X2 final implícito puede diferir ligeramente del mostrado arriba.")
                h1 = mit["ht_1x2"]
                st.dataframe(tabla_pct({"Local gana al descanso": h1[0], "Empate al descanso": h1[1],
                                        "Visita gana al descanso": h1[2], **mit["lineas_1t"], **mit["mitad"]}),
                             use_container_width=True)
                et = ["Local", "Empate", "Visita"]
                st.markdown("**Descanso / final (HT/FT)**")
                st.dataframe(pd.DataFrame(mit["htft"] * 100, index=[f"Desc. {e}" for e in et],
                                          columns=[f"Final {e}" for e in et]).round(1), use_container_width=True)

        # ---- Valor frente a cuotas (si se ingresaron) ----
        filas_v = {}
        if min(o_h, o_d, o_a) > 1:
            pm = md.quitar_margen_potencia([o_h, o_d, o_a])
            for k_, nom, o in zip(range(3), ["Local (1)", "Empate (X)", "Visita (2)"], [o_h, o_d, o_a]):
                filas_v[nom] = {"Modelo %": p_fin[k_] * 100, "Mercado s/margen %": pm[k_] * 100, "Cuota": o,
                                "EV %": (p_fin[k_] * o - 1) * 100}
        if min(o_ov, o_un) > 1:
            pm2 = md.quitar_margen_potencia([o_ov, o_un])
            po = grupos["Goles totales"]["Over 2.5"]
            for nom, p_m, p_k, o in (("Over 2.5", po, pm2[0], o_ov), ("Under 2.5", 1 - po, pm2[1], o_un)):
                filas_v[nom] = {"Modelo %": p_m * 100, "Mercado s/margen %": p_k * 100, "Cuota": o,
                                "EV %": (p_m * o - 1) * 100}
        if filas_v:
            st.markdown("#### 💱 Modelo vs mercado")
            st.dataframe(pd.DataFrame(filas_v).T.style.format({"Modelo %": "{:.1f}", "Mercado s/margen %": "{:.1f}",
                                                               "Cuota": "{:.2f}", "EV %": "{:+.1f}"}),
                         use_container_width=True)
            st.caption("Un EV muy alto casi siempre indica un error del modelo, no una oportunidad: el mercado de cierre "
                       "es muy eficiente. Usa esta tabla para detectar dónde discrepas y por qué.")

        if not basico:
            p_o = [p_elo[0], p_dc[0], p_lr[0]], [p_elo[1], p_dc[1], p_lr[1]], [p_elo[2], p_dc[2], p_lr[2]]
            comp = pd.DataFrame({"Local %": p_o[0], "Empate %": p_o[1], "Visita %": p_o[2]},
                                index=["Solo Elo", "Dixon-Coles", "Clasificador"]) * 100
            comp.loc["Final mostrado"] = p_fin * 100
            st.markdown("#### 📊 Comparación de modelos")
            st.dataframe(comp.round(1).fillna("-"), use_container_width=True)

            # ---- Córners y tiros a puerta ----
            filas = []
            for etiqueta, clave, favor, contra, ch, ca, lns in (
                ("Córners", "corners", "C", "CA", "HC", "AC", [8.5, 9.5, 10.5, 11.5]),
                ("Tiros a puerta", "tiros", "ST", "STA", "HST", "AST", [6.5, 7.5, 8.5, 9.5]),
            ):
                if not disp[clave]:
                    continue
                eh, ea = esperados(est_h, est_a, home, away, favor, contra, dh, ch, da, ca)
                po = md.prob_over_nb(eh + ea, md.dispersion_nb(dh[ch] + dh[ca]), lns)
                fila = {"Mercado": etiqueta, "Esp. local": eh, "Esp. visita": ea, "Total": eh + ea}
                fila.update({f"Over {l}": v * 100 for l, v in po.items()})
                filas.append(fila)

            if filas:
                st.markdown("#### 🚩 Córners y 🎯 tiros a puerta")
                st.caption("Mercados muy ruidosos y sin validar en el backtest: úsalos como orientación, no como señal fuerte.")
                df_ct = pd.DataFrame(filas).set_index("Mercado")
                formato_ct = {col: "{:.1f}%" for col in df_ct.columns if "Over" in col}
                formato_ct.update({"Esp. local": "{:.1f}", "Esp. visita": "{:.1f}", "Total": "{:.1f}"})
                st.dataframe(df_ct.style.format(formato_ct, na_rep="-"), use_container_width=True)

            # ---- Faltas y tarjetas por equipo (solo si la liga trae esas estadísticas) ----
            if disp["faltas"] or disp["tarjetas"]:
                st.markdown("#### 🟨 Faltas y tarjetas por equipo")
                st.caption("Orientativo. " + ("Incluye el factor del árbitro elegido (media del árbitro encogida hacia la "
                                               "media de la liga). " if arbitro else "Sin árbitro elegido: no se ajusta por él. ")
                           + "El efecto del árbitro usa un encogimiento heurístico (k fijo) aún sin validar.")
                equipo = pd.DataFrame(index=[home[:18], away[:18], "Total"])
                tot_tablas, eq_tablas = {}, {}

                if disp["faltas"]:
                    fh, fa = esperados(est_h, est_a, home, away, "F", "FA", dh, "HF", da, "AF")
                    fac_f, n_f = ft.factor_arbitro(dh, arbitro, ("HF", "AF"), k=30)
                    fh, fa = fh * fac_f, fa * fac_f
                    equipo["Faltas"] = [fh, fa, fh + fa]
                    r_tot = md.dispersion_nb(dh["HF"] + dh["AF"])
                    r_eq = md.dispersion_nb(pd.concat([dh["HF"], dh["AF"]]))
                    tot_tablas["Faltas totales"] = {f"Over {l} ": v * 100 for l, v in
                                                    md.prob_over_nb(fh + fa, r_tot, [20.5, 22.5, 24.5, 26.5]).items()}
                    eq_tablas["Faltas"] = pd.DataFrame(
                        {f"Over {l}": [md.prob_over_nb(m, r_eq, [l])[l] * 100 for m in (fh, fa)]
                         for l in [10.5, 12.5, 14.5]}, index=[home[:18], away[:18]])

                if disp["tarjetas"]:
                    yh, ya = esperados(est_h, est_a, home, away, "Y", "YA", dh, "HY", da, "AY")
                    fac_y, n_y = ft.factor_arbitro(dh, arbitro, ("HY", "AY"), k=20)
                    yh, ya = yh * fac_y, ya * fac_y
                    if arbitro:
                        st.caption(f"Árbitro {arbitro}: {n_y} partidos en la base · factor de tarjetas ×{fac_y:.2f}")
                    equipo["Amarillas"] = [yh, ya, yh + ya]
                    r_tot = md.dispersion_nb(dh["HY"] + dh["AY"])
                    r_eq = md.dispersion_nb(pd.concat([dh["HY"], dh["AY"]]))
                    tot_tablas["Amarillas totales"] = {f"Over {l} ": v * 100 for l, v in
                                                       md.prob_over_nb(yh + ya, r_tot, [2.5, 3.5, 4.5, 5.5]).items()}
                    eq_tablas["Amarillas"] = pd.DataFrame(
                        {f"Over {l}": [md.prob_over_nb(m, r_eq, [l])[l] * 100 for m in (yh, ya)]
                         for l in [0.5, 1.5, 2.5, 3.5]}, index=[home[:18], away[:18]])

                if disp["tarjetas"] and disp["rojas"]:
                    rh, ra = esperados(est_h, est_a, home, away, "R", "RA", dh, "HR", da, "AR")
                    # Las rojas son raras: se suaviza 50 % hacia la media de la liga para no sobreajustar
                    rh = 0.5 * rh + 0.5 * dh["HR"].mean()
                    ra = 0.5 * ra + 0.5 * da["AR"].mean()
                    equipo["Rojas"] = [rh, ra, rh + ra]
                    equipo["P(≥1 roja) %"] = [(1 - math.exp(-m)) * 100 for m in (rh, ra, rh + ra)]

                st.dataframe(equipo.round(2).fillna("-"), use_container_width=True)
                for nombre, probs in tot_tablas.items():
                    st.dataframe(pd.DataFrame(probs, index=[nombre]).style.format("{:.1f}%", na_rep="-"),
                                 use_container_width=True)
                with st.expander("📋 Líneas por equipo"):
                    for nombre, tabla in eq_tablas.items():
                        st.write(f"**{nombre}**")
                        st.dataframe(tabla.style.format("{:.1f}%", na_rep="-"), use_container_width=True)

# --------------------------------- RANKING ------------------------------------
with tab2:
    if P_main is None:
        st.info("Esta liga no tiene datos suficientes. Ve a **🗄️ Datos**.")
    else:
        est = P_main["estado"]
        with db.sesion() as con:
            eqs = data_bot.obtener_equipos_vigentes(con, LIGAS[liga_principal]["codigo"])
        rk = pd.DataFrame({"Equipo": eqs, "Elo": [round(est.elo.rating(t)) for t in eqs],
                           "Partidos": [est.n.get(t, 0) for t in eqs],
                           "Forma (últ. 5, pts)": [sum(est.pts.get(t, [])[-5:]) for t in eqs]})
        rk = rk.sort_values("Elo", ascending=False).reset_index(drop=True)
        rk.index += 1
        st.caption("El Elo solo es comparable dentro de la misma liga.")
        st.dataframe(rk, use_container_width=True)
        st.bar_chart(rk.head(15).set_index("Equipo")["Elo"])
        with db.sesion() as con:
            db.guardar_elo(con, LIGAS[liga_principal]["codigo"], est.elo.ratings, est.n)

# --------------------------------- BACKTEST -----------------------------------
with tab3:
    if P_main is None:
        st.info("Esta liga no tiene datos suficientes. Ve a **🗄️ Datos**.")
    else:
        df, feats = P_main["df"], P_main["feats"]
        st.write("En cada bloque el modelo se reentrena **solo con partidos anteriores** y predice el siguiente. "
                 "Se compara contra Elo, cuotas de mercado (si existen) y una línea base.")
        max_t = max(100, min(800, len(df) - 300))
        b1, b2 = st.columns(2)
        n_test = b1.slider("Partidos de prueba", 100, max_t, min(380, max_t), step=20)
        bloque = b2.slider("Reentrenar cada (días)", 7, 90, 21, step=7)
        clave = (liga_principal, half_life, w_dc, n_test, bloque, len(df))
        if st.button("▶️ Ejecutar backtest", use_container_width=True):
            barra = st.progress(0.0)
            st.session_state["bt"] = (clave, bt.correr_backtest(df, feats, half_life, w_dc, n_test, bloque,
                                                                progreso=barra.progress))
            barra.empty()
        if "bt" in st.session_state and st.session_state["bt"][0] == clave:
            R = st.session_state["bt"][1]
            y = R["y"]
            mask = ~np.isnan(R["mercado"]).any(axis=1)
            usar_m = mask.sum() >= 50
            sel_ = mask if usar_m else np.ones(len(y), bool)
            mods = {"Línea base": R["base"], "Solo Elo": R["elo"], "Dixon-Coles": R["dc"],
                    "Clasificador": R["lr"], "Ensemble": R["ens"]}
            if usar_m:
                mods["Cuotas de mercado"] = R["mercado"]
            tabla = pd.DataFrame({k: bt.metricas(v[sel_], y[sel_]) for k, v in mods.items()}).T
            st.caption(f"Partidos evaluados: {int(sel_.sum())}" + ("" if usar_m else " · sin cuotas para comparar"))
            st.dataframe(tabla.style.format({"Log Loss": "{:.4f}", "Brier": "{:.4f}", "RPS": "{:.4f}",
                                             "Accuracy": "{:.1%}"}), use_container_width=True)
            st.caption("Menor Log Loss, Brier y RPS = mejor. Si no superas a las cuotas, no tienes ventaja sobre el mercado.")

            st.markdown("#### Over 2.5 y BTTS")
            tm, usa_m_o = bt.tabla_mercados_goles(R)
            st.dataframe(tm.style.format({"Log Loss": "{:.4f}", "Brier": "{:.4f}", "Accuracy": "{:.1%}"}),
                         use_container_width=True)
            st.caption("Si Dixon-Coles no mejora a la línea base en un mercado, ese mercado no tiene señal propia."
                       + (" Para Over 2.5 la comparación con el mercado usa solo partidos con cuota."
                          if usa_m_o else " No hay cuotas Over/Under cargadas para comparar."))

            st.markdown("#### Calibración")
            tcal, mejor, cal_obj = bt.evaluar_calibracion(R["ens"][sel_], y[sel_])
            if tcal is None:
                st.info("Hacen falta al menos 120 partidos evaluados para evaluar la calibración.")
                st.session_state.pop("calib", None)
            else:
                st.dataframe(tcal.style.format({"Log Loss": "{:.4f}", "Brier": "{:.4f}", "RPS": "{:.4f}",
                                                "Accuracy": "{:.1%}"}), use_container_width=True)
                st.caption("Cada método se ajusta con la 1ª mitad del backtest y se mide en la 2ª. "
                           f"Resultado: **{mejor}**." + (" Se aplicará en la pestaña Predicción (casilla de la barra lateral)."
                                                         if cal_obj else " Calibrar no mejora de forma clara: no se aplica."))
                if cal_obj:
                    st.session_state["calib"] = {"clave": (liga_principal, half_life, w_dc), "obj": cal_obj}
                else:
                    st.session_state.pop("calib", None)

            cal = bt.tabla_calibracion(R["ens"][sel_], y[sel_])
            st.markdown("#### Curva de calibración (Ensemble)")
            st.line_chart(cal.set_index("Predicho")[["Observado", "Ideal"]])
            st.dataframe(cal[["Predicho", "Observado", "N"]].round(3), use_container_width=True)

        st.markdown("#### Equipos ascendidos")
        if st.button("🆕 Comparar con y sin prior de ascendidos (Dixon-Coles)", use_container_width=True):
            barra = st.progress(0.0)
            st.session_state["asc_tab"] = (clave[:1] + clave[3:],
                                           bt.comparar_ascendidos(df, half_life, n_test, bloque, progreso=barra.progress))
            barra.empty()
        if "asc_tab" in st.session_state and st.session_state["asc_tab"][0] == clave[:1] + clave[3:]:
            ta = st.session_state["asc_tab"][1].T
            st.dataframe(ta.style.format({c: "{:.4f}" for c in ta.columns if "Log" in c or "RPS" in c}
                                         | {c: "{:.0f}" for c in ta.columns if "Partidos" in c}, na_rep="-"),
                         use_container_width=True)
            st.caption("Lo relevante es la fila 'con ascendido': solo partidos donde juega un equipo que no estuvo en la "
                       "liga la temporada anterior. Si no mejora (menor Log Loss y RPS), el prior no aporta en esta liga.")

        st.markdown("#### Elegir la vida media")
        if st.button("⏳ Comparar vidas medias (solo Dixon-Coles)", use_container_width=True):
            barra = st.progress(0.0)
            st.session_state["hl_tab"] = (clave[:1] + clave[3:],
                                          bt.comparar_half_life(df, [180, 365, 540, 730], n_test, bloque,
                                                                progreso=barra.progress))
            barra.empty()
        if "hl_tab" in st.session_state and st.session_state["hl_tab"][0] == clave[:1] + clave[3:]:
            th = st.session_state["hl_tab"][1]
            st.dataframe(th.style.format("{:.4f}").highlight_min(axis=0, color="#d4edda"), use_container_width=True)
            st.caption("Elige la vida media con menor Log Loss y RPS. Si las diferencias son de milésimas, "
                       "el tramo de prueba es demasiado corto para distinguirlas.")

# -------------------------------- METODOLOGÍA ---------------------------------
with tab5:
    st.markdown(f"""
**Fuente única:** football-data.co.uk, sin APIs ni claves. Premier, Championship, Bundesliga, La Liga, Serie A, Ligue 1,
Primeira Liga y Süper Lig (CSV por temporada) y Brasil, Argentina, Japón, China y EE. UU. (XLSX con todas las temporadas).
No hay selecciones.

**Dixon-Coles:** ataque y defensa por equipo, nivel de goles de la liga, ventaja de local, `ρ` para marcadores bajos y
decaimiento temporal (vida media {half_life} días).

**Elo + clasificador logístico:** features sin fuga de información. Ensemble: {w_dc:.0%} Dixon-Coles y
{1 - w_dc:.0%} del otro modelo.

**Coherencia de mercados:** la matriz de marcadores se reescala al 1X2 final (ensemble, calibrado si el backtest lo
respalda). Over/Under, BTTS, hándicap asiático, portería a cero y combinados salen de esa misma matriz.

**Primer tiempo:** modelo de mitades independientes con la proporción de goles del 1T de la liga (aproximado).

**Árbitro:** factor sobre tarjetas y faltas = media del árbitro frente a la de la liga, encogido con un peso fijo (heurístico).

**Equipos ascendidos:** un equipo que no jugó la temporada anterior en la liga no se encoge hacia la media sino hacia el
perfil medio de los ascendidos de esa liga, medido en temporadas completas anteriores (mínimo 6 equipos-temporada; si no
hay, se trata como media). En el Elo, esos equipos parten del Elo medio de la liga más el desplazamiento equivalente.

**Partido europeo entre ligas:** cada equipo conserva sus parámetros de su liga y se suma un ajuste por la fuerza
relativa de la liga (puntos Elo). Ese ajuste es un **supuesto tuyo**, no un dato. La conversión de puntos Elo a goles
se calibra para que Dixon-Coles y Elo muevan la probabilidad lo mismo. Úsalo como escenario, no como pronóstico validado.

**Límites:** sin alineaciones, lesiones ni xG real, lo realista es acercarse a las cuotas de cierre, no batirlas. Brasil,
Argentina, Japón, China y EE. UU. no traen córners, tiros, árbitro ni primer tiempo en estos archivos.
""")
