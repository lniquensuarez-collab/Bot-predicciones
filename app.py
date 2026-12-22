# Actualizacion de imports
# ==============================================================================
# 📱 ULTIMATE AI V15 - Ligas de clubes (football-data.co.uk) + modo europeo
# Ejecutar:  streamlit run app.py
# ==============================================================================
import importlib
import math
import os
from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st

import engine. config as _cfg
import engine.elo_system as _elo
from engine import backtest as bt
from engine import resumen_mercados as rm
from engine import data_bot, db
from engine import cuotas_automaticas as cuotas_auto
from engine import copas_domesticas as copas
from engine import features as ft
from engine import models as md

# En Streamlit Cloud, al actualizar por Git sin reiniciar contenedor, recarga submódulos si quedaron en caché
if (not hasattr(ft.Estado, "resumen_xg")
        or "momentum_diff" not in getattr(ft, "FEATS", [])
        or not hasattr(_cfg, "ALTITUD_PERU")
        or not hasattr(_cfg, "COMPETENCIAS_FIFA")
        or "neutral_defecto" not in next(iter(getattr(_cfg, "COMPETENCIAS_FIFA", {}).values()), {})
        or not hasattr(md, "ajuste_altura_peru")
        or not hasattr(md, "ajuste_contexto_seleccion")
        or not hasattr(md, "actualizar_prob_bayesiana_mercado")
        or not hasattr(bt, "simular_apuestas")
        or not hasattr(db, "registrar_apuesta")
        or not hasattr(data_bot, "ingestar_selecciones_fifa")):
    for _mod in (_cfg, _elo, db, data_bot, ft, md, bt):
        importlib.reload(_mod)

# Streamlit puede conservar el módulo importado después de actualizar app.py.
if (getattr(cuotas_auto, "VERSION_CUOTAS", 0) < 3
        or not all(callable(getattr(cuotas_auto, nombre, None))
                   for nombre in ("partidos_fecha", "fechas_disponibles", "equipo_historico"))):
    importlib.reload(cuotas_auto)

from engine.config import (
    COMPETENCIAS_FIFA,
    ELO_A_LOG,
    EQUIPOS_INVITADOS,
    LIGAS,
    RANKING_FIFA_PUNTOS,
    TORNEOS_INTERNACIONALES,
)
from engine.elo_system import prob_cruzada

st.set_page_config(page_title="Ultimate AI V15", page_icon="⚽", layout="centered")
st.title("⚽ ULTIMATE AI V15")
st.caption("Dixon-Coles + Elo + Clasificador · Clubes + 🇵🇪 Liga 1 Perú + 🌎 Selecciones FIFA")

LIGAS_EU = [n for n, c in LIGAS.items() if c["europa"]]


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


@st.cache_data(show_spinner="Preparando competición...", max_entries=32)
def preparar_liga(codigo, half_life, _version="v15", corte=None):
    df = db.cargar_partidos(codigo)
    if corte is not None and not df.empty:
        df = df.loc[df["Date"] < pd.Timestamp(corte)].reset_index(drop=True)
    min_p = 80 if codigo in ("PER", "FIFA") else 200
    if len(df) < min_p:
        return None
    feats, est = ft.construir_features(df)
    dc, lr = md.entrenar_produccion(df, feats, half_life)
    return {"df": df, "feats": feats, "estado": est, "dc": dc, "lr": lr}


def clave_propline_local():
    if os.environ.get("PROPLINE_API_KEY"):
        return os.environ["PROPLINE_API_KEY"]
    try:
        return str(st.secrets.get("PROPLINE_API_KEY", ""))
    except (FileNotFoundError, KeyError, AttributeError):
        return ""


@st.cache_data(ttl=3600, max_entries=8, show_spinner="Consultando competiciones...")
def catalogo_propline(api_key):
    return cuotas_auto.consultar_deportes(api_key)


@st.cache_data(ttl=120, max_entries=32, show_spinner="Consultando cuotas prepartido...")
def obtener_cuotas_automaticas(sport_key, api_key):
    return cuotas_auto.consultar(sport_key, api_key)


@st.cache_data(show_spinner="Evaluando mercados con historial anterior...", max_entries=24)
def evaluar_resumen(codigo, half_life, w_dc, corte):
    df = db.cargar_partidos(codigo)
    if df.empty:
        return {}
    df = df.loc[df.Date < pd.Timestamp(corte)].reset_index(drop=True)
    return rm.evidencia_temporal(df, half_life, w_dc)


def esperados(est_h, est_a, home, away, favor, contra, dh, ch, da, ca):
    """Conteo esperado de local y visita (EWMA propio + lo que el rival suele provocar); si falta, media de liga."""
    eh, ea = ft.esperado_conteo_cruzado(est_h, est_a, home, away, favor, contra)
    return (dh[ch].mean() if np.isnan(eh) else eh), (da[ca].mean() if np.isnan(ea) else ea)


def lineas(df_tab):
    return df_tab.round(1).fillna("-")


# ------------------------------- sidebar --------------------------------------
with st.sidebar:
    st.header("⚙️ Parámetros")
    ambito = st.selectbox("🌐 Modo de la Aplicación", ["⚽ Ligas de Clubes", "🌎 Selecciones FIFA"], index=0)
    es_modo_fifa = ambito == "🌎 Selecciones FIFA"
    half_life = st.slider("Vida media del peso temporal (días)", 90, 900, 365, step=30)
    w_dc = st.slider("Peso de Dixon-Coles en el ensemble", 0.0, 1.0, 0.6, step=0.1)
    if es_modo_fifa:
        torneo_fifa_principal = st.selectbox("🏆 Competencia FIFA", list(COMPETENCIAS_FIFA), index=0)
        liga_principal = list(LIGAS)[0]
    else:
        liga_principal = st.selectbox("🏆 Liga (ranking y backtest)", list(LIGAS))
        torneo_fifa_principal = list(COMPETENCIAS_FIFA)[0]
    st.divider()
    ir_comb = st.button("🎯 Combinadas", width="stretch",
                        help="Abre la pestaña de Escáner de Jornada, Partidos del Día y Armador de Combinadas")

tab1, tab_comb, tab_bit, tab2, tab3, tab4, tab5 = st.tabs([
    "🔮 Predicción", "🎯 Combinadas", "📓 Bitácora", "🏅 Ranking Elo", "📈 Backtest", "🗄️ Datos", "ℹ️ Metodología"
])

if ir_comb:
    st.session_state["ir_combinadas"] = True
    try:
        import streamlit.components.v1 as components
        components.html(
            """<script>
            const tabs = window.parent.document.querySelectorAll('button[data-baseweb="tab"]');
            for (const t of tabs) {
                if (t.innerText.includes('Combinadas')) { t.click(); break; }
            }
            </script>""",
            height=0,
        )
    except Exception:
        pass

# ------------------------------- primera carga --------------------------------
with db.sesion() as con:
    if db.total_partidos(con) == 0:
        with st.spinner("Primera ejecución: descargando todas las ligas de football-data.co.uk..."):
            n, av = data_bot.ingestar_ligas(con, list(LIGAS), extra_temporadas=0, anios_xlsx=3)
        for a in av:
            st.warning(a)
        st.cache_data.clear()
    if es_modo_fifa:
        n_fifa_db = con.execute("SELECT COUNT(*) FROM partidos WHERE competicion='FIFA'").fetchone()[0]
        if n_fifa_db == 0:
            with st.spinner("Descargando historial internacional de Selecciones FIFA (últimos 4 años)..."):
                n_f, av_f = data_bot.ingestar_selecciones_fifa(con, anios=4)
            for a in av_f:
                st.warning(a)
            st.cache_data.clear()

# Bases creadas con una versión anterior no tienen faltas/tarjetas/árbitros: se completan una sola vez por sesión.
if not st.session_state.get("refresco_faltas_v2"):
    st.session_state["refresco_faltas_v2"] = True
    with db.sesion() as con:
        cods_csv = tuple(c["codigo"] for c in LIGAS.values() if c["fuente"] == "csv")
        placeholders = ",".join("?" * len(cods_csv))
        r = con.execute(
            f"SELECT COUNT(*), COUNT(faltas_l), COUNT(arbitro) FROM partidos WHERE competicion IN ({placeholders})",
            cods_csv,
        ).fetchone()
        if r[0] > 0 and (r[1] == 0 or r[2] == 0):
            pend = [n for n, c in LIGAS.items() if c["fuente"] == "csv"]
            with st.spinner("Actualizando datos para incluir faltas, tarjetas y árbitros..."):
                data_bot.ingestar_ligas(con, pend, extra_temporadas=0)
            st.cache_data.clear()

# ----------------------------------- DATOS ------------------------------------
with tab4:
    with db.sesion() as con:
        st.dataframe(db.resumen_por_liga(con), width="stretch", hide_index=True)
    sel = st.multiselect("Ligas a descargar / actualizar", list(LIGAS), default=list(LIGAS))
    c1, c2 = st.columns(2)
    extra = c1.slider("Temporadas europeas anteriores (además de las 2 últimas)", 0, 4, 0,
                      help="Más historial mejora la estabilidad del modelo en las ligas con CSV por temporada.")
    anios = c2.slider("Años de historial (Brasil, Argentina, Japón, China, EE. UU.)", 1, 8, 3)
    if st.button("🔄 Descargar / actualizar", width="stretch"):
        with db.sesion() as con:
            r = ejecutar(lambda progreso: data_bot.ingestar_ligas(con, sel, extra, anios, progreso))
        if r:
            st.success(f"{r[0]} partidos procesados")
            for a in r[1]:
                st.warning(a)
    st.divider()
    st.markdown("#### 🌎 Selecciones Nacionales FIFA (Mundial, Copa América, Eurocopa, Eliminatorias, Nations League, Copa Oro, África, Asia)")
    anios_fifa = st.slider("Años de historial internacional FIFA a descargar", 2, 8, 4, key="sl_anios_fifa")
    if st.button("🌍 Descargar / actualizar Selecciones FIFA", width="stretch"):
        with db.sesion() as con:
            rf = ejecutar(lambda progreso: data_bot.ingestar_selecciones_fifa(con, anios=anios_fifa, progreso=progreso))
        if rf:
            st.success(f"✅ {rf[0]} partidos internacionales de Selecciones FIFA procesados.")
            for a in rf[1]:
                st.warning(a)
    with st.expander("📂 Subir archivo CSV / Excel propio (ej. Liga 1 Perú, Selecciones FIFA o cuotas Betsafe / Betano)"):
        st.caption("Puedes cargar un archivo `.csv` o `.xlsx` con columnas `Fecha`/`Date`, `Local`/`HomeTeam`, "
                   "`Visita`/`AwayTeam`, `GolesL`/`FTHG`, `GolesV`/`FTAG` (y opcionalmente `Cuota1`, `CuotaX`, `Cuota2`).")
        opciones_up = list(LIGAS) + ["🌎 Selecciones FIFA (FIFA)"]
        idx_per = next((i for i, k in enumerate(LIGAS) if LIGAS[k]["codigo"] == "PER"), 0)
        liga_up = st.selectbox("Competición destino", opciones_up, index=idx_per, key="up_liga")
        cod_up = "FIFA" if liga_up.startswith("🌎") else LIGAS[liga_up]["codigo"]
        fn_up = getattr(st, "file_uploader", None)
        arc = fn_up("Archivo CSV o Excel", type=["csv", "xlsx", "xls"], key="up_file") if callable(fn_up) else None
        if arc is not None and st.button("📥 Importar partidos a la base de datos"):
            with db.sesion() as con:
                n_imp = data_bot.importar_archivo_usuario(con, arc.getvalue(), arc.name, cod_up)
            st.cache_data.clear()
            st.success(f"✅ {n_imp} partidos importados en {liga_up}.")
    if st.button("🧹 Limpiar caché de cálculos"):
        st.cache_data.clear()
        st.rerun()

# ------------------------------ liga principal --------------------------------
cod_activo_principal = "FIFA" if es_modo_fifa else LIGAS[liga_principal]["codigo"]
P_main = preparar_liga(cod_activo_principal, half_life)

# ------------------------------- PREDICCIÓN -----------------------------------
with tab1:
    copa_domestica = False
    nombre_copa = None
    fuentes_modelo = dict(LIGAS)
    fuentes_copa = {}
    if es_modo_fifa:
        st.markdown("#### 🌎 Modo Selecciones Nacionales FIFA")
        cf1, cf2 = st.columns(2)
        idx_tf = list(COMPETENCIAS_FIFA).index(torneo_fifa_principal) if torneo_fifa_principal in COMPETENCIAS_FIFA else 0
        torneo_partido = cf1.selectbox("🏆 Torneo / Competencia FIFA", list(COMPETENCIAS_FIFA), index=idx_tf, key="fifa_torneo")
        fase_partido = cf2.selectbox(
            "⚔️ Instancia / Fase del Encuentro",
            ["📊 Fase de Grupos / Eliminatoria Regular", "⚔️ Mata-Mata / Eliminación Directa (Octavos, Cuartos, Semis, Final)"],
            index=0,
            key="fifa_fase",
        )
        cfg_tf = COMPETENCIAS_FIFA.get(torneo_partido, {})
        neutral_def = bool(cfg_tf.get("neutral_defecto", cfg_tf.get("neutral", False)))
        neutral = st.checkbox("🏟️ Sede neutral (ej. Mundial, Copa América, Eurocopa, Copa Oro)", value=neutral_def)
        cruzado = False
        lig_h = lig_a = "FIFA"
        fuerza = {}
        P_h = P_a = P_main
        if P_h is None:
            st.info("Aún no se han descargado los datos de Selecciones FIFA. Ve a **🗄️ Datos** y pulsa **🌍 Descargar / actualizar Selecciones FIFA**.")
            st.stop()
        cross = False
        with db.sesion() as con:
            eq_h = data_bot.obtener_equipos_vigentes(con, "FIFA")
            eq_a = eq_h
    else:
        torneo_partido = None
        fase_partido = "Grupos"
        codigo_base = LIGAS[liga_principal]["codigo"]
        opciones_copa = copas.COPAS.get(codigo_base, {})
        copa_domestica = st.checkbox("Copa o supercopa nacional", value=False, disabled=not bool(opciones_copa))
        if copa_domestica:
            nombre_copa = st.selectbox("Competición nacional", list(opciones_copa),
                                      key=f"copa_{codigo_base}")
        cruzado = False if copa_domestica else st.checkbox(
            "🌍 Partido europeo entre ligas distintas (Champions / Europa / Conference League)")
        neutral = st.checkbox("Cancha neutral (ej. una final)",
                              value=bool(nombre_copa and ("super" in nombre_copa.lower()
                                                         or "shield" in nombre_copa.lower())))
        if cruzado:
            l1, l2 = st.columns(2)
            lig_h = l1.selectbox("Liga del local", LIGAS_EU, index=0, key="lig_h")
            lig_a = l2.selectbox("Liga de la visita", LIGAS_EU, index=min(3, len(LIGAS_EU) - 1), key="lig_a")
            with st.expander("⚖️ Fuerza relativa de las ligas (supuesto editable)"):
                st.caption("Los archivos solo contienen partidos de cada liga contra sí misma, así que la diferencia de "
                           "nivel entre ligas NO se puede estimar con los datos. Estos valores (puntos Elo, Premier = 0) "
                           "son un supuesto inicial: ajústalos según tu criterio; los resultados dependen de ellos.")
                fuerza = {n: st.slider(n, -400, 100, int(LIGAS[n]["fuerza"]), step=5, key=f"fz_{n}") for n in LIGAS_EU}
        else:
            lig_h = lig_a = liga_principal
            fuerza = {}

        P_h = P_main if lig_h == liga_principal else preparar_liga(LIGAS[lig_h]["codigo"], half_life)
        P_a = P_h if lig_a == lig_h else preparar_liga(LIGAS[lig_a]["codigo"], half_life)
        if P_h is None or P_a is None:
            st.info("Una de las ligas no tiene datos suficientes (mínimo 200 partidos). Ve a **🗄️ Datos**.")
            st.stop()
        cross = cruzado and lig_h != lig_a

        if copa_domestica:
            fuentes_copa = copas.fuentes_pais(codigo_base)
            nombres_fuente = {cfg["codigo"]: n for n, cfg in LIGAS.items()}
            for cod, cfg in fuentes_copa.items():
                if cod not in nombres_fuente:
                    nombres_fuente[cod] = cod
                    fuentes_modelo[cod] = cfg
            fuerza = {nombres_fuente[cod]: cfg["fuerza"] for cod, cfg in fuentes_copa.items()}
            with st.expander("Fuerza relativa de las categorías"):
                st.caption("Ajustes aproximados en puntos Elo. La diferencia influye en cruces de divisiones.")
                for cod, cfg in fuentes_copa.items():
                    nombre_fuente = nombres_fuente[cod]
                    fuerza[nombre_fuente] = st.slider(
                        cfg.get("nombre", nombre_fuente), -650, 150, int(cfg["fuerza"]),
                        step=5, key=f"copa_fuerza_{codigo_base}_{cod}")
            st.caption("Las copas se buscan en PropLine. Las estimaciones usan historiales de liga; "
                       "las diferencias entre categorías son supuestos aproximados.")
            faltantes = []
            with db.sesion() as con:
                equipos_por_fuente = {cod: data_bot.obtener_equipos_vigentes(con, cod) for cod in fuentes_copa}
            faltantes = [cod for cod, cfg in fuentes_copa.items()
                         if not equipos_por_fuente[cod] and cfg.get("fuente") == "csv"]
            if faltantes and st.button("Descargar historiales auxiliares para copas"):
                with db.sesion() as con:
                    ejecutar(data_bot.ingestar_ligas, con, faltantes, catalogo=fuentes_copa)
                st.rerun()
            eq_h = eq_a = sorted({e for equipos in equipos_por_fuente.values() for e in equipos})
        else:
            with db.sesion() as con:
                eq_h = data_bot.obtener_equipos_vigentes(con, LIGAS[lig_h]["codigo"])
                eq_a = data_bot.obtener_equipos_vigentes(con, LIGAS[lig_a]["codigo"])

    with st.expander("Cuotas automáticas y filtros"):
        st.caption("Al calcular, se consultan las casas y mercados disponibles en PropLine. "
                   "La clave se configura localmente mediante Streamlit o PROPLINE_API_KEY.")
        clave_servidor = clave_propline_local()
        if clave_servidor:
            api_key = clave_servidor
            st.caption("PropLine configurado en el servidor.")
        else:
            api_key = st.text_input("Clave de PropLine para esta sesión",
                                    type="password", key="propline_key") or ""
        st.markdown("[Crear clave gratuita](https://prop-line.com/)")
        casas = st.text_input("Casas admitidas (identificadores separados por coma)",
                              value=cuotas_auto.CASAS_PREDETERMINADAS, key="casas_auto") or cuotas_auto.CASAS_PREDETERMINADAS
        cmin, cmax, cev = st.columns(3)
        cuota_min = cmin.number_input("Cuota mínima", 1.01, 20.0, 1.30, step=0.05)
        cuota_max = cmax.number_input("Cuota máxima", 1.01, 100.0, 3.50, step=0.25)
        ev_min = cev.number_input("EV prudente mínimo (%)", 0.0, 50.0, 3.0, step=0.5) / 100
        edad_max = st.number_input("Antigüedad máxima de cuota (minutos)", 1, 180, 30)
        sport_override = st.text_input("Identificador PropLine de competición (opcional)",
                                       key="sport_override") or ""
        st.caption("Usa el identificador opcional solo si corresponde exactamente a la competición. "
                   "La cobertura depende del proveedor y de las casas elegidas.")


    fecha = pd.Timestamp(st.date_input("📅 Fecha del partido", value=date.today()))
    aviso_copa = None
    if copa_domestica:
        deportes, aviso_copa = (catalogo_propline(api_key) if api_key else
                                ([], "Configura la clave gratuita de PropLine."))
        sport_key = copas.resolver_copa(codigo_base, nombre_copa, deportes)
        if not sport_key and not aviso_copa:
            aviso_copa = f"PropLine no lista {nombre_copa} en su catálogo actual."
    else:
        sport_key = (cuotas_auto.FIFA_KEYS.get(cfg_tf.get("slug")) if es_modo_fifa
                     else cuotas_auto.SPORT_KEYS.get(LIGAS[lig_h]["codigo"]))
        sport_key = sport_override.strip() or sport_key
    eventos, aviso_proveedor, evento_elegido = [], aviso_copa, None
    ahora_fixtures = datetime.now().astimezone()
    if aviso_proveedor:
        pass
    elif cross:
        aviso_proveedor = "Los cruces entre ligas requieren una competición específica y validación propia."
    elif not sport_key:
        aviso_proveedor = "No hay una competición PropLine asociada a este modo."
    elif not api_key:
        aviso_proveedor = "Configura la clave gratuita en «Cuotas automáticas y filtros»."
    else:
        eventos, aviso_proveedor = obtener_cuotas_automaticas(sport_key, api_key)

    partidos_dia = cuotas_auto.partidos_fecha(eventos, fecha.date(), ahora_fixtures)
    modo_copa_sin_cuotas = False
    if copa_domestica and not partidos_dia:
        modo_copa_sin_cuotas = st.checkbox("Analizar una copa sin cuotas de PropLine", value=False,
                                          key=f"copa_sin_cuotas_{codigo_base}_{nombre_copa}")
        if modo_copa_sin_cuotas:
            st.caption("Selecciona los equipos del encuentro. Esta estimación usa sus historiales de liga "
                       "y no genera recomendaciones con cuota.")
    if partidos_dia:
        def etiqueta_fixture(i):
            e = partidos_dia[i]
            hora = cuotas_auto._fecha(e["commence_time"]).astimezone(ahora_fixtures.tzinfo)
            return f"{hora:%H:%M} · {e['home_team']} vs {e['away_team']}"
        indice = st.selectbox("⚽ Partido disponible en PropLine", list(range(len(partidos_dia))),
                              format_func=etiqueta_fixture, key=f"fixture_{sport_key}_{fecha.date()}")
        evento_elegido = partidos_dia[indice]
        home = cuotas_auto.equipo_historico(evento_elegido["home_team"], eq_h)
        away = cuotas_auto.equipo_historico(evento_elegido["away_team"], eq_a)
        c1, c2 = st.columns(2)
        if home is None:
            home = c1.selectbox("Vincular local al historial", ["— Selecciona el equipo —"] + list(eq_h),
                                key=f"vinc_h_{sport_key}_{fecha.date()}_{evento_elegido['home_team']}")
            if home == "— Selecciona el equipo —":
                home = None
        else:
            c1.caption(f"Local en historial · {home}")
        if away is None:
            away = c2.selectbox("Vincular visita al historial", ["— Selecciona el equipo —"] + list(eq_a),
                                key=f"vinc_a_{sport_key}_{fecha.date()}_{evento_elegido['away_team']}")
            if away == "— Selecciona el equipo —":
                away = None
        else:
            c2.caption(f"Visita en historial · {away}")
    else:
        if aviso_proveedor:
            st.info(aviso_proveedor)
        elif sport_key:
            fechas_prop = cuotas_auto.fechas_disponibles(eventos, ahora_fixtures)
            detalle = ", ".join(d.strftime("%d/%m") for d in fechas_prop[:8]) or "ninguna"
            st.info(f"PropLine no lista partidos prepartido para esta fecha. Fechas disponibles: {detalle}.")
        if copa_domestica and not modo_copa_sin_cuotas:
            home = away = None
        else:
            c1, c2 = st.columns(2)
            home = c1.selectbox("🏠 Local:", eq_h, index=0)
            away = c2.selectbox("✈️ Visita:", eq_a, index=min(1, len(eq_a) - 1) if eq_a else 0)
    if copa_domestica and home and away:
        with db.sesion() as con:
            cod_h = copas.fuente_equipo(con, home, fuentes_copa)
            cod_a = copas.fuente_equipo(con, away, fuentes_copa)
        if cod_h and cod_a:
            lig_h, lig_a = nombres_fuente[cod_h], nombres_fuente[cod_a]
            P_h = preparar_liga(cod_h, half_life)
            P_a = P_h if cod_h == cod_a else preparar_liga(cod_a, half_life)
            cross = cod_h != cod_a
            if P_h is None or P_a is None:
                st.warning("Historial insuficiente para una categoría. Descarga sus datos antes de calcular.")
                st.stop()
        else:
            st.warning("No se encontró el historial de ambos equipos.")
            st.stop()
    # Una consulta histórica solo puede entrenarse con partidos anteriores al día elegido.
    corte_pred = min(fecha, pd.Timestamp(date.today()))
    if P_h["df"]["Date"].max() >= corte_pred or P_a["df"]["Date"].max() >= corte_pred:
        P_h = preparar_liga("FIFA" if es_modo_fifa else fuentes_modelo[lig_h]["codigo"], half_life, corte=corte_pred.isoformat())
        P_a = P_h if lig_a == lig_h else preparar_liga(fuentes_modelo[lig_a]["codigo"], half_life, corte=corte_pred.isoformat())
        if P_h is None or P_a is None:
            st.warning("Historial anterior insuficiente para esa fecha.")
            st.stop()

    fn_arbs = getattr(P_h["estado"], "arbitros_disponibles", None)
    arbs_disp = fn_arbs() if (not cross and not es_modo_fifa and callable(fn_arbs)) else []
    with st.expander("🎛️ Escenario (ajustes manuales y árbitro)"):
        contexto_manual = st.checkbox("Aplicar ajustes de contexto internacional estimados", value=False) if es_modo_fifa else False
        st.caption("Si modificas los % de ataque/defensa se usa solo Dixon-Coles. El árbitro ajusta faltas y tarjetas.")
        arbitro_sel = st.selectbox("⚖️ Árbitro designado (opcional, ajusta faltas y tarjetas)",
                                   ["Promedio de la liga (sin especificar)"] + arbs_disp, index=0)
        s1, s2 = st.columns(2)
        att_h = s1.slider("Ataque local %", -40, 40, 0)
        att_a = s2.slider("Ataque visita %", -40, 40, 0)
        def_h = s1.slider("Debilidad defensa local %", -40, 40, 0)
        def_a = s2.slider("Debilidad defensa visita %", -40, 40, 0)
        sigma = st.slider("Incertidumbre del modelo (σ)", 0.0, 0.30, 0.12, step=0.02)

    # Las cuotas 1X2 se obtienen del proveedor junto con el resto de mercados.
    o_h = o_d = o_a = 0.0


    cotizaciones = []

    if st.button("🚀 CALCULAR PARTIDO", width="stretch"):
        if copa_domestica and evento_elegido is None and not modo_copa_sin_cuotas:
            st.warning("Selecciona un encuentro de PropLine o activa el análisis sin cuotas.")
            st.stop()
        if home and home == away and not cross:
            st.error("⚠️ Selecciona equipos distintos.")
            st.stop()
        if not home or not away:
            st.error("Vincula ambos equipos al historial antes de calcular.")
            st.stop()
        if evento_elegido is not None:
            # La identidad del evento elegido conserva el orden local y visita.
            cotizaciones, aviso_proveedor = cuotas_auto.extraer_cuotas(
                [evento_elegido], evento_elegido["home_team"], evento_elegido["away_team"],
                fecha.date(), datetime.now().astimezone(), casas
            )
            for registro in cotizaciones:
                registro["local"], registro["visita"] = home, away
        elif not aviso_proveedor:
            aviso_proveedor = "No hay un evento de PropLine seleccionado para esta fecha."

        # Para la referencia 1X2 se exige una misma casa con los tres precios.
        ahora_cuotas = datetime.now().astimezone()
        casas_1x2 = {}
        for registro in cotizaciones:
            casas_1x2.setdefault(registro["casa"], []).append(registro)
        referencias = []
        for registros in casas_1x2.values():
            validas, _ = rm.validar_cotizaciones(registros, home, away, fecha.date(), ahora_cuotas, edad_max)
            claves = ("Resultado|Local", "Resultado|Empate", "Resultado|Visita")
            if all(k in validas for k in claves):
                referencias.append((min(validas[k]["capturada_en"] for k in claves),
                                    [validas[k]["cuota"] for k in claves]))
        if referencias:
            o_h, o_d, o_a = max(referencias, key=lambda x: x[0])[1]

        est_h, est_a = P_h["estado"], P_a["estado"]
        dh, da = P_h["df"], P_a["df"]
        fz_h, fz_a = fuerza.get(lig_h, 0), fuerza.get(lig_a, 0)

        cap_h, cap_a = ft.capacidades(dh), ft.capacidades(da)
        disp = {k: cap_h[k] and cap_a[k] for k in cap_h}
        basico = not any(disp.values())

        if cross:
            tasa_emp = float(((dh["FTR"] == "D").mean() + (da["FTR"] == "D").mean()) / 2.0)
            lam, mu, rho = md.tasas_cruzadas(P_h["dc"], P_a["dc"], home, away,
                                             fz_h * ELO_A_LOG, fz_a * ELO_A_LOG, neutral)
            p_elo = prob_cruzada(est_h.elo.rating(home) + fz_h, est_a.elo.rating(away) + fz_a,
                                 neutral, tasa_empate=tasa_emp)
        else:
            tasa_emp = float((dh["FTR"] == "D").mean())
            if es_modo_fifa and "mata" in str(fase_partido).lower():
                tasa_emp = min(0.36, tasa_emp * 1.12)
            lam, mu = md.tasas_dc(P_h["dc"], home, away, neutral,
                                  torneo_fifa=torneo_partido if contexto_manual else None,
                                  fase_fifa=fase_partido if es_modo_fifa else "Grupos")
            rho = P_h["dc"]["rho"]
            p_elo = est_h.elo.prob_1x2(home, away, neutral, tasa_empate=tasa_emp)
        lam *= (1 + att_h / 100.0) * (1 + def_a / 100.0)
        mu *= (1 + att_a / 100.0) * (1 + def_h / 100.0)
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

        M = md.reconciliar_matriz(M, p_fin)
        # --- INCERTIDUMBRE ADAPTATIVA (Monte Carlo sin sesgo log-normal) ---
        n_h = est_h.n.get(home, 0)
        n_a = est_a.n.get(away, 0)

        N_REF = 20.0 if es_modo_fifa else 38.0
        f_h = float(np.clip(math.sqrt(N_REF / max(n_h, 5)), 0.7, 2.0))
        f_a = float(np.clip(math.sqrt(N_REF / max(n_a, 5)), 0.7, 2.0))

        # Incertidumbre asimétrica: pondera 70% al equipo atacante y 30% al defensor
        sigma_lam = sigma * math.sqrt(0.7 * f_h**2 + 0.3 * f_a**2)
        sigma_mu  = sigma * math.sqrt(0.7 * f_a**2 + 0.3 * f_h**2)
        drift_lam = -0.5 * sigma_lam**2
        drift_mu  = -0.5 * sigma_mu**2

        rng = np.random.default_rng(0)
        s_1x2, s_o25, s_mk, s_matrices, mult_tot = [], [], [], [], []
        p_sec = p_elo if (cross or neutral) else p_lr
        for _ in range(500):
            m_l = math.exp(rng.normal(drift_lam, sigma_lam))
            m_v = math.exp(rng.normal(drift_mu, sigma_mu))
            pert_lam = lam * m_l
            pert_mu  = mu  * m_v
            mult_tot.append(0.5 * (m_l + m_v))
            Ms = md.matriz(pert_lam, pert_mu, rho)
            p_dc_s = md.probs_1x2(Ms)
            if escenario:
                s_1x2.append(p_dc_s)
            else:
                s_1x2.append(w_dc * p_dc_s + (1.0 - w_dc) * p_sec)
            matriz_s = md.reconciliar_matriz(Ms, s_1x2[-1])
            s_matrices.append(matriz_s)
            mk_s = md.mercados_goles(matriz_s)
            s_mk.append(mk_s)
            s_o25.append(mk_s["Over 2.5"])

        s_1x2 = np.array(s_1x2)
        mult_tot = np.array(mult_tot)
        lo, hi = np.percentile(s_1x2, 10, axis=0), np.percentile(s_1x2, 90, axis=0)
        p25 = np.percentile(s_1x2, 25, axis=0)
        consenso = md.diagnosticar_consenso(p_dc, p_elo, None if (cross or escenario) else p_lr, n_h, n_a)

        st.subheader(f"{home} vs {away}")
        if basico:
            st.caption(f"Liga sin stats detalladas (solo 1X2 y goles) | {n_h} PJ vs {n_a} PJ · {consenso['estado']}")
        else:
            nota_incert = f" ⚠️ (incertidumbre alta: {n_h if n_h < 10 else n_a} PJ)" if min(n_h, n_a) < 10 else ""
            st.caption(f"Elo interno: {est_h.elo.rating(home):.0f} ({n_h} PJ) vs {est_a.elo.rating(away):.0f} ({n_a} PJ)"
                       + (" · cancha neutral" if neutral else "") + f" · Modelo: {usado}{nota_incert}")
            if consenso["es_trampa"]:
                st.warning(f"{consenso['estado']} — {consenso['mensaje']}")
            else:
                st.caption(f"{consenso['estado']} — {consenso['mensaje']}")

        if cross:
            st.warning("Partido entre ligas: el resultado depende del supuesto de fuerza relativa de cada liga "
                       "(ver el panel ⚖️). No hay datos propios para validarlo.")

        info_fifa_ctx = None
        if es_modo_fifa and contexto_manual:
            fn_ctx_f = getattr(md, "ajuste_contexto_seleccion", None)
            if callable(fn_ctx_f):
                info_fifa_ctx = fn_ctx_f(home, away, torneo_nombre=torneo_partido, fase=fase_partido, neutral=neutral)
                if info_fifa_ctx.get("activo") and info_fifa_ctx.get("resumen"):
                    st.info(info_fifa_ctx["resumen"])

        # ---- Ganador (todas las ligas, 90 min reglamentarios) ----
        for col, nombre, i in zip(st.columns(3), ["Local", "Empate", "Visita"], range(3)):
            col.metric(nombre, f"{p_fin[i] * 100:.1f}%")
            col.caption(f"rango {lo[i] * 100:.0f}–{hi[i] * 100:.0f}%")
            col.progress(float(p_fin[i]))

        if es_modo_fifa and "mata" in str(fase_partido).lower():
            fn_mm = getattr(md, "probabilidad_clasificacion_matamata", None)
            if callable(fn_mm):
                mm = fn_mm(p_fin, home, away, lam, mu)
                st.caption("Escenario de partido único con prórroga proporcional y penales 50/50. Sin validar.")
                st.markdown("#### 🏅 ¿Quién Clasifica a la Siguiente Ronda? (Mata-Mata: 90' + Prórroga + Penales)")
                m1, m2 = st.columns(2)
                m1.metric(f"Clasifica {home}", f"{mm['clasifica_h'] * 100:.1f}%",
                          f"Cuota justa: {mm['cuota_justa_clas_h']:.2f}")
                m2.metric(f"Clasifica {away}", f"{mm['clasifica_a'] * 100:.1f}%",
                          f"Cuota justa: {mm['cuota_justa_clas_a']:.2f}")
                df_mm = pd.DataFrame([
                    {
                        "Selección": home,
                        "Gana en 90' %": round(mm["gana_90_h"] * 100, 1),
                        "Gana en Tiempo Extra %": round(mm["gana_et_h"] * 100, 1),
                        "Gana por Penales %": round(mm["gana_pen_h"] * 100, 1),
                        "TOTAL CLASIFICA %": round(mm["clasifica_h"] * 100, 1),
                        "Cuota Justa Clasificar": mm["cuota_justa_clas_h"],
                    },
                    {
                        "Selección": away,
                        "Gana en 90' %": round(mm["gana_90_a"] * 100, 1),
                        "Gana en Tiempo Extra %": round(mm["gana_et_a"] * 100, 1),
                        "Gana por Penales %": round(mm["gana_pen_a"] * 100, 1),
                        "TOTAL CLASIFICA %": round(mm["clasifica_a"] * 100, 1),
                        "Cuota Justa Clasificar": mm["cuota_justa_clas_a"],
                    },
                ]).set_index("Selección")
                st.dataframe(df_mm, width="stretch")


        # ---- Goles (todas las ligas) ----
        st.markdown("#### ⚽ Goles")
        g1, g2, g3 = st.columns(3)
        goles_i, goles_j = np.indices(M.shape)
        media_h, media_a = float((M * goles_i).sum()), float((M * goles_j).sum())
        g1.metric(home[:14], f"{media_h:.2f}")
        g2.metric(away[:14], f"{media_a:.2f}")
        g3.metric("Total esperado", f"{media_h + media_a:.2f}")
        mk = md.mercados_goles(M)

        if basico:
            solo_goles = ["Over 1.5", "Under 1.5", "Over 2.5", "Under 2.5", "Over 3.5", "Under 3.5"]
            st.dataframe(pd.DataFrame({"Probabilidad %": {k: mk[k] * 100 for k in solo_goles}}).round(1),
                         width="stretch")
        else:
            fn_rxg_h = getattr(est_h, "resumen_xg", None)
            fn_rxg_a = getattr(est_a, "resumen_xg", None)
            if callable(fn_rxg_h) and callable(fn_rxg_a):
                xgh_st, xga_st = fn_rxg_h(home), fn_rxg_a(away)
                if not np.isnan(xgh_st["xGF"]) and not np.isnan(xga_st["xGF"]):
                    df_xg = pd.DataFrame([
                        {
                            "Equipo": home[:18],
                            "xG a favor (EWMA)": round(xgh_st["xGF"], 2),
                            "xG en contra (EWMA)": round(xgh_st["xGA"], 2),
                            "Goles reales (EWMA)": round(xgh_st["GF"], 2),
                            "Efectividad vs xG": f"{xgh_st['suerte']:+.2f}",
                        },
                        {
                            "Equipo": away[:18],
                            "xG a favor (EWMA)": round(xga_st["xGF"], 2),
                            "xG en contra (EWMA)": round(xga_st["xGA"], 2),
                            "Goles reales (EWMA)": round(xga_st["GF"], 2),
                            "Efectividad vs xG": f"{xga_st['suerte']:+.2f}",
                        },
                    ]).set_index("Equipo")
                    st.caption("Calidad de ocasiones reciente (xG post-partido integrado en Dixon-Coles y en el Clasificador):")
                    st.dataframe(df_xg, width="stretch")

            comp = pd.DataFrame({"Local %": [p_elo[0], p_dc[0], p_lr[0]], "Empate %": [p_elo[1], p_dc[1], p_lr[1]],
                                 "Visita %": [p_elo[2], p_dc[2], p_lr[2]]},
                                index=["Solo Elo", "Dixon-Coles", "Clasificador"]) * 100
            bay_info = None
            if min(o_h, o_d, o_a) > 1:
                p_mkt = db.desmargenar_cuotas([o_h, o_d, o_a])
                fn_bay = getattr(md, "actualizar_prob_bayesiana_mercado", None)
                bay_info = (fn_bay(p_fin, p_mkt, n_h=n_h, n_a=n_a, spread_pp=consenso["spread_pp"])
                            if callable(fn_bay) else {"p_post": p_fin, "w_modelo": 1.0, "w_mercado": 0.0})
                comp.loc["Mercado (sin margen)"] = p_mkt * 100
                comp.loc["Fusión Bayesiana (Modelo+Mercado)"] = bay_info["p_post"] * 100
                comp.loc["Diferencia vs mercado (pp)"] = (p_fin - p_mkt) * 100
            st.markdown("#### 📊 Comparación de modelos")
            st.dataframe(comp.round(1).fillna("-"), width="stretch")

            if min(o_h, o_d, o_a) > 1:
                st.markdown("#### 💹 Valor esperado estimado")
                # Las cuotas ingresadas sirven como precio y referencia del mercado.
                # El EV mostrado usa la probabilidad del modelo sin fusionar.
                filas_ev = {}
                for nombre, p_mod, p_ref, cuota in zip(
                    ("Local (1)", "Empate (X)", "Visita (2)"),
                    p_fin, bay_info["p_post"], (o_h, o_d, o_a)
                ):
                    filas_ev[nombre] = {
                        "Cuota": cuota,
                        "Modelo %": round(float(p_mod) * 100, 1),
                        "Mezcla con mercado %": round(float(p_ref) * 100, 1),
                        "EV estimado del modelo %": round((float(p_mod) * cuota - 1) * 100, 2),
                    }
                st.caption("Estimaciones sin validar para apuestas reales. La mezcla utiliza estas mismas cuotas como referencia.")
                st.dataframe(pd.DataFrame(filas_ev).T)

            st.dataframe(pd.DataFrame({"Probabilidad %": {k: v * 100 for k, v in mk.items()}}).round(1),
                         width="stretch")
            st.caption(f"Over 2.5: {np.median(s_o25) * 100:.1f}% "
                       f"(rango {np.percentile(s_o25, 10) * 100:.0f}–{np.percentile(s_o25, 90) * 100:.0f}%)")
            doble = {"1X (local o empate)": p_fin[0] + p_fin[1], "X2 (visita o empate)": p_fin[1] + p_fin[2],
                     "12 (sin empate)": p_fin[0] + p_fin[2]}
            st.dataframe(pd.DataFrame({"Probabilidad %": {k: v * 100 for k, v in doble.items()}}).round(1),
                         width="stretch")

            asiaticos = md.mercados_asiaticos(M, p_fin=p_fin, home=home[:14], away=away[:14])
            with st.expander("🌏 Coberturas Asiáticas y Draw No Bet (Empate No Acción)"):
                st.caption("Draw No Bet (AH 0.0) y las líneas enteras/.25/.75 devuelven total o parcialmente el stake en caso de empate.")
                st.write("**Hándicap Asiático y Draw No Bet**")
                st.dataframe(asiaticos["handicap"].round(1), width="stretch")
                st.write("**Líneas de Goles Asiáticas**")
                st.dataframe(asiaticos["goles"].round(1), width="stretch")

            st.markdown("#### 🎯 Marcadores más probables")
            ts = md.top_marcadores(M, 5)
            for col, (sc, pr) in zip(st.columns(len(ts)), ts):
                col.metric(sc, f"{pr * 100:.1f}%")

        # ---- Funciones para aislar varianza con decaimiento temporal y sin duplicar partidos ----
        def _pesos_temp(fechas_s):
            f_ref = max(fecha, fechas_s.max()) if len(fechas_s) else fecha
            dias = (f_ref - fechas_s).dt.days.to_numpy(float).clip(min=0)
            return np.exp(-np.log(2) / half_life * dias)

        def disp_partido(df_h, df_a, eq_h, eq_a, c_h, c_a):
            m_h = (df_h["HomeTeam"] == eq_h) | (df_h["AwayTeam"] == eq_h)
            m_a = (df_a["HomeTeam"] == eq_a) | (df_a["AwayTeam"] == eq_a)
            if not cross:
                m = m_h | m_a
                sub = df_h.loc[m, [c_h, c_a, "Date"]].dropna()
                tot = sub[c_h] + sub[c_a]
                w = _pesos_temp(sub["Date"])
            else:
                sub_h = df_h.loc[m_h, [c_h, c_a, "Date"]].dropna()
                sub_a = df_a.loc[m_a, [c_h, c_a, "Date"]].dropna()
                tot = pd.concat([sub_h[c_h] + sub_h[c_a], sub_a[c_h] + sub_a[c_a]], ignore_index=True)
                w = np.concatenate([_pesos_temp(sub_h["Date"]), _pesos_temp(sub_a["Date"])])
            if len(tot) >= 15:
                return md.dispersion_nb(tot.reset_index(drop=True), weights=w, min_muestras=15)
            sub_l = df_h[[c_h, c_a, "Date"]].dropna()
            return md.dispersion_nb((sub_l[c_h] + sub_l[c_a]).reset_index(drop=True),
                                    weights=_pesos_temp(sub_l["Date"]))

        def disp_equipo(df_t, eq_t, c_h, c_a):
            m = (df_t["HomeTeam"] == eq_t) | (df_t["AwayTeam"] == eq_t)
            sub = df_t.loc[m, ["HomeTeam", c_h, c_a, "Date"]].dropna()
            s = pd.Series(np.where(sub["HomeTeam"] == eq_t, sub[c_h], sub[c_a]))
            if len(s) >= 10:
                return md.dispersion_nb(s, weights=_pesos_temp(sub["Date"]), min_muestras=10)
            sub_l = df_t[[c_h, c_a, "Date"]].dropna()
            tot_l = pd.concat([sub_l[c_h], sub_l[c_a]], ignore_index=True)
            w_l = np.tile(_pesos_temp(sub_l["Date"]), 2)
            return md.dispersion_nb(tot_l, weights=w_l)

        # ---- Córners y tiros a puerta ----
        tablas_ct, sec_cands = [], []
        for etiqueta, clave, favor, contra, ch, ca, lns in (
            ("Córners", "corners", "C", "CA", "HC", "AC", [8.5, 9.5, 10.5, 11.5]),
            ("Tiros a puerta", "tiros", "ST", "STA", "HST", "AST", [6.5, 7.5, 8.5, 9.5]),
        ):
            if not disp[clave]:
                continue
            eh, ea = esperados(est_h, est_a, home, away, favor, contra, dh, ch, da, ca)
            tot_esp = eh + ea

            r_tot = disp_partido(dh, da, home, away, ch, ca)
            po = md.prob_over_nb(tot_esp, r_tot, lns)
            mu_sim = tot_esp * mult_tot[::5]  # 100 muestras para cuantiles de conteos
            for l in (lns[0], lns[-1]):
                p_ov = po[l]
                sim_ov = [md.prob_over_nb(float(m_s), r_tot, [l])[l] for m_s in mu_sim]
                sec_cands.append({"familia": etiqueta, "nombre": f"Over {l} {etiqueta.lower()}",
                                  "prob": p_ov, "muestras": sim_ov})
                sec_cands.append({"familia": etiqueta, "nombre": f"Under {l} {etiqueta.lower()}",
                                  "prob": 1.0 - p_ov, "muestras": [1.0 - x for x in sim_ov]})

            fila = {"Esp. local": eh, "Esp. visita": ea, "Total": tot_esp}
            fila.update({f"Over {l}": v * 100 for l, v in po.items()})
            tablas_ct.append((etiqueta, pd.DataFrame([fila], index=[etiqueta])))

        if tablas_ct:
            st.markdown("#### 🚩 Córners y 🎯 tiros a puerta")
            st.caption("Mercados muy ruidosos: úsalos como orientación, no como señal fuerte.")
            for _, df_ct in tablas_ct:
                formato_ct = {col: "{:.1f}%" for col in df_ct.columns if "Over" in col}
                formato_ct.update({"Esp. local": "{:.1f}", "Esp. visita": "{:.1f}", "Total": "{:.1f}"})
                st.dataframe(df_ct.style.format(formato_ct, na_rep="-"), width="stretch")

        # ---- Faltas y tarjetas por equipo (con factor árbitro bayesiano) ----
        if disp["faltas"] or disp["tarjetas"]:
            st.markdown("#### 🟨 Faltas y tarjetas por equipo")
            fn_farb = getattr(est_h, "factor_arbitro", None)
            f_arb = (fn_farb(None if arbitro_sel.startswith("Promedio") else arbitro_sel)
                     if callable(fn_farb) else {"faltas": 1.0, "amarillas": 1.0, "rojas": 1.0, "partidos": 0})
            if f_arb["partidos"] > 0:
                st.caption(f"Árbitro activo: **{arbitro_sel}** ({f_arb['partidos']} PJ en liga) · "
                           f"Ajuste bayesiano: Faltas ×{f_arb['faltas']:.2f}, Amarillas ×{f_arb['amarillas']:.2f}, Rojas ×{f_arb['rojas']:.2f}")
            else:
                st.caption("Usando rigor arbitral promedio de la liga (puedes elegir un árbitro específico en 🎛️ Escenario).")
            equipo = pd.DataFrame(index=[home[:18], away[:18], "Total"])
            tot_tablas, eq_tablas = {}, {}

            if disp["faltas"]:
                fh, fa = esperados(est_h, est_a, home, away, "F", "FA", dh, "HF", da, "AF")
                fh, fa = fh * f_arb["faltas"], fa * f_arb["faltas"]
                equipo["Faltas"] = [fh, fa, fh + fa]
                
                r_tot = disp_partido(dh, da, home, away, "HF", "AF")
                r_eq_h = disp_equipo(dh, home, "HF", "AF")
                r_eq_a = disp_equipo(da, away, "HF", "AF")
                
                tot_tablas["Faltas totales"] = {f"Over {l}": v * 100 for l, v in
                                                md.prob_over_nb(fh + fa, r_tot, [20.5, 22.5, 24.5, 26.5]).items()}
                eq_tablas["Faltas"] = pd.DataFrame(
                    {f"Over {l}": [md.prob_over_nb(fh, r_eq_h, [l])[l] * 100,
                                   md.prob_over_nb(fa, r_eq_a, [l])[l] * 100]
                     for l in [10.5, 12.5, 14.5]}, index=[home[:18], away[:18]])

            if disp["tarjetas"]:
                mult_tf = float(info_fifa_ctx["mult_tarj"]) if (es_modo_fifa and info_fifa_ctx) else 1.0
                yh, ya = esperados(est_h, est_a, home, away, "Y", "YA", dh, "HY", da, "AY")
                yh, ya = yh * f_arb["amarillas"] * mult_tf, ya * f_arb["amarillas"] * mult_tf
                equipo["Amarillas"] = [yh, ya, yh + ya]
                
                r_tot = disp_partido(dh, da, home, away, "HY", "AY")
                r_eq_h = disp_equipo(dh, home, "HY", "AY")
                r_eq_a = disp_equipo(da, away, "HY", "AY")
                
                tot_tablas["Amarillas totales"] = {f"Over {l}": v * 100 for l, v in
                                                   md.prob_over_nb(yh + ya, r_tot, [2.5, 3.5, 4.5, 5.5]).items()}
                eq_tablas["Amarillas"] = pd.DataFrame(
                    {f"Over {l}": [md.prob_over_nb(yh, r_eq_h, [l])[l] * 100,
                                   md.prob_over_nb(ya, r_eq_a, [l])[l] * 100]
                     for l in [0.5, 1.5, 2.5, 3.5]}, index=[home[:18], away[:18]])

            if disp["tarjetas"] and disp["rojas"]:
                mult_rf = float(info_fifa_ctx["mult_tarj"]) if (es_modo_fifa and info_fifa_ctx) else 1.0
                rh, ra = esperados(est_h, est_a, home, away, "R", "RA", dh, "HR", da, "AR")
                rh = (0.5 * rh + 0.5 * dh["HR"].mean()) * f_arb["rojas"] * mult_rf
                ra = (0.5 * ra + 0.5 * da["AR"].mean()) * f_arb["rojas"] * mult_rf
                equipo["Rojas"] = [rh, ra, rh + ra]
                equipo["P(≥1 roja) %"] = [(1 - math.exp(-m)) * 100 for m in (rh, ra, rh + ra)]

            st.dataframe(equipo.round(2).fillna("-"), width="stretch")
            
            for nombre, probs in tot_tablas.items():
                st.dataframe(pd.DataFrame(probs, index=[nombre]).style.format("{:.1f}%", na_rep="-"), width="stretch")
            
            with st.expander("📋 Líneas por equipo"):
                for nombre, tabla in eq_tablas.items():
                    st.write(f"**{nombre}**")
                    st.dataframe(tabla.style.format("{:.1f}%", na_rep="-"), width="stretch")

        # ---- Resumen de mercados individuales ----
        st.markdown("#### Resumen: Mercados individuales")
        if copa_domestica:
            st.warning("La evidencia histórica procede de la liga de cada equipo. "
                       "La calibración específica de esta copa aún no está validada.")
        st.caption("Hasta tres opciones individuales con cuota del proveedor, historial fuera de muestra "
                   "y valor esperado prudente. La disponibilidad local puede variar.")
        with st.expander("Cómo se eligen los mercados"):
            st.write("Se exige cuota confirmada y reciente, al menos 80 casos históricos y 20 comparables, "
                     "mejora Brier de 2% y EV prudente por encima del umbral. El EV prudente reduce la "
                     "probabilidad según sensibilidad y calibración histórica. Los filtros son exploratorios.")
        cuotas_validas, avisos_cuotas = rm.validar_cotizaciones(
            cotizaciones, home, away, fecha.date(), datetime.now().astimezone(), edad_max
        )
        if aviso_proveedor:
            st.info(aviso_proveedor)
        elif cuotas_validas:
            st.caption(f"PropLine entregó {len(cotizaciones)} precios compatibles; "
                       f"{len(cuotas_validas)} mercados superaron el filtro de antigüedad.")
        if copa_domestica and cross and cuotas_validas:
            probabilidades = rm.probabilidades_marcador(M)
            comparacion = []
            for clave, precio in cuotas_validas.items():
                prob = probabilidades.get(clave)
                cuota = precio["cuota"]
                if prob is None or not cuota_min <= cuota <= cuota_max:
                    continue
                comparacion.append({
                    "Mercado": rm.etiqueta_mercado(clave, home, away), "Casa": precio["casa"],
                    "Cuota": cuota, "Prob. modelo %": round(prob * 100, 1),
                    "EV modelo %": round((prob * cuota - 1) * 100, 1),
                })
            if comparacion:
                st.markdown("#### Comparación orientativa de cuotas")
                st.caption("Estimaciones de goles y resultado para el cruce de categorías. "
                           "La fuerza relativa es supuesta y falta validación histórica de la copa.")
                st.dataframe(pd.DataFrame(comparacion).sort_values("EV modelo %", ascending=False).head(8),
                             hide_index=True, width="stretch")
        if avisos_cuotas:
            st.warning(f"Se descartaron {len(avisos_cuotas)} cuotas. Motivos: "
                       + "; ".join(sorted(set(avisos_cuotas))))
        if cuota_max < cuota_min:
            st.warning("La cuota máxima debe ser igual o superior a la mínima.")
        elif not cuotas_validas:
            st.info("No hay cuotas recientes identificadas para este partido. No se generan recomendaciones sin precio.")
        elif cross or escenario or contexto_manual or arbitro_sel != "Promedio de la liga (sin especificar)":
            st.info("Este escenario incluye ajustes o cruces sin validación histórica equivalente. "
                    "No se muestran recomendaciones respaldadas.")
        else:
            candidatos_res = rm.candidatos(M, s_matrices, est_h, dh, home, away, fecha, half_life, mult_tot)
            codigo_res = "FIFA" if es_modo_fifa else fuentes_modelo[lig_h]["codigo"]
            evidencia = evaluar_resumen(codigo_res, half_life, w_dc, corte_pred.isoformat())
            elegidos = rm.seleccionar(candidatos_res, evidencia, max_picks=3, M=M,
                                      cuotas=cuotas_validas, cuota_min=cuota_min,
                                      cuota_max=cuota_max, ev_min=ev_min)
            with st.expander("Auditar cuotas y descartes", expanded=not bool(elegidos)):
                diagnosticos = []
                for clave, precio in cuotas_validas.items():
                    d = rm.evaluar_cotizada(clave, candidatos_res.get(clave), evidencia.get(clave), precio,
                                            cuota_min=cuota_min, cuota_max=cuota_max, ev_min=ev_min)
                    diagnosticos.append({
                        "Mercado": rm.etiqueta_mercado(clave, home, away), "Casa": precio["casa"],
                        "Cuota": precio["cuota"], "Capturada": precio["capturada_en"],
                        "Prob. modelo %": round(d["Probabilidad"] * 100, 1) if "Probabilidad" in d else None,
                        "Prob. implícita %": round(100 / precio["cuota"], 1),
                        "EV modelo %": round(d["EV modelo"] * 100, 1) if "EV modelo" in d else None,
                        "EV prudente %": round(d["EV prudente"] * 100, 1) if "EV prudente" in d else None,
                        "Casos comparables": d.get("N comparable"),
                        "Mejora Brier %": round(d["Habilidad Brier"] * 100, 1) if "Habilidad Brier" in d else None,
                        "Evaluación": d["Motivo"],
                    })
                tabla_diagnosticos = pd.DataFrame(diagnosticos)
                if not tabla_diagnosticos.empty:
                    tabla_diagnosticos = tabla_diagnosticos.sort_values("EV modelo %", ascending=False, na_position="last")
                    st.dataframe(tabla_diagnosticos, width="stretch", hide_index=True)

            if elegidos:
                for col, pick in zip(st.columns(len(elegidos)), elegidos):
                    col.metric(rm.etiqueta_mercado(pick["clave"], home, away), f"Cuota {pick['Cuota']:.2f}")
                    col.caption(f"{pick['Casa']} · EV prudente {pick['EV prudente'] * 100:+.1f}% "
                                f"· n={pick['N comparable']}")
                st.dataframe(pd.DataFrame([{
                    "Mercado": rm.etiqueta_mercado(p["clave"], home, away),
                    "Casa": p["Casa"], "Cuota ofrecida": p["Cuota"], "Capturada": p["Capturada"],
                    "Probabilidad estimada %": round(p["Probabilidad"] * 100, 1),
                    "Probabilidad implícita %": round(p["Prob. implícita"] * 100, 1),
                    "Probabilidad prudente %": round(p["Prob. prudente"] * 100, 1),
                    "EV estimado %": round(p["EV modelo"] * 100, 1),
                    "EV prudente %": round(p["EV prudente"] * 100, 1),
                    "Sensibilidad P10–P90": f"{p['P10'] * 100:.0f}–{p['P90'] * 100:.0f}%",
                    "Frecuencia histórica comparable %": round(p["Frecuencia observada"] * 100, 1),
                    "Casos comparables": p["N comparable"], "Casos evaluados": p["N histórico"],
                    "Mejora Brier vs frecuencia base %": round(p["Habilidad Brier"] * 100, 1),
                } for p in elegidos]).set_index("Mercado"), width="stretch")
            else:
                if diagnosticos:
                    motivos = pd.Series([d["Evaluación"] for d in diagnosticos]).value_counts()
                    st.caption("Motivos de descarte · " + " · ".join(f"{k} ({v})" for k, v in motivos.items()))
                st.info("Ninguna cuota confirmada cumple todos los filtros de precio, valor y respaldo histórico. "
                        "No hay recomendación para este partido con los precios recibidos.")
            st.caption("El respaldo histórico es limitado y no garantiza aciertos ni rentabilidad. "
                       "Los mercados de conteos requieren estadísticas observadas suficientes.")

# --------------------------------- RANKING ------------------------------------
with tab2:
    if P_main is None:
        st.info("Esta competición no tiene datos suficientes. Ve a **🗄️ Datos**.")
    else:
        est = P_main["estado"]
        with db.sesion() as con:
            eqs = data_bot.obtener_equipos_vigentes(con, cod_activo_principal)
        fn_rxg = getattr(est, "resumen_xg", None)
        rk_data = {
            "Equipo": eqs,
            "Elo": [round(est.elo.rating(t)) for t in eqs],
        }
        if es_modo_fifa:
            rk_data["Puntos FIFA"] = [int(RANKING_FIFA_PUNTOS.get(t, 1380)) for t in eqs]
        rk_data["Partidos"] = [est.n.get(t, 0) for t in eqs]
        rk_data["Forma (últ. 5, pts)"] = [sum(est.pts.get(t, [])[-5:]) for t in eqs]
        if callable(fn_rxg):
            rk_data["xGF (EWMA)"] = [round(fn_rxg(t)["xGF"], 2) for t in eqs]
            rk_data["xGA (EWMA)"] = [round(fn_rxg(t)["xGA"], 2) for t in eqs]
        rk = pd.DataFrame(rk_data)
        col_ord = "Puntos FIFA" if es_modo_fifa else "Elo"
        rk = rk.sort_values([col_ord, "Elo"], ascending=False).reset_index(drop=True)
        rk.index += 1
        st.caption("En Selecciones FIFA se combina el Ranking FIFA oficial con el Elo dinámico reciente." if es_modo_fifa
                   else "El Elo solo es comparable dentro de la misma liga.")
        st.dataframe(rk, width="stretch")
        st.bar_chart(rk.head(15).set_index("Equipo")["Elo"])
        with db.sesion() as con:
            db.guardar_elo(con, cod_activo_principal, est.elo.ratings, est.n)

# ------------------------------- COMBINADAS -----------------------------------
with tab_comb:
    st.subheader("🎯 Escáner de Jornada y Armador de Combinadas")
    st.caption("Busca automáticamente los partidos del día en las ligas de la app o arma tu propia lista de encuentros "
               "para detectar los más seguros y construir la Mejor Combinada Doble (2) y Triple (3).")

    if "partidos_jornada" not in st.session_state:
        st.session_state["partidos_jornada"] = []

    col_f1, col_f2 = st.columns([2, 1])
    fecha_jornada = pd.Timestamp(col_f1.date_input("📅 Fecha de los partidos a buscar", value=date.today(), key="f_comb"))
    ventana_dias = col_f2.selectbox("🗓️ Rango de búsqueda", [0, 1, 2, 3], index=0,
                                    format_func=lambda d: "Solo ese día" if d == 0 else f"Ese día + {d} día(s)")
    opciones_busq = (list(COMPETENCIAS_FIFA) + list(LIGAS) + list(TORNEOS_INTERNACIONALES)
                     if es_modo_fifa else list(LIGAS) + list(TORNEOS_INTERNACIONALES) + list(COMPETENCIAS_FIFA))
    def_busq = list(COMPETENCIAS_FIFA) if es_modo_fifa else (list(LIGAS) + list(TORNEOS_INTERNACIONALES))
    ligas_busq = st.multiselect("🏆 Ligas y Torneos Internacionales donde buscar partidos del día",
                                opciones_busq, default=def_busq, key="ligs_comb")

    b_busq, b_limp = st.columns([3, 1])
    if b_busq.button("🔎 Buscar partidos del día", width="stretch"):
        with st.spinner("Buscando partidos programados en las competiciones seleccionadas..."):
            with db.sesion() as con:
                fn_busq = getattr(data_bot, "buscar_partidos_del_dia", None)
                hallados = fn_busq(con, fecha_jornada, ligas_busq, ventana_dias=ventana_dias) if callable(fn_busq) else []
        st.session_state["partidos_jornada"] = hallados
        if hallados:
            st.success(f"✅ Se encontraron {len(hallados)} partido(s) en las competiciones seleccionadas.")
        else:
            st.warning("No se encontraron partidos programados en esa fecha para las competiciones seleccionadas. "
                       "Puedes probar ampliando el rango de días o agregar partidos manualmente abajo.")

    if b_limp.button("🗑️ Vaciar lista", width="stretch"):
        st.session_state["partidos_jornada"] = []

    with st.expander("➕ Agregar partidos manualmente a la lista (ligas domésticas, Selecciones FIFA, Champions o Libertadores)"):
        es_int_man = st.checkbox("🌐 Cruce internacional de clubes (Champions, Libertadores, etc.)",
                                 value=False, key="cm_int")
        if not es_int_man:
            opciones_man = (list(COMPETENCIAS_FIFA) + list(LIGAS)) if es_modo_fifa else (list(LIGAS) + list(COMPETENCIAS_FIFA))
            idx_man_def = 0 if es_modo_fifa else opciones_man.index(liga_principal)
            lig_man = st.selectbox("Liga / Competencia del partido", opciones_man, index=idx_man_def, key="cm_liga")
            cod_man = "FIFA" if lig_man in COMPETENCIAS_FIFA else LIGAS[lig_man]["codigo"]
            with db.sesion() as con:
                eqs_man = data_bot.obtener_equipos_vigentes(con, cod_man)
            if len(eqs_man) >= 2:
                mc1, mc2, mc3 = st.columns([2, 2, 1])
                mh = mc1.selectbox("Local", eqs_man, index=0, key="cm_h")
                ma = mc2.selectbox("Visita", eqs_man, index=min(1, len(eqs_man) - 1), key="cm_a")
                if mc3.button("➕ Añadir", width="stretch"):
                    if mh != ma:
                        nuevo = {"liga": lig_man, "codigo": cod_man, "codigo_a": cod_man,
                                 "fecha": fecha_jornada.strftime("%Y-%m-%d"),
                                 "local": mh, "visita": ma, "fuente": "manual"}
                        if not any(p.get("codigo") == cod_man and p["local"] == mh and p["visita"] == ma
                                   for p in st.session_state["partidos_jornada"]):
                            st.session_state["partidos_jornada"].append(nuevo)
                    else:
                        st.warning("Elige dos equipos distintos.")
        else:
            ETQ_INV = "🌐 Club Invitado UEFA / CONMEBOL (Otras ligas)"
            torneo_etq = st.selectbox("Torneo internacional", list(TORNEOS_INTERNACIONALES), key="cm_torneo")
            ic1, ic2 = st.columns(2)
            orig_h = ic1.selectbox("Origen del Local", list(LIGAS) + [ETQ_INV], index=0, key="cm_orig_h")
            orig_a = ic2.selectbox("Origen de la Visita", list(LIGAS) + [ETQ_INV], index=min(1, len(LIGAS)), key="cm_orig_a")
            with db.sesion() as con:
                if orig_h == ETQ_INV:
                    eqs_ih = sorted(EQUIPOS_INVITADOS.keys())
                    cod_ih = "EXT"
                else:
                    cod_ih = LIGAS[orig_h]["codigo"]
                    eqs_ih = data_bot.obtener_equipos_vigentes(con, cod_ih)
                if orig_a == ETQ_INV:
                    eqs_ia = sorted(EQUIPOS_INVITADOS.keys())
                    cod_ia = "EXT"
                else:
                    cod_ia = LIGAS[orig_a]["codigo"]
                    eqs_ia = data_bot.obtener_equipos_vigentes(con, cod_ia)
            if eqs_ih and eqs_ia:
                mc1, mc2, mc3 = st.columns([2, 2, 1])
                mh = mc1.selectbox("Local (Internacional)", eqs_ih, index=0, key="cm_ih")
                ma = mc2.selectbox("Visita (Internacional)", eqs_ia, index=min(1, len(eqs_ia) - 1), key="cm_ia")
                if mc3.button("➕ Añadir cruce", width="stretch"):
                    if mh != ma or cod_ih != cod_ia:
                        elo_eh = EQUIPOS_INVITADOS[mh]["elo"] if cod_ih == "EXT" and mh in EQUIPOS_INVITADOS else None
                        elo_ea = EQUIPOS_INVITADOS[ma]["elo"] if cod_ia == "EXT" and ma in EQUIPOS_INVITADOS else None
                        nuevo = {
                            "liga": torneo_etq,
                            "codigo": cod_ih,
                            "codigo_a": cod_ia,
                            "fecha": fecha_jornada.strftime("%Y-%m-%d"),
                            "local": mh,
                            "visita": ma,
                            "elo_ext_h": elo_eh,
                            "elo_ext_a": elo_ea,
                            "fuente": "manual-int",
                        }
                        st.session_state["partidos_jornada"].append(nuevo)
                    else:
                        st.warning("Elige dos equipos distintos.")

    lista_actual = st.session_state["partidos_jornada"]
    if lista_actual:
        st.markdown(f"**📋 Partidos cargados para escanear ({len(lista_actual)}):**")
        df_prev = pd.DataFrame([
            {"Fecha": p.get("fecha", ""), "Liga / Torneo": p.get("liga", ""), "Local": p["local"],
             "Visita": p["visita"], "Origen": p.get("fuente", "")}
            for p in lista_actual
        ])
        st.dataframe(df_prev, width="stretch", hide_index=True)

        if st.button("📊 ANALIZAR PARTIDOS Y ARMAR COMBINADAS", width="stretch"):
            cods_unicos = sorted({
                c for p in lista_actual
                for c in (p.get("codigo"), p.get("codigo_a"))
                if c and c != "EXT"
            })
            mapa_ligas = {}
            for cod_u in cods_unicos:
                mapa_ligas[cod_u] = preparar_liga(cod_u, half_life, corte=min(pd.Timestamp(fecha_jornada), pd.Timestamp(date.today())).isoformat())
            if any(p is None for p in mapa_ligas.values()):
                st.warning("Falta historial anterior a la fecha para alguna competición.")
                st.stop()
            res_scan = md.escanear_jornada(lista_actual, mapa_ligas, fecha_jornada, w_dc=w_dc, sigma=0.12)

            if res_scan.get("combinada"):
                cb = res_scan["combinada"]
                st.success(
                    f"🥇 **Mejor Combinada Doble (2 partidos):**  \n"
                    f"• {cb['Selección 1']}  \n"
                    f"• {cb['Selección 2']}  \n"
                    f"**Probabilidad conjunta:** `{cb['Probabilidad conjunta %']:.1f}%` "
                    f"(Sensibilidad Monte Carlo P10: `{cb['Producto sensibilidad P10 %']:.1f}%`) · "
                    f"**Cuota justa:** `{cb['Cuota justa combinada']:.2f}` · "
                    f"**Cuota con valor (EV≥2%):** `{cb.get('Cuota con valor (EV≥2%)', cb['Cuota justa combinada']):.2f}`"
                )
            if res_scan.get("triple"):
                tr = res_scan["triple"]
                st.info(
                    f"🥈 **Mejor Combinada Triple (3 partidos):**  \n"
                    f"• {tr['Selección 1']}  \n"
                    f"• {tr['Selección 2']}  \n"
                    f"• {tr['Selección 3']}  \n"
                    f"**Probabilidad conjunta:** `{tr['Probabilidad conjunta %']:.1f}%` "
                    f"(Sensibilidad Monte Carlo P10: `{tr['Producto sensibilidad P10 %']:.1f}%`) · "
                    f"**Cuota justa:** `{tr['Cuota justa combinada']:.2f}` · "
                    f"**Cuota con valor (EV≥2%):** `{tr.get('Cuota con valor (EV≥2%)', tr['Cuota justa combinada']):.2f}`"
                )
            if not res_scan["ranking"].empty:
                st.markdown("#### 📊 Ranking de probabilidades estimadas")
                st.caption("Ordenados por estimaciones experimentales. Los marcados como 🔴 Partido Trampa se excluyen de las combinadas.")
                st.dataframe(res_scan["ranking"], width="stretch", hide_index=True)


    else:
        st.info("Pulsa **🔎 Buscar partidos del día** arriba o abre **➕ Agregar partidos manualmente** para empezar.")

# --------------------------------- BITÁCORA -----------------------------------
with tab_bit:
    st.subheader("📓 Bitácora de Apuestas Reales (Pick Tracker & ROI)")
    st.caption("Registra tus jugadas de Betano / Betsafe para auditar tu tasa de acierto real, unidades ganadas, "
               "Yield / ROI y curva de evolución de tu banca.")

    with db.sesion() as con:
        res_bit = db.resumen_bitacora(con)
        df_bit = db.listar_apuestas(con)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Apuestas (Resueltas)", f"{res_bit['resueltas']} / {res_bit['total']}")
    k2.metric("Acierto %", f"{res_bit['acierto_pct']:.1f}%",
              f"{res_bit['ganadas']}G - {res_bit['perdidas']}P - {res_bit['nulas']}N")
    k3.metric("Ganancia Neta", f"{res_bit['ganancia_neta_u']:+.2f} u",
              f"Apostado: {res_bit['unidades_apostadas']:.1f} u")
    k4.metric("Yield / ROI Real", f"{res_bit['roi_pct']:+.2f}%")

    with st.expander("➕ Registrar nueva apuesta en la Bitácora", expanded=(res_bit["total"] == 0)):
        fn_txt = getattr(st, "text_input", lambda *_a, **kw: kw.get("value", ""))
        bc1, bc2 = st.columns(2)
        b_comp = bc1.selectbox("Competición", list(LIGAS) + list(COMPETENCIAS_FIFA) + list(TORNEOS_INTERNACIONALES),
                               index=0, key="bit_comp")
        b_casa = bc2.selectbox("Casa de apuestas", ["Betano", "Betsafe", "Pinnacle / Otra"], index=0, key="bit_casa")
        bp1, bp2 = st.columns(2)
        b_partido = fn_txt("Partido (ej. Universitario vs Alianza Lima)", value=f"{home} vs {away}", key="bit_part")
        b_sel = fn_txt("Mercado / Selección (ej. Gana Local, Over 2.5)", value=f"Gana {home}", key="bit_sel")
        bn1, bn2, bn3, bn4 = st.columns(4)
        b_cuota = bn1.number_input("Cuota tomada", 1.01, 500.0, 1.85, step=0.05, key="bit_cuota")
        b_prob = bn2.number_input("Prob. Modelo %", 1.0, 99.0, 58.0, step=1.0, key="bit_prob")
        b_stake = bn3.number_input("Stake (unidades)", 0.1, 100.0, 1.0, step=0.25, key="bit_stake")
        b_est = bn4.selectbox("Estado inicial", ["Pendiente", "Ganada", "Perdida", "Nula"], index=0, key="bit_est")
        if st.button("💾 Guardar apuesta en Bitácora", width="stretch"):
            if b_partido and b_sel:
                with db.sesion() as con:
                    db.registrar_apuesta(
                        con, date.today().isoformat(), b_comp, b_partido, b_sel,
                        cuota=b_cuota, prob_modelo=b_prob, stake_unidades=b_stake,
                        casa=b_casa, estado=b_est,
                    )
                st.success("✅ Apuesta registrada en la bitácora.")
                st.rerun()

    if not df_bit.empty:
        st.markdown("#### 📋 Historial de Apuestas Registradas")
        st.dataframe(df_bit, width="stretch", hide_index=True)

        u1, u2, u3 = st.columns([2, 2, 1])
        ids_disp = df_bit["ID"].tolist()
        id_sel = u1.selectbox("ID de apuesta a actualizar", ids_disp, index=0, key="bit_id_upd")
        nuevo_est = u2.selectbox("Cambiar estado a", ["Ganada", "Perdida", "Nula", "Pendiente", "🗑️ Eliminar"],
                                 index=0, key="bit_nuevo_est")
        if u3.button("✔️ Aplicar", width="stretch"):
            with db.sesion() as con:
                if nuevo_est.startswith("🗑️"):
                    db.eliminar_apuesta(con, id_sel)
                else:
                    db.actualizar_estado_apuesta(con, id_sel, nuevo_est)
            st.rerun()

        if len(res_bit["curva"]) > 1:
            st.markdown("#### 📈 Evolución Real de tu Banca (Unidades Netas)")
            st.line_chart(pd.DataFrame({"Unidades Netas": res_bit["curva"]}))

# --------------------------------- BACKTEST -----------------------------------
with tab3:
    if P_main is None:
        st.info("Esta liga no tiene datos suficientes. Ve a **🗄️ Datos**.")
    else:
        df, feats = P_main["df"], P_main["feats"]
        st.write("En cada bloque el modelo se reentrena **solo con partidos anteriores** y predice el siguiente. "
                 "Se compara contra Elo, cuotas de mercado (si existen) y una línea base.")
        max_t = min(800, max(0, len(df) - 300))
        max_t = (max_t // 20) * 20
        b1, b2 = st.columns(2)
        if max_t <= 100:
            n_test = max_t
            b1.caption(f"Partidos de prueba disponibles · {n_test}")
            if max_t < 100:
                st.info("Se requieren al menos 400 partidos para este backtest.")
        else:
            n_test = b1.slider("Partidos de prueba", 100, max_t, min(380, max_t), step=20)
        bloque = b2.slider("Reentrenar cada (días)", 7, 90, 21, step=7)
        clave = (liga_principal, half_life, w_dc, n_test, bloque, len(df))
        if st.button("▶️ Ejecutar backtest", width="stretch", disabled=max_t < 100):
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
            st.dataframe(tabla.style.format({"Log Loss": "{:.4f}", "Brier": "{:.4f}", "Accuracy": "{:.1%}"}),
                         width="stretch")
            st.caption("Menor Log Loss y Brier = mejor. Si no superas a las cuotas, no tienes ventaja sobre el mercado.")
            cal = bt.tabla_calibracion(R["ens"][sel_], y[sel_])
            st.markdown("#### Curva de calibración (Ensemble)")
            st.line_chart(cal.set_index("Predicho")[["Observado", "Ideal"]])
            st.dataframe(cal[["Predicho", "Observado", "N"]].round(3), width="stretch")
            evaluacion_cal = bt.evaluar_calibracion_temporal(R["ens"], y)
            if evaluacion_cal is not None:
                st.markdown("#### Prueba temporal de calibración")
                st.caption(
                    f"Temperatura {evaluacion_cal['temperatura']:.3f} ajustada con "
                    f"{evaluacion_cal['n_ajuste']} predicciones iniciales. "
                    f"Evaluada en las {evaluacion_cal['n_prueba']} posteriores. "
                    "Este ajuste es experimental y no se aplica a las predicciones de la interfaz."
                )
                st.dataframe(pd.DataFrame({
                    "Original": evaluacion_cal["original"],
                    "Calibrado": evaluacion_cal["calibrado"],
                }).T)

            if usar_m and "cuotas" in R:
                st.markdown("#### 💰 Simulación Financiera (ROI / Yield, Unidades y Drawdown)")
                st.caption("Simulación histórica con unidades planas y Kelly fraccionario. "
                           "Las cuotas pueden ser de cierre y no estar disponibles al decidir. "
                           "Los umbrales ajustados aquí requieren una prueba posterior independiente.")
                f1, f2 = st.columns(2)
                ev_min_pct = f1.slider("EV mínimo para apostar (%)", 0.0, 15.0, 2.0, step=0.5)
                prob_min_pct = f2.slider("Probabilidad mínima del modelo (%)", 40.0, 80.0, 55.0, step=5.0)
                res_fin, curvas_fin = {}, {}
                for nom_mod, p_mod in (("Ensemble", R["ens"]), ("Dixon-Coles", R["dc"]), ("Clasificador", R["lr"])):
                    sim = bt.simular_apuestas(p_mod[sel_], R["cuotas"][sel_], y[sel_],
                                              ev_min=ev_min_pct / 100.0, prob_min=prob_min_pct / 100.0)
                    res_fin[nom_mod] = sim["resumen"]
                    curvas_fin[nom_mod] = sim["curva"]
                st.dataframe(pd.DataFrame(res_fin).T, width="stretch")
                max_len = max(len(c) for c in curvas_fin.values())
                df_curvas = pd.DataFrame({
                    k: np.pad(c, (0, max_len - len(c)), mode="edge") for k, c in curvas_fin.items()
                })
                st.markdown("##### 📈 Evolución de Ganancias Acumuladas (Unidades)")
                st.line_chart(df_curvas)

# -------------------------------- METODOLOGÍA ---------------------------------
with tab5:
    st.markdown(f"""
**Datos:** Football Data, international_results y fuentes públicas adicionales según la competición.
La cobertura de estadísticas varía. Los registros antiguos sin procedencia de xG se ignoran para ese indicador.

**Dixon-Coles:** estima tasas de goles con resultados históricos, localía y corrección de marcadores bajos.
La vida media del peso temporal es de {half_life} días.

**Clasificador:** combina regresión logística y árboles con variables históricas. Para sedes neutrales y cruces
entre ligas se utiliza Elo como segundo modelo. La mezcla actual usa {w_dc:.0%} Dixon-Coles.
La matriz se ajusta para que sus resultados 1X2 coincidan con la mezcla.

**Entre ligas:** la fuerza relativa es un supuesto editable. Los partidos nacionales por sí solos
no identifican la diferencia entre ligas.

**Sensibilidad:** los percentiles Monte Carlo dependen de perturbaciones elegidas manualmente.
No representan intervalos de confianza validados. Las estimaciones de mercados secundarios y de clasificación
siguen siendo experimentales. El backtest histórico no demuestra una ventaja económica futura.
""")
