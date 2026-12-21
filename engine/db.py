"""Capa de persistencia SQLite (data/futbol.db)."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS partidos (
    id TEXT PRIMARY KEY, tipo TEXT NOT NULL, competicion TEXT, temporada TEXT,
    fecha TEXT NOT NULL, local TEXT NOT NULL, visita TEXT NOT NULL,
    goles_l INTEGER, goles_v INTEGER, resultado TEXT,
    tiros_l REAL, tiros_v REAL, tiros_p_l REAL, tiros_p_v REAL, corners_l REAL, corners_v REAL,
    cuota_l REAL, cuota_e REAL, cuota_v REAL,
    faltas_l REAL, faltas_v REAL, amarillas_l REAL, amarillas_v REAL, rojas_l REAL, rojas_v REAL,
    arbitro TEXT, xg_l REAL, xg_v REAL, fuente_xg TEXT, neutral INTEGER, torneo TEXT
);
CREATE INDEX IF NOT EXISTS idx_partidos_comp_fecha ON partidos(competicion, fecha);
CREATE TABLE IF NOT EXISTS elo_actual (
    equipo TEXT, competicion TEXT, rating REAL, partidos INTEGER, actualizado TEXT,
    PRIMARY KEY (equipo, competicion)
);
CREATE TABLE IF NOT EXISTS ingestas (
    id INTEGER PRIMARY KEY AUTOINCREMENT, fuente TEXT, detalle TEXT, filas INTEGER, fecha TEXT
);
CREATE TABLE IF NOT EXISTS bitacora_apuestas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha TEXT NOT NULL,
    competicion TEXT,
    partido TEXT NOT NULL,
    seleccion TEXT NOT NULL,
    casa TEXT,
    cuota REAL NOT NULL,
    prob_modelo REAL,
    stake_unidades REAL NOT NULL DEFAULT 1.0,
    estado TEXT NOT NULL DEFAULT 'Pendiente',
    creado TEXT
);
"""

COLS = ["id", "tipo", "competicion", "temporada", "fecha", "local", "visita", "goles_l", "goles_v",
        "resultado", "tiros_l", "tiros_v", "tiros_p_l", "tiros_p_v", "corners_l", "corners_v",
        "cuota_l", "cuota_e", "cuota_v", "faltas_l", "faltas_v", "amarillas_l", "amarillas_v",
        "rojas_l", "rojas_v", "arbitro", "xg_l", "xg_v", "fuente_xg", "neutral", "torneo"]

MAPA = {"fecha": "Date", "local": "HomeTeam", "visita": "AwayTeam", "goles_l": "FTHG", "goles_v": "FTAG",
        "resultado": "FTR", "tiros_l": "HS", "tiros_v": "AS", "tiros_p_l": "HST", "tiros_p_v": "AST",
        "corners_l": "HC", "corners_v": "AC", "faltas_l": "HF", "faltas_v": "AF", "amarillas_l": "HY",
        "amarillas_v": "AY", "rojas_l": "HR", "rojas_v": "AR", "temporada": "Season", "competicion": "Competicion",
        "arbitro": "Referee", "xg_l": "xGH", "xg_v": "xGA"}


def conectar(path=None):
    path = path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    _migrar(con)
    return con


def _migrar(con):
    """Bases creadas con versiones anteriores: añade las columnas que falten (sin perder datos)."""
    existentes = {r[1] for r in con.execute("PRAGMA table_info(partidos)")}
    for c in COLS:
        if c not in existentes:
            tipo_col = "TEXT" if c in ("arbitro", "fuente_xg", "torneo") else "REAL"
            con.execute(f"ALTER TABLE partidos ADD COLUMN {c} {tipo_col}")
    con.commit()


@contextmanager
def sesion(path=None):
    con = conectar(path)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _py(v):
    if v is None:
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def guardar_partidos(con, filas):
    """Upsert por id. Los datos ya guardados no se pisan con valores vacíos."""
    registros = []
    for f in filas:
        f = dict(f)
        if f.get("fuente_xg") not in ("proveedor", "understat", "usuario_observado"):
            f["xg_l"] = f["xg_v"] = None
        gl, gv = f.get("goles_l"), f.get("goles_v")
        if f.get("resultado") is None and gl is not None and gv is not None:
            f["resultado"] = "H" if gl > gv else ("D" if gl == gv else "A")
        registros.append(tuple(_py(f.get(c)) for c in COLS))
    if not registros:
        return 0
    sets = ",".join(f"{c}=COALESCE(excluded.{c}, partidos.{c})" for c in COLS if c != "id")
    con.executemany(
        f"INSERT INTO partidos ({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))}) "
        f"ON CONFLICT(id) DO UPDATE SET {sets}", registros)
    con.commit()
    return len(registros)


def registrar_ingesta(con, fuente, detalle, filas):
    con.execute("INSERT INTO ingestas (fuente, detalle, filas, fecha) VALUES (?,?,?,?)",
                (fuente, detalle, int(filas), datetime.now().isoformat(timespec="seconds")))
    con.commit()


def desmargenar_cuotas(cuotas):
    """Elimina el margen de la casa de apuestas (overround) mediante el método exponencial (Power Method),
    que corrige el sesgo favorito-longshot mejor que la normalización proporcional."""
    c = np.asarray(cuotas, dtype=float)
    unidim = c.ndim == 1
    if unidim:
        c = c[np.newaxis, :]
    out = np.full_like(c, np.nan, dtype=float)
    ok = np.all(np.isfinite(c) & (c > 1.0), axis=1)
    if np.any(ok):
        q = 1.0 / c[ok]
        log_q = np.log(q)
        k = np.ones((q.shape[0], 1), dtype=float)
        for _ in range(5):
            qk = q ** k
            f = qk.sum(axis=1, keepdims=True) - 1.0
            df = (qk * log_q).sum(axis=1, keepdims=True)
            k = np.clip(k - f / np.where(np.abs(df) > 1e-12, df, -1.0), 0.1, 5.0)
        p = q ** k
        out[ok] = p / p.sum(axis=1, keepdims=True)
    return out[0] if unidim else out


def cargar_partidos(competicion, con=None):
    """DataFrame con nombres estándar del motor (HomeTeam, FTHG, ...) de UNA liga, en orden cronológico."""
    propio = con is None
    con = con or conectar()
    df = pd.read_sql_query("SELECT * FROM partidos WHERE competicion=? AND goles_l IS NOT NULL "
                           "AND goles_v IS NOT NULL ORDER BY fecha, id", con, params=[competicion])
    if propio:
        con.close()
    if df.empty:
        return df
    cuotas = df[["cuota_l", "cuota_e", "cuota_v"]].apply(pd.to_numeric, errors="coerce").to_numpy()
    prob = desmargenar_cuotas(cuotas)
    df = df.rename(columns=MAPA)
    df[["mH", "mD", "mA"]] = prob
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ["HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR", "xGH", "xGA"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    # Las bases antiguas mezclan xG de proveedor y estimaciones sin procedencia.
    # Se conservan en SQLite, pero solo se usan los xG identificados como observados.
    observado = df["fuente_xg"].isin(["proveedor", "understat", "usuario_observado"])
    df.loc[~observado, ["xGH", "xGA"]] = np.nan
    # V14 generaba estas estadísticas para selecciones a partir del marcador.
    # No se consideran observaciones en V15, incluso en bases ya existentes.
    seleccion = df["tipo"].eq("seleccion")
    df.loc[seleccion, ["HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR", "xGH", "xGA"]] = np.nan
    # En registros internacionales antiguos la sede es desconocida. Evitar atribuir
    # localía a un equipo sin evidencia; al reimportar se conserva el indicador real.
    df.loc[seleccion & df["neutral"].isna(), "neutral"] = 1

    return df.reset_index(drop=True)


def guardar_elo(con, competicion, ratings, partidos):
    ahora = datetime.now().isoformat(timespec="seconds")
    con.executemany(
        "INSERT OR REPLACE INTO elo_actual (equipo, competicion, rating, partidos, actualizado) VALUES (?,?,?,?,?)",
        [(t, competicion, float(r), int(partidos.get(t, 0)), ahora) for t, r in ratings.items()])
    con.commit()


def total_partidos(con):
    return con.execute("SELECT COUNT(*) FROM partidos").fetchone()[0]


def resumen_por_liga(con):
    return pd.read_sql_query(
        "SELECT competicion AS Liga, COUNT(*) AS Partidos, MIN(fecha) AS Desde, MAX(fecha) AS Hasta, "
        "COUNT(xg_l) AS 'Con xG', COUNT(tiros_p_l) AS 'Con tiros a puerta', COUNT(faltas_l) AS 'Con faltas', "
        "COUNT(amarillas_l) AS 'Con tarjetas', COUNT(cuota_l) AS 'Con cuotas' "
        "FROM partidos GROUP BY competicion ORDER BY competicion", con)


# ======================= BITÁCORA / PICK TRACKER ==============================
def registrar_apuesta(con, fecha, competicion, partido, seleccion, cuota, prob_modelo=None,
                      stake_unidades=1.0, casa="Betano", estado="Pendiente"):
    ahora = datetime.now().isoformat(timespec="seconds")
    con.execute(
        """INSERT INTO bitacora_apuestas
           (fecha, competicion, partido, seleccion, casa, cuota, prob_modelo, stake_unidades, estado, creado)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (str(fecha), str(competicion or ""), str(partido), str(seleccion), str(casa or ""),
         float(cuota), _py(prob_modelo), float(stake_unidades), str(estado), ahora),
    )
    con.commit()


def listar_apuestas(con):
    return pd.read_sql_query(
        """SELECT id AS ID, fecha AS Fecha, competicion AS Competición, partido AS Partido,
                  seleccion AS Selección, casa AS Casa, cuota AS Cuota,
                  prob_modelo AS 'Prob. Modelo %', stake_unidades AS 'Stake (u)', estado AS Estado
           FROM bitacora_apuestas ORDER BY id DESC""",
        con,
    )


def actualizar_estado_apuesta(con, id_apuesta, nuevo_estado):
    con.execute("UPDATE bitacora_apuestas SET estado=? WHERE id=?", (str(nuevo_estado), int(id_apuesta)))
    con.commit()


def eliminar_apuesta(con, id_apuesta):
    con.execute("DELETE FROM bitacora_apuestas WHERE id=?", (int(id_apuesta),))
    con.commit()


def resumen_bitacora(con):
    df = listar_apuestas(con)
    if df.empty:
        return {
            "total": 0, "resueltas": 0, "ganadas": 0, "perdidas": 0, "nulas": 0,
            "acierto_pct": 0.0, "unidades_apostadas": 0.0, "ganancia_neta_u": 0.0,
            "roi_pct": 0.0, "curva": [0.0],
        }
    res = df[df["Estado"].isin(["Ganada", "Perdida", "Nula"])].iloc[::-1].copy()
    if res.empty:
        return {
            "total": int(len(df)), "resueltas": 0, "ganadas": 0, "perdidas": 0, "nulas": 0,
            "acierto_pct": 0.0, "unidades_apostadas": 0.0, "ganancia_neta_u": 0.0,
            "roi_pct": 0.0, "curva": [0.0],
        }
    gan = int((res["Estado"] == "Ganada").sum())
    per = int((res["Estado"] == "Perdida").sum())
    nul = int((res["Estado"] == "Nula").sum())
    pl = np.where(
        res["Estado"] == "Ganada",
        res["Stake (u)"] * (res["Cuota"] - 1.0),
        np.where(res["Estado"] == "Perdida", -res["Stake (u)"], 0.0),
    )
    u_tot = float(res["Stake (u)"].sum())
    neta = float(pl.sum())
    roi = (neta / u_tot * 100.0) if u_tot > 0 else 0.0
    curva = [0.0] + [round(float(x), 2) for x in np.cumsum(pl)]
    return {
        "total": int(len(df)),
        "resueltas": int(len(res)),
        "ganadas": gan,
        "perdidas": per,
        "nulas": nul,
        "acierto_pct": round(gan / max(gan + per, 1) * 100.0, 1),
        "unidades_apostadas": round(u_tot, 2),
        "ganancia_neta_u": round(neta, 2),
        "roi_pct": round(roi, 2),
        "curva": curva,
    }
