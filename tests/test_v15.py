"""Pruebas de integridad y matemáticas de V15, sin red."""
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

from engine import backtest as bt, data_bot, db, models as md
from engine.features import construir_features


class IntegridadV15(unittest.TestCase):
    def test_selecciones_solo_observaciones(self):
        entrada = pd.DataFrame({
            "date": ["2025-01-01", "2025-01-02"],
            "home_team": ["A", "B"], "away_team": ["B", "A"],
            "home_score": [4, 0], "away_score": [0, 1],
            "neutral": [True, False], "tournament": ["Friendly", "Friendly"],
        })
        filas = data_bot._filas_fifa_csv(entrada)
        self.assertEqual([f["neutral"] for f in filas], [1, 0])
        for f in filas:
            self.assertNotIn("xg_l", f)
            self.assertNotIn("corners_l", f)
            self.assertNotIn("tiros_p_l", f)

    def test_legacy_no_se_usa_como_xg_observado(self):
        with tempfile.TemporaryDirectory() as tmp:
            with closing(db.conectar(Path(tmp) / "test.db")) as con:
                db.guardar_partidos(con, [{
                    "id": "a", "tipo": "club", "competicion": "T",
                    "fecha": "2025-01-01", "local": "A", "visita": "B",
                    "goles_l": 2, "goles_v": 1, "xg_l": 9, "xg_v": 8,
                }])
                # Simula una base anterior con xG sin procedencia.
                con.execute("UPDATE partidos SET xg_l=9, xg_v=8 WHERE id='a'")
                con.commit()
                self.assertTrue(db.cargar_partidos("T", con)["xGH"].isna().all())

    def test_mismo_dia_sin_resultados_del_dia(self):
        df = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "HomeTeam": ["A", "A", "A"], "AwayTeam": ["B", "C", "D"],
            "FTHG": [1, 2, 1], "FTAG": [0, 0, 0], "FTR": ["H", "H", "H"],
        })
        original, _ = construir_features(df)
        cambiado = df.copy()
        cambiado.loc[0, ["FTHG", "FTAG", "FTR"]] = [0, 4, "A"]
        nuevo, _ = construir_features(cambiado)
        pd.testing.assert_frame_equal(original.iloc[:2], nuevo.iloc[:2])
        self.assertNotEqual(original["elo_diff"].iloc[2], nuevo["elo_diff"].iloc[2])

    def test_gradiente_con_sedes_neutrales(self):
        df = pd.DataFrame({
            "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
            "HomeTeam": ["A", "B", "C"], "AwayTeam": ["B", "C", "A"],
            "FTHG": [0, 1, 2], "FTAG": [0, 0, 1], "neutral": [1, 0, 1],
        })
        fun, p, _, _ = md.preparar_dc(df, pd.Timestamp("2025-01-04"), 365)
        p += np.random.default_rng(8).normal(0, .02, len(p))
        error = check_grad(lambda x: fun(x)[0], lambda x: fun(x)[1], p)
        self.assertLess(error, 1e-4)

    def test_matriz_coherente(self):
        M = md.matriz(1.7, 1.1, -0.08)
        objetivo = np.array([.55, .27, .18])
        ajustada = md.reconciliar_matriz(M, objetivo)
        np.testing.assert_allclose(md.probs_1x2(ajustada), objetivo)
        self.assertAlmostEqual(ajustada.sum(), 1)
        goles = md.mercados_goles(ajustada)
        self.assertAlmostEqual(goles["Over 2.5"] + goles["Under 2.5"], 1)
        self.assertAlmostEqual(goles["Ambos marcan (BTTS)"] + goles["No BTTS"], 1)

    def test_marcadores_extremos_validos(self):
        for lam, mu, rho in [(4.5, 4.5, .3), (4, 3, -.3), (1.2, 1.1, -.1)]:
            M = md.matriz(lam, mu, rho)
            self.assertTrue(np.isfinite(M).all())
            self.assertTrue((M >= 0).all())
            self.assertAlmostEqual(M.sum(), 1)

    def test_calibracion_solo_ajusta_con_tramo_inicial(self):
        P = np.tile([.65, .20, .15], (200, 1))
        y = np.random.default_rng(2).choice(3, size=200, p=[.5, .3, .2])
        original = bt.evaluar_calibracion_temporal(P, y)
        cambiado = y.copy()
        cambiado[original["n_ajuste"]:] = 2
        nuevo = bt.evaluar_calibracion_temporal(P, cambiado)
        self.assertAlmostEqual(original["temperatura"], nuevo["temperatura"])
        np.testing.assert_allclose(bt.aplicar_temperatura(P, 1).sum(axis=1), 1)

    def test_liquidacion_cuarto_asiatico(self):
        M = np.array([[.2, .3], [.5, 0]])
        idx = np.arange(2)
        diff = np.subtract.outer(idx, idx)
        r = md.detalle_liquidacion_asiatica(M, diff, -.25)
        self.assertAlmostEqual(r["Ganancia completa %"], 50)
        self.assertAlmostEqual(r["Media pérdida %"], 20)
        self.assertAlmostEqual(r["Pérdida completa %"], 30)
        self.assertAlmostEqual(r["Cuota justa"], 1.8)


if __name__ == "__main__":
    unittest.main()
