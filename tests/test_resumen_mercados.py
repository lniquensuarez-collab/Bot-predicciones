import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from engine import models as md, resumen_mercados as rm


class ResumenMercados(unittest.TestCase):
    @staticmethod
    def precios(claves, cuota=1.65):
        return {k: {"cuota": cuota, "casa": "Prueba", "capturada_en": "2026-01-01T12:00:00Z"} for k in claves}

    def test_sin_evidencia_no_recomienda(self):
        candidatos = {"Goles|Más de 1.5": {"prob": .9, "muestras": [.9] * 50}}
        self.assertEqual(rm.seleccionar(candidatos, {}), [])

    def test_cantidad_variable_y_sin_rellenar(self):
        p = np.repeat([.6, .8], 100)
        y = np.r_[np.ones(60), np.zeros(40), np.ones(80), np.zeros(20)]
        historia = np.column_stack([p, y])
        claves = ["Goles|Más de 2.5", "Amarillas|Más de 3.5", "Córners|Menos de 9.5"]
        candidatos = {k: {"prob": .8, "muestras": [.78, .82]} for k in claves}
        for n in (1, 2, 3):
            evidencia = {k: historia for k in claves[:n]}
            self.assertEqual(len(rm.seleccionar(candidatos, evidencia, cuotas=self.precios(claves))), n)
        self.assertEqual(rm.seleccionar(candidatos, {claves[0]: historia[:10]}), [])

    def test_mercados_de_marcador(self):
        M = md.matriz(1.5, 1.1, -.08)
        p = rm.probabilidades_marcador(M)
        self.assertAlmostEqual(p["Ambos marcan|Sí"] + p["Ambos marcan|No"], 1)
        self.assertAlmostEqual(p["Equipo|Solo anota local"] + p["Equipo|Solo anota visita"]
                               + p["Ambos marcan|Sí"] + M[0, 0], 1)
        self.assertAlmostEqual(p["Hándicap|Local -1.5"], np.tril(M, -2).sum())

    def test_no_duplica_mercados_casi_identicos(self):
        M = md.matriz(1.5, 1.1, -.08)
        p = np.repeat([.6, .8], 100)
        y = np.r_[np.ones(60), np.zeros(40), np.ones(80), np.zeros(20)]
        claves = ["Resultado|Local", "Hándicap|Local +0.5"]
        candidatos = {k: {"prob": .8, "muestras": [.8] * 20} for k in claves}
        # Usa dos familias distintas con máscaras muy parecidas.
        claves = ["Resultado|Local", "Doble oportunidad|1X"]
        concentrada = np.zeros_like(M)
        concentrada[1, 0], concentrada[0, 0], concentrada[0, 1] = .79, .01, .20
        candidatos = {k: {"prob": .8, "muestras": [.8] * 20} for k in claves}
        evidencia = {k: np.column_stack([p, y]) for k in claves}
        self.assertEqual(len(rm.seleccionar(candidatos, evidencia, M=concentrada,
                                            cuotas=self.precios(claves))), 1)

    def test_cuotas_sin_respaldo_o_sin_valor(self):
        clave = "Goles|Más de 2.5"
        p = np.repeat([.6, .8], 100)
        y = np.r_[np.ones(60), np.zeros(40), np.ones(80), np.zeros(20)]
        candidatos = {clave: {"prob": .8, "muestras": [.78, .82]}}
        evidencia = {clave: np.column_stack([p, y])}
        self.assertEqual(rm.seleccionar(candidatos, evidencia), [])
        self.assertEqual(rm.seleccionar(candidatos, evidencia, cuotas=self.precios([clave], 1.10)), [])
        self.assertEqual(rm.seleccionar(candidatos, evidencia, cuotas=self.precios([clave], 1.30)), [])
        self.assertEqual(len(rm.seleccionar(candidatos, evidencia, cuotas=self.precios([clave]))), 1)

    def test_validacion_cuotas_partido_hora_y_disponibilidad(self):
        ahora = datetime(2026, 12, 22, 12, tzinfo=timezone.utc)
        base = {"local": "A", "visita": "B", "fecha_partido": "2026-12-23",
                "mercado": "Goles|Más de 2.5", "cuota": 1.85, "casa": "Casa",
                "capturada_en": (ahora - timedelta(minutes=5)).isoformat(), "disponible": "si"}
        variantes = [base, dict(base, local="C"), dict(base, disponible="no"),
                     dict(base, cuota=0), dict(base, capturada_en=(ahora - timedelta(hours=2)).isoformat()),
                     dict(base, capturada_en="2026-12-22T12:00:00")]
        validas, avisos = rm.validar_cotizaciones(variantes, "A", "B", datetime(2026, 12, 23).date(), ahora)
        self.assertEqual(len(validas), 1)
        self.assertEqual(len(avisos), 5)


if __name__ == "__main__":
    unittest.main()
