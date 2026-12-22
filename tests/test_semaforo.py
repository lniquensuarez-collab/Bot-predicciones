import unittest
import numpy as np

from engine import resumen_mercados as rm


class SemaforoTest(unittest.TestCase):
    def setUp(self):
        self.k = "Goles|Más de 2.5"
        self.c = {self.k: {"prob": 0.7, "muestras": [0.68, 0.72]}}
        self.q = {self.k: {"cuota": 2.0, "casa": "Casa", "capturada_en": "2026-12-21T12:00:00Z"}}
        self.e = {self.k: np.array([[0.7, 1]] * 80 + [[0.7, 0]] * 20
                                   + [[0.1, 1]] * 10 + [[0.1, 0]] * 90)}

    def test_verde_requiere_validacion(self):
        opciones, _ = rm.semaforo(self.c, self.e, self.q)
        self.assertEqual(opciones[0]["Luz"], "Verde")
        opciones, _ = rm.semaforo(self.c, self.e, self.q, contexto_validado=False)
        self.assertEqual(opciones[0]["Luz"], "Amarillo")

    def test_amarillo_y_rojo_sin_forzar_recomendacion(self):
        opciones, _ = rm.semaforo(self.c, {}, self.q)
        self.assertEqual(opciones[0]["Luz"], "Amarillo")
        self.c[self.k] = {"prob": 0.25, "muestras": [0.24, 0.26]}
        opciones, _ = rm.semaforo(self.c, {}, self.q)
        self.assertEqual(opciones[0]["Luz"], "Rojo")

    def test_sin_precio_o_estimacion_no_inventa(self):
        self.assertEqual(rm.semaforo(self.c, {}, {})[0], [])
        self.c[self.k]["muestras"] = []
        self.assertEqual(rm.semaforo(self.c, {}, self.q)[0], [])


if __name__ == "__main__":
    unittest.main()
