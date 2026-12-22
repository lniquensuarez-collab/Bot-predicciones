import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch, Mock

from engine import cuotas_automaticas as ca
from engine import resumen_mercados as rm


class CuotasAutomaticasTest(unittest.TestCase):
    def setUp(self):
        self.ahora = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
        self.evento = {
            "home_team": "Manchester United", "away_team": "Manchester City",
            "commence_time": "2026-12-21T18:00:00Z",
            "bookmakers": [{"key": "betano", "title": "Betano", "markets": [
                {"key": "h2h", "last_update": "2026-12-21T11:55:00Z",
                 "outcomes": [{"name": "Manchester United", "price": 150},
                              {"name": "Draw", "price": 250},
                              {"name": "Manchester City", "price": -125}]},
                {"key": "total_corners", "last_update": "2026-12-21T11:55:00Z",
                 "outcomes": [{"name": "Over", "point": 9.5, "price": -110}]},
                {"key": "total_cards", "last_update": "2026-12-21T11:55:00Z",
                 "outcomes": [{"name": "Over", "point": 4.5, "price": -110}]},
            ]}]
        }

    def extraer(self, eventos):
        return ca.extraer_cuotas(eventos, "Man United", "Man City",
                                 self.ahora.date(), self.ahora, "betano")

    def test_calendario_y_equivalencias(self):
        self.assertEqual(ca.equipo_historico("Sporting CP", ["Sp Lisbon", "Benfica"]), "Sp Lisbon")
        self.assertEqual(ca.equipo_historico("SC Braga", ["Sp Braga"]), "Sp Braga")
        self.assertEqual(ca.equipo_historico("Estoril Praia", ["Estoril"]), "Estoril")
        self.assertIsNone(ca.equipo_historico("Braga", ["Braga", "SC Braga"]))
        self.assertEqual(len(ca.partidos_fecha([self.evento], self.ahora.date(), self.ahora)), 1)
        self.assertEqual(ca.partidos_fecha([self.evento], (self.ahora + timedelta(days=1)).date(), self.ahora), [])
        self.assertEqual(ca.fechas_disponibles([self.evento], self.ahora), [self.ahora.date()])
        self.evento["live"] = True
        self.assertEqual(ca.partidos_fecha([self.evento], self.ahora.date(), self.ahora), [])

    def test_mercados_y_conversion(self):
        filas, aviso = self.extraer([self.evento])
        self.assertIsNone(aviso)
        validas, errores = rm.validar_cotizaciones(
            filas, "Man United", "Man City", self.ahora.date(), self.ahora)
        self.assertFalse(errores)
        self.assertEqual(validas["Resultado|Local"]["cuota"], 2.5)
        self.assertAlmostEqual(validas["Resultado|Visita"]["cuota"], 1.8)
        self.assertIn("Córners|Más de 9.5", validas)
        self.assertFalse(any("Amarillas" in k for k in validas))

    def test_eventos_ambiguos_iniciados_y_casas(self):
        self.assertFalse(self.extraer([self.evento, self.evento])[0])
        self.evento["commence_time"] = "2026-12-21T11:00:00Z"
        self.assertFalse(self.extraer([self.evento])[0])
        self.evento["commence_time"] = "2026-12-21T18:00:00Z"
        self.assertFalse(ca.extraer_cuotas([self.evento], "Man United", "Man City",
                          self.ahora.date(), self.ahora, "pinnacle")[0])

    def test_antiguedad_y_mercados_parciales(self):
        m = self.evento["bookmakers"][0]["markets"]
        m[0]["last_update"] = (self.ahora - timedelta(hours=2)).isoformat()
        m[1]["period"] = "1st_half"
        filas, _ = self.extraer([self.evento])
        validas, avisos = rm.validar_cotizaciones(
            filas, "Man United", "Man City", self.ahora.date(), self.ahora)
        self.assertFalse(validas)
        self.assertTrue(avisos)

    def test_mercados_y_precios_invalidos(self):
        self.assertIsNone(ca._decimal({"price": 0}))
        self.assertIsNone(ca._decimal({"price": float("nan")}))
        self.assertEqual(ca._clave("both_teams_to_score", {"name": "Yes"}, "A", "B"),
                         "Ambos marcan|Sí")
        self.assertEqual(ca._clave("spreads", {"name": "A", "point": -1.5}, "A", "B"),
                         "Hándicap|Local -1.5")

    @patch("engine.cuotas_automaticas.requests.get")
    def test_consulta_y_errores_sin_clave(self, get):
        get.return_value = Mock(status_code=429)
        datos, error = ca.consultar("soccer_epl", "secreto")
        self.assertFalse(datos)
        self.assertNotIn("secreto", error)
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "secreto")
        self.assertNotIn("secreto", get.call_args.args[0])
        self.assertIsNotNone(ca.consultar("../bad", "secreto")[1])


if __name__ == "__main__":
    unittest.main()
