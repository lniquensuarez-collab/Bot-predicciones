import sqlite3
import unittest

from engine import copas_domesticas as copas


class CopasDomesticasTest(unittest.TestCase):
    def test_catalogo_por_pais_y_cobertura(self):
        deportes = [
            {"key": "soccer_england_efl_cup", "title": "EFL Cup"},
            {"key": "soccer_spain_copa_del_rey", "title": "Copa del Rey"},
            {"key": "soccer_otro", "title": "Spanish Super Cup"},
            {"key": "soccer_epl", "title": "EPL"},
        ]
        self.assertEqual(copas.resolver_copa("E1", "Carabao Cup / EFL Cup", deportes),
                         "soccer_england_efl_cup")
        self.assertEqual(copas.resolver_copa("SP1", "Copa del Rey", deportes),
                         "soccer_spain_copa_del_rey")
        self.assertEqual(copas.resolver_copa("SP1", "Supercopa de España", deportes), "soccer_otro")
        self.assertIsNone(copas.resolver_copa("E0", "Community Shield", deportes))
        self.assertIsNone(copas.resolver_copa("SP1", "Copa del Rey", []))

    def test_titulo_ambiguo_no_se_resuelve(self):
        ds = [{"key": "soccer_a", "title": "Spanish Super Cup"},
              {"key": "soccer_b", "title": "Spanish Super Cup"}]
        self.assertIsNone(copas.resolver_copa("SP1", "Supercopa de España", ds))

    def test_fuentes_del_mismo_pais(self):
        self.assertEqual(set(copas.fuentes_pais("E0")), {"E0", "E1", "E2", "E3"})
        self.assertEqual(set(copas.fuentes_pais("SP1")), {"SP1", "SP2"})
        self.assertNotIn("D1", copas.fuentes_pais("SP1"))

    def test_categoria_mas_reciente(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE partidos (competicion TEXT, fecha TEXT, local TEXT, visita TEXT, goles_l INT, goles_v INT)")
        con.executemany("INSERT INTO partidos VALUES (?,?,?,?,?,?)", [
            ("E0", "2025-05-01", "Club", "A", 1, 0),
            ("E1", "2026-10-01", "B", "Club", 1, 1),
            ("D1", "2026-12-01", "Club", "C", 1, 0),
        ])
        self.assertEqual(copas.fuente_equipo(con, "Club", ["E0", "E1"]), "E1")
        self.assertIsNone(copas.fuente_equipo(con, "Desconocido", ["E0"]))
        con.close()


if __name__ == "__main__":
    unittest.main()
