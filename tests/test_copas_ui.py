import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from engine import db, cuotas_automaticas as cuotas
from tests import test_app_smoke as smoke
from tests.test_engine import sinteticos


class CopaUITest(unittest.TestCase):
    def test_cruce_nacional_con_historiales_distintos(self):
        smoke.preparar_db()
        with db.sesion(Path(smoke.TMP.name) / "smoke.db") as con:
            db.guardar_partidos(con, sinteticos("E1", 450, 8))
        evento = {
            "home_team": "E0_Eq0", "away_team": "E1_Eq1",
            "commence_time": (datetime.now().astimezone() + timedelta(hours=1)).isoformat(),
            "bookmakers": [],
        }
        deportes = [{"key": "soccer_england_efl_cup", "title": "EFL Cup"}]
        with patch.dict(os.environ, {"PROPLINE_API_KEY": "test"}), \
             patch.object(smoke.FakeSt, "text_input", lambda self, label, value="", **kw: value, create=True), \
             patch.object(smoke.FakeSt, "date_input", lambda self, label, value=None, **kw:
                          (datetime.now().astimezone() + timedelta(hours=1)).date()),              patch.object(cuotas, "consultar_deportes", return_value=(deportes, None)), \
             patch.object(cuotas, "consultar", return_value=([evento], None)) as consultar:
            _, texto = smoke.correr({"Copa o supercopa nacional": True})
        self.assertEqual(consultar.call_args.args[0], "soccer_england_efl_cup")
        self.assertIn("E0_Eq0 vs E1_Eq1", texto)
        self.assertIn("Partido entre ligas", texto)


if __name__ == "__main__":
    unittest.main()
