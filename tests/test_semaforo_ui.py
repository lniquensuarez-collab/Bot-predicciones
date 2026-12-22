import os
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from engine import cuotas_automaticas as cuotas
from tests import test_app_smoke as smoke


class SemaforoUITest(unittest.TestCase):
    def test_muestra_una_luz_sin_validacion_historica(self):
        smoke.preparar_db()
        ahora = datetime.now().astimezone()
        inicio = ahora + timedelta(hours=1)
        evento = {
            "home_team": "E0_Eq0", "away_team": "E0_Eq1", "commence_time": inicio.isoformat(),
            "bookmakers": [{"key": "betano", "title": "Betano", "markets": [
                {"key": "h2h", "last_update": ahora.isoformat(), "outcomes": [
                    {"name": "E0_Eq0", "price": 100}, {"name": "Draw", "price": 250},
                    {"name": "E0_Eq1", "price": 200}]}]}],
        }
        with patch.dict(os.environ, {"PROPLINE_API_KEY": "test"}), \
             patch.object(smoke.FakeSt, "date_input", lambda self, label, value=None, **kw: inicio.date()), \
             patch.object(cuotas, "consultar", return_value=([evento], None)):
            _, texto = smoke.correr({})
        self.assertTrue(any(x in texto for x in ("Amarillo ·", "Rojo ·", "Verde ·")), texto[-1000:])
        self.assertIn("Prob. modelo", texto)


if __name__ == "__main__":
    unittest.main()
