# Ultimate AI V15

Aplicación experimental de análisis probabilístico de fútbol con Streamlit, SQLite y fuentes públicas. Las probabilidades son estimaciones. La rentabilidad con dinero real no está demostrada.

## Inicio

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

La primera ejecución intenta descargar historiales de clubes. En la pestaña Datos se pueden actualizar las ligas y descargar las selecciones. La aplicación necesita conexión para esas descargas.

## Cambios de V15

- Se dejan de fabricar xG, tiros, córners y tarjetas de selecciones a partir del resultado.
- Los xG antiguos sin procedencia identificada se ignoran al cargar. Se conservan en SQLite.
- Dixon-Coles se ajusta con goles observados. El xG observado puede participar en las variables históricas del clasificador.
- El historial internacional conserva la neutralidad. Los registros antiguos de sede desconocida se tratan como neutrales hasta reimportarlos.
- Las variables de un partido se calculan antes de incorporar cualquier resultado del mismo día.
- Las consultas históricas utilizan datos anteriores al día elegido. Las futuras se limitan al día actual.
- Los mercados de goles y resultados comparten una matriz ajustada a las probabilidades 1X2 del conjunto.
- Los ajustes internacionales manuales son escenarios opcionales. La prórroga supone tasas proporcionales y penales 50/50.
- Se desactivan el pago anticipado estimado, los importes automáticos de apuesta y la búsqueda de combinadas con cuota objetivo.
- Los percentiles de simulación expresan sensibilidad a perturbaciones elegidas. No son intervalos de confianza validados.

## Bases anteriores

Haz una copia de seguridad de `data/futbol.db` antes de actualizar. La migración añade columnas sin borrar registros. Para recuperar xG observado y sedes internacionales, vuelve a descargar los historiales desde Datos. La cobertura depende de la fuente y temporada. Los xG sin procedencia seguirán ignorándose.

Los datos de selecciones proceden de [international_results](https://github.com/martj42/international_results). Para clubes se utilizan [Football Data](https://football-data.co.uk/notes.txt), Understat cuando está disponible y calendarios/estadísticas públicas de ESPN para ciertas competiciones. La disponibilidad puede cambiar. Las estadísticas secundarias de clubes siguen siendo experimentales.

## Validación

El resumen de mercados individuales compara resultados, goles, ambos marcan, equipos que anotan,
hándicaps de medio gol y conteos disponibles de córners, tiros, amarillas y faltas. No construye
combinadas en ese apartado. Reserva aproximadamente los últimos 180 partidos de cada competición
para evaluar modelos entrenados con el tramo anterior. Exige al menos 80 observaciones por
mercado, 20 con probabilidades próximas, mejora Brier frente a la frecuencia base y calibración
local razonable. Puede mostrar cero opciones. Los umbrales son heurísticos y el análisis de muchos
mercados aumenta el riesgo de seleccionar resultados debidos al azar. Los cruces entre ligas y
los escenarios manuales quedan sin recomendaciones respaldadas.

## Cuotas del resumen

Abre **Cuotas disponibles para el resumen** antes de calcular el partido. Introduce la cuota
decimal, la casa y la hora local en que la viste, y confirma que estaba disponible antes del
partido. También puedes incluir las cuotas 1X2 del panel superior o importar la plantilla CSV.
En el CSV, conserva el identificador exacto de mercado y completa `cuota`, `casa`,
`capturada_en` con zona horaria y `disponible=si`. La fecha y los equipos deben coincidir.

Por defecto se aceptan cuotas de 1.30 a 3.50 con antigüedad máxima de 30 minutos y EV prudente
de al menos 3%. Estos límites son configurables. El EV prudente utiliza una reducción heurística
por sensibilidad y calibración histórica. Puede no haber recomendaciones. La aplicación no
consulta ni verifica automáticamente la disponibilidad en una casa. Comprueba el precio y las
reglas del mercado directamente antes de utilizarlo. Las cuotas históricas del backtest no se
consideran ofertas actuales.

```powershell
python -m tests.test_engine
python -m tests.test_app_smoke
python -m unittest tests.test_v15
```

Las pruebas funcionan sin red con datos sintéticos. El backtest de la aplicación compara modelos por bloques temporales mediante Log Loss, Brier y calibración. Las cuotas históricas pueden ser de cierre y no representar precios disponibles al momento de decisión. El ROI simulado no garantiza resultados futuros. Evalúa predicciones registradas antes de los partidos con cuotas y horas reales antes de extraer conclusiones económicas.

## Organización

- `app.py` contiene la interfaz.
- `engine/data_bot.py` y `engine/db.py` gestionan fuentes y persistencia.
- `engine/features.py` y `engine/elo_system.py` construyen el estado histórico.
- `engine/models.py` contiene los modelos y los mercados.
- `engine/backtest.py` contiene la evaluación temporal.
