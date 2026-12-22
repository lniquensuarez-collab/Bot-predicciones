# Ultimate AI V15

[Acceso desde celular o iPad con GitHub y Streamlit Cloud](DESPLIEGUE_GITHUB.md)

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
local razonable para luz verde. Si no hay verdes, el semáforo muestra una opción amarilla
para revisar o una roja para evitar, siempre que exista una cuota reciente y un modelo compatible.
Los umbrales son heurísticos y el análisis de muchos
mercados aumenta el riesgo de seleccionar resultados debidos al azar. Los cruces entre ligas y
los escenarios manuales quedan sin recomendaciones respaldadas.

## Copas y supercopas nacionales

En **Predicción**, selecciona la liga del país y activa **Copa o supercopa nacional**.
Elige la competición y la fecha. PropLine se consulta con el identificador de esa copa.
Cuando el proveedor no la incluye, puedes activar el análisis sin cuotas y seleccionar
los equipos manualmente. Las supercopas pueden carecer de cobertura.

Para cruces entre divisiones se utilizan los historiales disponibles de cada categoría.
El botón de historiales auxiliares permite descargar categorías inferiores compatibles
con Football Data. La fuerza relativa se ajusta como supuesto en puntos Elo. Las
estimaciones usan datos de liga y carecen de validación específica de copa.

## Cuotas automáticas del resumen

La aplicación consulta [PropLine](https://prop-line.com/docs) al pulsar **CALCULAR PARTIDO**.
La aplicación lee primero PROPLINE_API_KEY y después .streamlit/secrets.toml. Este archivo local está excluido de Git.

La fuente requiere una clave gratuita. El proveedor anuncia 1.000 peticiones diarias en su plan
gratuito, sujeto a cambios. Crea la clave en [PropLine](https://prop-line.com/) y configúrala en
`.streamlit/secrets.toml`, en **Cuotas automáticas y filtros** para la sesión, o mediante
`PROPLINE_API_KEY` antes de iniciar Streamlit. No se requiere introducir cuotas ni subir archivos.

Selecciona la fecha y luego el partido listado por PropLine. Si un nombre no coincide con el historial, la aplicación solicita vincular ese equipo. Cuando no hay encuentros para la fecha, muestra las fechas disponibles. El apartado de auditoría explica los descartes.

Se consulta una vez por competición y se reutiliza la respuesta durante 120 segundos. El precio se
convierte de formato americano a decimal. Se exige coincidencia de equipos, orden y fecha local,
partido aún no iniciado, casa admitida y hora de actualización reciente. Por defecto se consultan varias casas deportivas conocidas. Puedes restringir las casas admitidas con
sus identificadores. En la consulta verificada de Premier League no apareció Betano. La disponibilidad de una casa o mercado depende del país y de la cobertura del
proveedor. El precio mostrado puede cambiar y no confirma que puedas apostar desde tu cuenta.

Se admiten mercados compatibles de resultado, goles, ambos marcan, doble oportunidad, hándicap
de medio gol, córners, tiros a puerta y faltas cuando existen datos suficientes. Los totales de
tarjetas del proveedor no se equiparan automáticamente a amarillas, pues sus reglas pueden
incluir rojas. Algunas competiciones, entre ellas Liga 1 Perú, pueden carecer de cobertura.
Los cruces entre ligas y los escenarios manuales siguen sin recomendaciones respaldadas.

Los filtros por defecto aceptan cuotas de 1.30 a 3.50 con antigüedad máxima de 30 minutos y
EV prudente de al menos 3% para luz verde. Son configurables y heurísticos.
La luz amarilla indica una opción sin suficiente respaldo y la roja indica evitarla.
Sin cuotas recientes o estimaciones compatibles no se muestra una opción.
La integración requiere una clave real para comprobar las cuotas en vivo. Los datos históricos
del backtest no se consideran ofertas actuales.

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
