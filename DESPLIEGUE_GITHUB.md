# Acceso desde el celular o iPad

## Opción recomendada

Guarda el código en GitHub y aloja la aplicación con Streamlit Community Cloud.
El enlace HTTPS de Streamlit abre la aplicación en el navegador del teléfono o iPad.
Tu PC puede estar apagada. GitHub almacena el código y Streamlit ejecuta Python.

## Preparar GitHub

El remoto configurado localmente es
[Bot-predicciones](https://github.com/lniquensuarez-collab/Bot-predicciones).
Antes de subir cambios, revisa `git status` y `git diff`. El proyecto incluye
`app.py`, `engine/`, `requirements.txt` y `data/futbol.db`. La base contiene
historiales y puede contener la bitácora personal. Revisa su contenido antes de
publicarla y usa un repositorio privado si contiene datos privados.

`.streamlit/secrets.toml` está excluido de Git. No lo agregues al repositorio.
Comprueba con `git ls-files .streamlit/secrets.toml` que no aparezca. Si una clave
se publicó anteriormente, revócala en PropLine y genera otra.

En PowerShell, desde la carpeta del proyecto, puedes preparar los cambios de código
con los siguientes comandos. Revisa primero la rama y cualquier cambio ya preparado.

```powershell
git status
git branch --show-current
git add app.py engine tests README.md requirements.txt .github DESPLIEGUE_GITHUB.md
git diff --cached --stat
git commit -m "Preparar despliegue en Streamlit Cloud"
git push origin HEAD
```

Estos comandos dejan fuera los cambios locales de `data/futbol.db`. Si necesitas
actualizar la copia inicial de la base, revísala y respáldala antes de agregarla
expresamente. El flujo de GitHub Actions `Pruebas` ejecuta las pruebas al subir
cambios y al abrir solicitudes de cambios.

## Desplegar

1. Entra en [Streamlit Community Cloud](https://share.streamlit.io/) y conecta GitHub.
2. Autoriza el acceso al repositorio privado si corresponde.
3. Pulsa **Create app** y elige el repositorio, la rama y `app.py` como archivo principal.
4. En **Advanced settings** elige Python **3.12**. En **Secrets** pega la línea
   `PROPLINE_API_KEY = "tu_clave"` con tu clave real. Puedes copiarla desde
   `.streamlit/secrets.toml` en tu PC. Evita enviarla por chat o subirla a GitHub.
5. Pulsa **Deploy**. Abre el enlace `https://...streamlit.app` desde tus dispositivos.
6. En **Settings → Sharing**, selecciona **Only specific people can view this app**
   si deseas acceso privado. Una app pública puede consumir tu cuota de PropLine.
   Streamlit permite una app privada por espacio de trabajo según su documentación actual.

Al subir nuevos cambios a la rama desplegada, Streamlit actualiza la aplicación.
Si la instalación falla, revisa los registros de Cloud y el resultado de **Actions**.

## Datos y persistencia

SQLite usa `data/futbol.db`, incluido como punto de partida si está versionado.
Los cambios que hagas en Cloud, incluidas ingestas y apuestas en la bitácora,
pueden perderse al reiniciar o redesplegar. No se sincronizan automáticamente
con tu PC ni con GitHub. Para conservarlos entre reinicios hace falta una base
externa persistente y adaptar la capa de datos. Haz copias de seguridad de tus datos
locales antes de reemplazar la base.

## Referencias

- [Despliegue en Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Gestión de secretos](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Visibilidad de la aplicación](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
- [Persistencia de archivos](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data)
