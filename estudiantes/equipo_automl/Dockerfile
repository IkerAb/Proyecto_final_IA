# AutoML Harness · imagen 100 % reproducible (CPU)
FROM python:3.11.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_TEMP_DIR=/tmp/gradio \
    INTAKE_LLM_PROVIDER=mock

WORKDIR /app

# torch en variante CPU (sin CUDA): imagen mucho más ligera y mismo resultado en cualquier máquina
COPY requirements.txt requirements-dev.txt ./
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-dev.txt

# Código y datasets (los datasets van dentro de la imagen: la app no descarga nada)
COPY . .

# Las pruebas corren durante el build: si el pipeline de datos se rompe, la imagen no se construye
RUN python -m pytest -q && rm -rf .pytest_cache checkpoints/*.pt checkpoints/biblioteca /tmp/gradio /tmp/automl_*

# La app no corre como root. UID 1000 coincide con el usuario típico de Linux, así los volúmenes
# montados (checkpoints/ y resultados/) y /tmp/gradio siguen siendo escribibles desde el host/UI.
RUN useradd --create-home --uid 1000 automl \
 && mkdir -p /tmp/gradio /app/checkpoints/biblioteca \
 && chown -R automl:automl /app/checkpoints /app/resultados /tmp/gradio
USER automl

EXPOSE 7860
# Docker marca el contenedor como "unhealthy" si la interfaz deja de responder
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1
CMD ["python", "app.py"]
