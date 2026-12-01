# AutoML Harness · imagen 100 % reproducible (CPU)
FROM python:3.11.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

# torch en variante CPU (sin CUDA): imagen mucho más ligera y mismo resultado en cualquier máquina
COPY requirements.txt requirements-dev.txt ./
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-dev.txt

# Código y datasets (los datasets van dentro de la imagen: la app no descarga nada)
COPY . .

# Las pruebas corren durante el build: si el pipeline de datos se rompe, la imagen no se construye
RUN python -m pytest -q

EXPOSE 7860
CMD ["python", "app.py"]
