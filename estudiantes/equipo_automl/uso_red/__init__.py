"""Uso de la red ya entrenada: paquete del modelo y motor de predicción.

* :mod:`uso_red.paquete` arma la **ficha** del modelo (qué datos pide, qué rangos vio en Train,
  qué tan bien le fue en Test) y exporta un ``.zip`` con ``modelo.pt`` + ``ficha.json``.
* :mod:`uso_red.predictor` carga ese paquete (o el modelo de la sesión) y responde predicciones
  con avisos de fiabilidad. No usa el LLM: el LLM lo llama como herramienta desde su propia rama.
"""

from uso_red import biblioteca
from uso_red.paquete import construir_ficha, exportar
from uso_red.predictor import Aviso, Comparacion, Prediccion, Predictor

__all__ = ["Aviso", "Comparacion", "Prediccion", "Predictor", "biblioteca", "construir_ficha", "exportar"]
