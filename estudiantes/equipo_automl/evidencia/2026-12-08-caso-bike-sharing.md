# Prueba de punta a punta: demanda de bicis compartidas (UCI 275)

Fecha: 2026-12-08 · Rama: `arreglo/preguntas-a-la-red` · LLM: Qwen 2.5 7B local (Ollama).

Regresión sobre `hour.csv` (17,379 horas, objetivo `cnt`), cargado desde el ZIP de UCI.

| Paso | Resultado |
|---|---|
| Carga del ZIP | Qwen eligió `hour.csv` entre los archivos del ZIP |
| Revisión | Descartó `instant` (ID), marcó la fuga de `registered` (97 %) y preguntó por `windspeed = 0` |
| Chat | Quitó `casual`, la otra mitad de la fuga (`cnt = casual + registered`) |
| Consejo de Qwen | R² 0.75, RMSE 91 bicis/hora |
| Auto-Train (halving) | **R² 0.94, RMSE 45, MAE 32** en Test, 15 redes en 17 s |
| Línea base (predecir la media) | RMSE 181 |
| Con la fuga | R² 0.998: trampa |
| Uso de la red | Picos a las 8 h y a las 17–18 h; la lluvia resta unas 140 bicis por hora |

Hallazgos para corregir: el importador web corta en 5,000 filas sin avisar; la revisión no
detecta fugas formadas por suma de columnas; el «rango probable» es una banda fija que puede
quedar negativa.
