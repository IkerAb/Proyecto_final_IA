# Prueba de punta a punta: nivel de obesidad por hábitos (UCI 544)

Fecha: 2026-12-08 · Rama: `arreglo/preguntas-a-la-red` · LLM: Qwen 2.5 7B local (Ollama).

El ZIP de UCI se cargó tal como se descarga y se recorrió todo el flujo de la app con sus
mismas funciones: carga, revisión del asistente, chat, partición 80/10/10, consejo de
entrenamiento, Auto-Train, evaluación en Test y uso de la red.

| Paso | Resultado |
|---|---|
| Carga del ZIP | Qwen dedujo la receta de lectura: 2,111 filas × 17 columnas, 47 s |
| Revisión | Quitó 24 filas duplicadas; propuso recortar extremos (percentiles 1–99 de Train) |
| Chat | Ante la duda de si peso y altura son fuga (el nivel sale del IMC), propuso excluirlas |
| Partición | 1,669 / 209 / 209, estratificada; 28 entradas tras one-hot |
| Consejo de Qwen | 73.7 % de exactitud en Test |
| Auto-Train (halving) | **75.6 %** en Test, top-3 94.3 %, 14 redes en 6.3 s |
| Línea base (clase más común) | 16.7 % |
| Con peso y altura (fuga) | 95.7 %: solo reaprende la fórmula del IMC |

![Exactitud en Test](2026-12-08-obesidad-exactitud.png)

![Barrido de días de ejercicio](2026-12-08-obesidad-barrido-ejercicio.png)

Hallazgos para corregir: las preguntas en español leyeron «comida alta en calorías» como
alcohol y no convirtieron «no hago ejercicio» en 0 días; la revisión no detecta fugas que se
forman con dos columnas (IMC = peso ÷ altura²); el chat a veces se contradice.
