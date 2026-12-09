# Bitácora

Una fila por entrada. La evidencia es un link (https://…) o un archivo de esta carpeta.
No hay caras ni datos personales: el repo es público.

El proyecto se desarrolló en el repositorio del equipo,
[IkerAb/Proyecto_final_IA](https://github.com/IkerAb/Proyecto_final_IA), con una rama y un pull
request por pieza. Las filas que apuntan a un pull request son el historial de GitHub de ese
trabajo; las demás son pruebas y experimentos que no dejan commits.

| fecha | login | qué hice | evidencia |
|---|---|---|---|
| 2026-11-30 | IkerAb | Setup del proyecto: pipeline de datos 80/10/10, interfaz Gradio y Docker (PR #1, aceptado) | https://github.com/IkerAb/Proyecto_final_IA/pull/1 |
| 2026-12-01 | ptMocte | Motor PyTorch: entrenamiento con early stopping, predicción y checkpoints (PR #2, aceptado) | https://github.com/IkerAb/Proyecto_final_IA/pull/2 |
| 2026-12-01 | IkerAb | Integrar el motor PyTorch en main (PR #3, aceptado) | https://github.com/IkerAb/Proyecto_final_IA/pull/3 |
| 2026-12-01 | IkerAb | Mejoras de entrenamiento, búsqueda AutoML, métricas, UI, Docker y CI (PR #4, aceptado) | https://github.com/IkerAb/Proyecto_final_IA/pull/4 |
| 2026-12-01 | reginacortes | Limpieza robusta de datos, pesos de clase y partición estratificada (PR #5, aceptado) | https://github.com/IkerAb/Proyecto_final_IA/pull/5 |
| 2026-12-02 | IkerAb | Integrar las mejoras de data_manager en main (PR #6, aceptado) | https://github.com/IkerAb/Proyecto_final_IA/pull/6 |
| 2026-12-02 | IkerAb | Unificar pesos de clase y avisos; regenerar benchmarks (PR #7) | https://github.com/IkerAb/Proyecto_final_IA/pull/7 |
| 2026-12-02 | IkerAb | Benchmarks de Iris, Wine y MNIST con 3 semillas: media y desviación en Test | resultados/benchmarks.md |
| 2026-12-03 | ptMocte | Intake con LLM: revisar todos los archivos subidos con Qwen local o reglas (PR #8) | https://github.com/IkerAb/Proyecto_final_IA/pull/8 |
| 2026-12-03 | ptMocte | Experimentos de sondeo con datasets nuevos y A/B de pesos de clase | resultados/probes.md |
| 2026-12-03 | ptMocte | Estudio de viabilidad de Auto-Train y matriz de balance de clases | resultados/viabilidad_automl.md |
| 2026-12-03 | IkerAb | Asistente de datos con Qwen (fases 1 y 2) y arreglos del intake (PR #9) | https://github.com/IkerAb/Proyecto_final_IA/pull/9 |
| 2026-12-04 | IkerAb | Usar la red entrenada: paquete del modelo, predicción y «¿qué pasaría si?» (PR #10) | https://github.com/IkerAb/Proyecto_final_IA/pull/10 |
| 2026-12-04 | ptMocte | Benchmark de Auto-Train (Successive Halving) contra búsqueda aleatoria en 4 datasets | resultados/benchmark_automl.md |
| 2026-12-07 | reginacortes | Asesor de configuración de entrenamiento con Qwen (PR #11) | https://github.com/IkerAb/Proyecto_final_IA/pull/11 |
| 2026-12-08 | IkerAb | Corregir las preguntas a la red en lenguaje natural (PR #12) | https://github.com/IkerAb/Proyecto_final_IA/pull/12 |
| 2026-12-08 | ptMocte | Integrar porcentajes, buscador por país, comparación y PDP, con Ollama en Docker (PR #13, variante) | https://github.com/IkerAb/Proyecto_final_IA/pull/13 |
| 2026-12-08 | IkerAb | Prueba de punta a punta con UCI Bike Sharing (regresión): R² 0.94 en Test | evidencia/2026-12-08-caso-bike-sharing.md |
| 2026-12-08 | IkerAb | Prueba de punta a punta con UCI Obesidad (clasificación, 7 clases): 75.6 % en Test | evidencia/2026-12-08-caso-obesidad.md |
| 2026-12-09 | ptMocte | Versión final: Docker ligero conectado al Ollama de la computadora, ZIPs anidados de UCI y docs (PR #14) | https://github.com/IkerAb/Proyecto_final_IA/pull/14 |
