"""Mide cuánto entiende Qwen las frases de ``banco_preguntas.json`` (necesita Ollama).

Las pruebas de pytest usan un Qwen simulado: revisan el código, no la comprensión. Este script
llama al modelo real y pasa su respuesta por el mismo filtro que la app, así que cuenta lo que de
verdad llegaría a la red.

    python scripts/evaluar_preguntas.py
    python scripts/evaluar_preguntas.py --dataset obesidad --columnas-extra 80   # dataset ancho

Cuenta tres cosas: datos acertados, datos perdidos y datos de más (los más graves: la red recibe
algo que la persona no dijo).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asistente import preguntas_red as pr  # noqa: E402

BANCO = Path(__file__).with_name("banco_preguntas.json")


def _igual(a: Any, b: Any) -> bool:
    if isinstance(b, str):
        return a == b
    return abs(float(a) - float(b)) <= 0.05


def comparar(esperado: dict[str, Any], obtenido: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """``(acertados, perdidos, de_mas)``. Un valor equivocado cuenta como perdido y como de más."""
    bien = [c for c, v in esperado.items() if c in obtenido and _igual(obtenido[c], v)]
    perdidos = [c for c in esperado if c not in bien]
    de_mas = [c for c in obtenido if c not in bien]
    return bien, perdidos, de_mas


def columnas_extra(n: int) -> list[dict[str, Any]]:
    """Columnas de relleno que ninguna frase menciona, para simular un dataset ancho."""
    return [{"nombre": f"sensor_{i:03d}", "tipo": "numerica", "min": 0, "max": 1000,
             "descripcion": f"lectura del sensor industrial número {i}"} for i in range(1, n + 1)]


def evaluar(dataset: dict[str, Any], extra: int = 0, detalle: bool = True) -> dict[str, Any]:
    entradas = [*dataset["entradas"], *columnas_extra(extra)][: pr.MAX_COLUMNAS]
    total = {"casos": 0, "exactos": 0, "esperados": 0, "acertados": 0, "de_mas": 0, "segundos": 0.0}
    for caso in dataset["casos"]:
        inicio = time.time()
        try:
            interp = pr.interpretar_con_qwen(caso["mensaje"], entradas, {}, None)
            obtenido, _ = pr._aterrizar(interp.get("valores") or {}, caso["mensaje"], entradas, interp.get("citas") or {})
        except Exception as exc:  # noqa: BLE001 - un fallo cuenta como no entendido
            obtenido = {}
            print(f"  ! {caso['mensaje']}: {type(exc).__name__}")
        total["segundos"] += time.time() - inicio
        bien, perdidos, de_mas = comparar(caso["esperado"], obtenido)
        total["casos"] += 1
        total["exactos"] += not perdidos and not de_mas
        total["esperados"] += len(caso["esperado"])
        total["acertados"] += len(bien)
        total["de_mas"] += len(de_mas)
        if detalle and (perdidos or de_mas):
            print(f"  ✗ {caso['mensaje']}")
            if perdidos:
                print("      faltó:", {c: caso["esperado"][c] for c in perdidos})
            if de_mas:
                print("      de más:", {c: obtenido[c] for c in de_mas})
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--banco", type=Path, default=BANCO)
    ap.add_argument("--dataset", help="solo este bloque del banco")
    ap.add_argument("--columnas-extra", type=int, default=0, help="columnas de relleno para simular un dataset ancho")
    args = ap.parse_args()
    if not pr._usa_qwen():
        print("Ollama no está disponible (o INTAKE_LLM_PROVIDER no es 'ollama'): no hay nada que medir.")
        return 2
    datasets = json.loads(args.banco.read_text(encoding="utf-8"))["datasets"]
    for d in datasets:
        if args.dataset and d["nombre"] != args.dataset:
            continue
        print(f"\n== {d['nombre']} · {len(d['entradas']) + args.columnas_extra} columnas")
        t = evaluar(d, args.columnas_extra)
        print(f"  frases exactas {t['exactos']}/{t['casos']} · datos acertados {t['acertados']}/{t['esperados']} · "
              f"datos de más {t['de_mas']} · {t['segundos'] / max(t['casos'], 1):.1f} s por frase")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
