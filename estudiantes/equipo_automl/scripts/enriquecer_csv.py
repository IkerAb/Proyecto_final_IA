"""CLI standalone para diagnosticar y enriquecer un CSV con verificación estricta de relevancia.

Ejemplos::

    python scripts/enriquecer_csv.py --csv mis_peliculas.csv --target taquilla --solo-diagnostico
    python scripts/enriquecer_csv.py --csv paises.csv --target riesgo --pregunta "¿cuál es la población de cada país?"
    python scripts/enriquecer_csv.py --csv datos.csv --fuente url_publica --url https://ejemplo.org/tabla.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_manager as dm  # noqa: E402
from enriquecimiento import (  # noqa: E402
    FuenteError,
    diagnosticar_enriquecimiento,
    ejecutar_enriquecimiento,
    guardar_resultado,
)
from enriquecimiento.fuentes import FetcherFn  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Enriquecimiento externo opcional con verificación de relevancia")
    p.add_argument("--csv", type=Path, required=True, help="Ruta al CSV de entrada.")
    p.add_argument("--target", default=None, help="Columna objetivo (opcional pero recomendada para evitar fugas).")
    p.add_argument("--pregunta", default="", help="Pregunta específica a responder si el CSV no la cubre.")
    p.add_argument("--fuente", choices=["wikipedia", "url_publica"], default="wikipedia", help="Fuente externa.")
    p.add_argument("--url", default=None, help="URL pública cuando --fuente=url_publica.")
    p.add_argument("--idioma", default="es", help="Idioma de Wikipedia (default: es).")
    p.add_argument("--max-entidades", type=int, default=25, help="Máximo de entidades únicas a consultar.")
    p.add_argument("--min-cobertura", type=float, default=0.40, help="Cobertura mínima para aceptar una columna.")
    p.add_argument("--solo-diagnostico", action="store_true", help="Solo evalúa relevancia sin consultar la red.")
    p.add_argument("--out", type=Path, default=None, help="Ruta del CSV enriquecido de salida.")
    p.add_argument("--report", type=Path, default=None, help="Ruta del reporte JSON de procedencia y citas.")
    return p


def _imprimir_plan(plan) -> None:
    print(f"[Enriquecimiento] Modo: {plan.modo} · necesita={plan.necesita_enriquecimiento}")
    print(f"Resumen: {plan.resumen}")
    if plan.propuestas:
        print("Variables propuestas (verificadas por relevancia):")
        for p in plan.propuestas:
            print(
                f"  - {p.nombre_columna} ({p.tipo_dato}, llave={p.columna_llave}, tipo={p.tipo_entidad}, "
                f"relevancia={p.score_relevancia:.2f}, riesgo_temporal={p.riesgo_fuga_temporal}): "
                f"{p.justificacion_relevancia}"
            )
    if plan.rechazadas:
        print("Descartadas antes de buscar:")
        for r in plan.rechazadas:
            print(f"  - {r['columna']}: {r['motivo']}")
    if plan.avisos_fuga_temporal:
        print("Avisos de fuga temporal:")
        for a in plan.avisos_fuga_temporal:
            print(f"  - {a}")


def main(argv: Sequence[str] | None = None, *, fetcher: FetcherFn | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    csv_path = args.csv if args.csv.is_absolute() else (Path.cwd() / args.csv).resolve()
    if not csv_path.is_file():
        print(f"Error: no existe el archivo {csv_path}", file=sys.stderr)
        return 2

    df = dm.read_csv(csv_path)
    plan = diagnosticar_enriquecimiento(df, target=args.target, pregunta=args.pregunta)
    _imprimir_plan(plan)

    if args.solo_diagnostico or not plan.propuestas:
        return 0

    try:
        res = ejecutar_enriquecimiento(
            df,
            plan.propuestas,
            fuente=args.fuente,
            url_publica=args.url,
            target=args.target,
            max_entidades=args.max_entidades,
            idioma=args.idioma,
            fetcher=fetcher,
            min_cobertura=args.min_cobertura,
        )
    except (ValueError, FuenteError) as exc:
        print(f"Error al consultar fuente externa: {exc}", file=sys.stderr)
        return 1

    print(
        f"\nResultado: {len(res.columnas_agregadas)} agregada(s), {len(res.columnas_rechazadas)} rechazada(s) · "
        f"red={res.peticiones_red} · cache_hits={res.cache_hits}"
    )
    for rep in res.columnas_agregadas:
        print(
            f"  + {rep.nombre_columna}: cobertura={rep.cobertura:.0%} ({rep.verificados}/{rep.total_filas}), "
            f"fuente={rep.fuente}"
        )
        for cita in rep.citas_muestra[:2]:
            print(f"      ejemplo [{cita['entidad']}] = {cita['valor']} | cita: {cita['cita']}")
    for rep in res.columnas_rechazadas:
        print(f"  x {rep.nombre_columna}: rechazada ({rep.motivo_rechazo})")
    for aviso in res.avisos:
        print(f"  ! {aviso}")

    out_csv = args.out or csv_path.with_name(f"{csv_path.stem}_enriquecido.csv")
    out_report = args.report or csv_path.with_name(f"{csv_path.stem}_enriquecido_reporte.json")
    csv_guardado, rep_guardado = guardar_resultado(res, out_csv, out_report)
    print(f"\nGuardado CSV: {csv_guardado}")
    if rep_guardado:
        print(f"Guardado reporte: {rep_guardado}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
