"""Motor de predicción: responde con la red ya entrenada y avisa cuándo fiarse menos.

Es solo código, sin LLM. El LLM (en su propia rama) lo usa como herramienta::

    p = Predictor.desde_paquete("modelo_iris.zip")
    p.esquema()                                   # qué datos pide el modelo y en qué rangos
    r = p.predecir({"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2})
    r.clase, r.probabilidades, r.confianza, r.avisos
    print(r.resumen())                            # frase lista para mostrar
    p.que_pasaria_si(fila, "petal_length", 5.0)   # misma fila con un dato cambiado
    p.barrido(fila, "petal_length")               # ese dato por todo su rango de Train

Cada valor se revisa contra lo que el modelo vio en Train **antes** de transformarlo:

* ``faltante``: no vino o vino vacío → se usa el valor típico de Train.
* ``no_numerico``: texto en una columna numérica → valor típico de Train.
* ``fuera_de_rango``: número o año fuera de lo visto en Train → se usa, pero la red está extrapolando.
* ``categoria_nueva``: categoría que no apareció en Train → valor típico de Train.
* ``fecha_invalida``: no se pudo leer la fecha → valores típicos de Train.
* ``columna_desconocida``: el modelo no usa esa columna → se ignora.
* ``poca_confianza``: la clase ganadora no llega al 60 %.
"""

from __future__ import annotations

import copy
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

import data_manager as dm
from uso_red import paquete

CONFIANZA_ALTA = 0.8
CONFIANZA_MEDIA = 0.6
TEST_PEQUENO = 30  # con menos ejemplos de Test, las cifras de acierto son orientativas
_VACIOS = {t.lower() for t in dm.NA_TOKENS}


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------


@dataclass
class Aviso:
    """Advertencia generada al transformar o inferir una fila fuera de rango o sin columnas."""

    tipo: str
    mensaje: str
    columna: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializa el aviso a diccionario."""
        return asdict(self)


@dataclass
class Prediccion:
    """Respuesta de la red para una fila o una imagen.

    * Clasificación: ``clase``, ``probabilidades`` (de mayor a menor), ``confianza``
      (alta/media/baja) y ``precision_test``: en Test, cuando la red dijo esta clase, acertó
      esta fracción de las veces (``None`` si nunca la dijo o no hay métricas).
    * Regresión: ``valor`` en las unidades originales y ``rango``, que cubre el 80 % de los
      errores que la red tuvo en Test.
    * ``entrada``: los valores que de verdad vio la red (con rellenos aplicados).
    """

    tarea: str
    objetivo: str | None = None
    clase: str | None = None
    probabilidades: dict[str, float] | None = None
    confianza: str | None = None
    precision_test: float | None = None
    valor: float | None = None
    rango: tuple[float, float] | None = None
    entrada: dict[str, Any] = field(default_factory=dict)
    avisos: list[Aviso] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializa la predicción completa incluyendo probabilidades o rango probable."""
        out = asdict(self)
        out["rango"] = list(self.rango) if self.rango else None
        return out

    def resumen(self) -> str:
        """Frase en lenguaje llano, con los avisos al final."""
        if self.tarea == "classification":
            p = (self.probabilidades or {}).get(self.clase, 0.0)
            texto = f"Predicción: **{self.clase}** ({p:.0%} de probabilidad, confianza {self.confianza})."
            if self.precision_test is not None:
                texto += f" En Test, cuando el modelo dijo «{self.clase}» acertó el {self.precision_test:.0%} de las veces."
        else:
            nombre = self.objetivo or "el objetivo"
            texto = f"Predicción de {nombre}: **{_fmt(self.valor)}**."
            if self.rango:
                lo, hi = self.rango
                texto += f" Rango probable: {_fmt(lo)} a {_fmt(hi)} (ahí cayeron 8 de cada 10 errores en Test)."
        if self.avisos:
            texto += "\n" + "\n".join(f"- ⚠️ {a.mensaje}" for a in self.avisos)
        return texto


@dataclass
class Comparacion:
    """Resultado de :meth:`Predictor.que_pasaria_si`: la misma fila antes y después de un cambio."""

    columna: str
    valor_antes: Any
    valor_despues: Any
    antes: Prediccion
    despues: Prediccion
    error_p80: float | None = None

    @property
    def cambio(self) -> float | None:
        """Diferencia de la predicción (regresión) o de la probabilidad de la clase inicial (clasificación)."""
        if self.antes.tarea == "regression":
            return float(self.despues.valor - self.antes.valor)
        clase = self.antes.clase
        return float((self.despues.probabilidades or {}).get(clase, 0.0) - (self.antes.probabilidades or {}).get(clase, 0.0))

    def to_dict(self) -> dict[str, Any]:
        """Serializa la comparación contrafactual antes/después a diccionario."""
        return {
            "columna": self.columna, "valor_antes": self.valor_antes, "valor_despues": self.valor_despues,
            "antes": self.antes.to_dict(), "despues": self.despues.to_dict(), "cambio": self.cambio,
            "error_p80": self.error_p80,
        }

    def resumen(self) -> str:
        """Describe en español el efecto de cambiar la columna sobre la predicción."""
        a, b = _texto_valor(self.valor_antes), _texto_valor(self.valor_despues)
        inicio = f"Si «{self.columna}» pasa de {a} a {b}"
        if self.antes.tarea == "classification":
            pa = self.antes.probabilidades[self.antes.clase]
            pb = self.despues.probabilidades[self.despues.clase]
            if self.antes.clase != self.despues.clase:
                texto = (f"{inicio}, la predicción **cambia** de «{self.antes.clase}» ({pa:.0%}) "
                         f"a «{self.despues.clase}» ({pb:.0%}).")
            else:
                texto = (f"{inicio}, la predicción **sigue siendo** «{self.antes.clase}»; "
                         f"su probabilidad va de {pa:.0%} a {pb:.0%}.")
        else:
            nombre = self.antes.objetivo or "el objetivo"
            diff = self.cambio
            texto = f"{inicio}, la predicción de {nombre} va de {_fmt(self.antes.valor)} a **{_fmt(self.despues.valor)}** ({diff:+.4g})."
            if self.error_p80 is not None and abs(diff) < self.error_p80:
                texto += (f" El cambio es menor que el error típico del modelo (±{_fmt(self.error_p80)}): "
                          "tómalo como una tendencia, no como una cifra exacta.")
        propios = [x for x in self.despues.avisos if x.columna == self.columna]
        if propios:
            texto += "\n" + "\n".join(f"- ⚠️ {x.mensaje}" for x in propios)
        return texto


def _texto_valor(valor: Any) -> str:
    if isinstance(valor, (int, float, np.integer, np.floating)) and not isinstance(valor, bool):
        return _fmt(valor)
    return f"«{valor}»"


def _fmt(value: float | None) -> str:
    if value is None:
        return "—"
    v = float(value)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.4g}"


def _normalizar(texto: Any) -> str:
    s = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace("_", " ").split())


def _vacio(valor: Any) -> bool:
    if valor is None:
        return True
    if isinstance(valor, float) and np.isnan(valor):
        return True
    if isinstance(valor, str) and valor.strip().lower() in _VACIOS:
        return True
    try:
        return bool(pd.isna(valor))
    except (TypeError, ValueError):
        return False


def _a_numero(valor: Any) -> float | None:
    if isinstance(valor, (bool, np.bool_)):
        return float(valor)
    if isinstance(valor, (int, float, np.integer, np.floating)):
        return float(valor)
    s = str(valor).strip().replace(" ", "")
    if s.count(",") == 1 and "." not in s:  # coma decimal: "5,1"
        s = s.replace(",", ".")
    elif s.count(",") >= 1 and "." in s:  # miles con coma: "2,400,000.5"
        s = s.replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------


class Predictor:
    """Carga un modelo entrenado y responde predicciones con avisos de fiabilidad."""

    def __init__(self, ficha: dict[str, Any], model: Any, preprocessor: Any, engine: Any = None):
        self.ficha = ficha
        self.model = model
        self.preprocessor = preprocessor
        self._engine = engine
        self.ruta: Path | None = None  # archivo del que se abrió, si vino de uno
        if (ficha.get("clases") or None) != (list(preprocessor.classes_) if preprocessor.classes_ else None):
            raise ValueError("La ficha no corresponde al modelo: las clases no coinciden.")
        self._entradas = {e["nombre"]: e for e in ficha.get("entradas", [])}
        self._por_nombre = {_normalizar(n): n for n in self._entradas}

    # ------------------------------ construcción ------------------------------

    @classmethod
    def desde_paquete(cls, ruta: str | Path, device: str | None = None, engine: Any = None) -> "Predictor":
        """Abre un ``.zip`` exportado con :func:`uso_red.paquete.exportar` o un ``.pt`` suelto."""
        ficha, model, blob = paquete.abrir(ruta, device=device, engine=engine)
        predictor = cls(ficha, model, dm.preprocessor_from_state_dict(blob["preprocessor"]), engine=engine)
        predictor.ruta = Path(ruta)
        return predictor

    @classmethod
    def desde_sesion(cls, bundle: dm.DataBundle, model: Any, engine: Any = None, nombre: str | None = None) -> "Predictor":
        """Usa el modelo recién entrenado, sin pasar por archivos."""
        ficha = paquete.construir_ficha(bundle, model, engine=engine, nombre=nombre)
        return cls(ficha, model, bundle.preprocessor, engine=engine)

    # ------------------------------ lo que sabe el modelo ------------------------------

    @property
    def tipo(self) -> str:
        """Tipo de datos del modelo (``tabular`` o ``image``)."""
        return self.ficha["tipo"]

    @property
    def tarea(self) -> str:
        """Tarea del modelo (``classification`` o ``regression``)."""
        return self.ficha["tarea"]

    @property
    def objetivo(self) -> str | None:
        """Nombre de la columna o variable objetivo que predice el modelo."""
        return self.ficha.get("objetivo")

    @property
    def clases(self) -> list[str] | None:
        """Lista ordenada de clases en clasificación, o ``None`` en regresión."""
        return self.ficha.get("clases")

    def esquema(self) -> dict[str, Any]:
        """Qué pide el modelo: tipo, tarea, objetivo, clases y cada entrada con su rango de Train."""
        keys = ("nombre", "tipo", "tarea", "objetivo", "clases", "entradas", "imagen", "descartadas")
        return copy.deepcopy({k: self.ficha.get(k) for k in keys})

    def ejemplo(self) -> dict[str, Any]:
        """Una fila típica de Train: la mediana de las numéricas y la categoría más frecuente."""
        fila: dict[str, Any] = {}
        for nombre, e in self._entradas.items():
            if e["tipo"] == "fecha":
                fila[nombre] = f"{e.get('anio_max', 2024)}-01-01"
            else:
                fila[nombre] = e.get("mediana", e.get("relleno"))
        return fila

    def avisos_modelo(self) -> list[Aviso]:
        """Advertencias sobre el modelo entero (no sobre una predicción)."""
        avisos = []
        m = self.ficha.get("metricas_test")
        if not m:
            avisos.append(Aviso("sin_metricas", "Este modelo no trae métricas de Test: no se puede decir qué tan seguido acierta."))
        elif int(m.get("n_test", 0)) < TEST_PEQUENO:
            avisos.append(Aviso("test_pequeno", f"Test tiene solo {m['n_test']} ejemplos: las cifras de acierto son orientativas."))
        return avisos

    # ------------------------------ predicción tabular ------------------------------

    def predecir(self, valores: Mapping[str, Any]) -> Prediccion:
        """Predice una fila dada como ``{columna: valor}`` con valores crudos (como en el CSV)."""
        return self.predecir_lote([valores])[0]

    def predecir_lote(self, filas: pd.DataFrame | Sequence[Mapping[str, Any]]) -> list[Prediccion]:
        """Predice varias filas de una vez; cada una trae sus propios avisos."""
        if self.tipo != "tabular":
            raise ValueError("Este modelo es de imágenes: usa predecir_imagen().")
        registros = filas.to_dict("records") if isinstance(filas, pd.DataFrame) else list(filas)
        if not registros:
            return []
        limpias, avisos = zip(*(self._limpiar_fila(r) for r in registros))
        columnas = self.preprocessor.raw_input_columns
        df = pd.DataFrame(list(limpias), columns=columnas)
        for nombre, e in self._entradas.items():
            if e["tipo"] == "numerica":
                df[nombre] = pd.to_numeric(df[nombre], errors="coerce")
        X = self.preprocessor.transform(df)
        salida = self._motor().predict(self.model, X, self.tarea)
        if self.tarea == "regression":
            salida = self.preprocessor.inverse_target(salida)
        return [self._armar(fila, list(av), dict(limpia)) for fila, av, limpia in zip(salida, avisos, limpias)]

    def tabla_lote(self, df: pd.DataFrame) -> pd.DataFrame:
        """El mismo ``df`` con columnas de predicción añadidas, listo para descargar como CSV."""
        preds = self.predecir_lote(df)
        out = df.copy()
        nombre = lambda base: base if base not in out.columns else f"{base}_red"  # noqa: E731
        if self.tarea == "classification":
            out[nombre("prediccion")] = [p.clase for p in preds]
            out[nombre("probabilidad")] = [round(p.probabilidades[p.clase], 4) for p in preds]
            out[nombre("confianza")] = [p.confianza for p in preds]
        else:
            out[nombre("prediccion")] = [p.valor for p in preds]
            out[nombre("rango_min")] = [p.rango[0] if p.rango else None for p in preds]
            out[nombre("rango_max")] = [p.rango[1] if p.rango else None for p in preds]
        out[nombre("avisos")] = [" | ".join(a.mensaje for a in p.avisos) for p in preds]
        return out

    # ------------------------------ ¿qué pasaría si…? ------------------------------

    def que_pasaria_si(self, valores: Mapping[str, Any], columna: str, nuevo_valor: Any) -> Comparacion:
        """Predice la fila tal cual y con ``columna = nuevo_valor``, y compara.

        Describe cómo **reacciona el modelo**; no prueba que en la realidad pase lo mismo.
        """
        nombre = self._columna(columna)
        base = self._normalizar_claves(valores)
        antes, despues = self.predecir_lote([base, {**base, nombre: nuevo_valor}])
        error = (self.ficha.get("error_tipico") or {}).get("p80")
        return Comparacion(nombre, antes.entrada.get(nombre), despues.entrada.get(nombre), antes, despues, error)

    def barrido(self, valores: Mapping[str, Any], columna: str, puntos: int = 25) -> pd.DataFrame:
        """Recorre ``columna`` por todo lo visto en Train dejando fijo el resto de la fila.

        Devuelve una fila por valor probado: ``valor``, ``prediccion`` y, en clasificación, una
        columna de probabilidad por clase; en regresión, ``rango_min`` y ``rango_max``. En las
        fechas ``valor`` es el año. ``actual`` marca el valor más cercano al de la fila original.
        """
        nombre = self._columna(columna)
        e = self._entradas[nombre]
        base = self._normalizar_claves(valores)
        if e["tipo"] == "categoria":
            probados = list(e["categorias"])
            ejes = probados
        elif e["tipo"] == "numerica":
            if "min" not in e:
                raise ValueError(f"Este modelo no trae los rangos de Train de «{nombre}»: exporta el modelo con su ficha.")
            probados = np.linspace(e["min"], e["max"], max(2, int(puntos))).tolist()
            if e.get("entero"):
                probados = sorted({int(round(v)) for v in probados})
            ejes = probados
        else:
            if "anio_min" not in e:
                raise ValueError(f"Este modelo no trae los años de Train de «{nombre}».")
            fecha = pd.to_datetime(str(base.get(nombre)), errors="coerce", format="mixed")
            mes_dia = fecha.strftime("%m-%d") if not pd.isna(fecha) and fecha.strftime("%m-%d") != "02-29" else "06-15"
            ejes = list(range(int(e["anio_min"]), int(e["anio_max"]) + 1))
            probados = [f"{anio}-{mes_dia}" for anio in ejes]

        preds = self.predecir_lote([{**base, nombre: v} for v in probados])
        tabla = pd.DataFrame({"valor": ejes, "prediccion": [p.clase if p.clase is not None else p.valor for p in preds]})
        if self.tarea == "classification":
            for clase in self.clases or []:
                tabla[clase] = [p.probabilidades[clase] for p in preds]
        else:
            tabla["rango_min"] = [p.rango[0] if p.rango else None for p in preds]
            tabla["rango_max"] = [p.rango[1] if p.rango else None for p in preds]
        tabla["actual"] = False
        original = self._limpiar_fila(base)[0].get(nombre)
        if e["tipo"] == "categoria":
            tabla["actual"] = tabla["valor"] == original
        elif original is not None:
            x = original if e["tipo"] == "numerica" else pd.Timestamp(original).year
            tabla.loc[(tabla["valor"] - float(x)).abs().idxmin(), "actual"] = True
        return tabla

    def resumir_barrido(self, tabla: pd.DataFrame, columna: str) -> str:
        """Frase sobre cómo cambia la predicción a lo largo del barrido."""
        nombre = self._columna(columna)
        categorica = self._entradas[nombre]["tipo"] == "categoria"
        if self.tarea == "classification":
            if categorica:
                grupos = tabla.groupby("prediccion", sort=False)["valor"].apply(lambda v: ", ".join(map(str, v)))
                partes = [f"«{clase}» con {vals}" for clase, vals in grupos.items()]
                return f"Según «{nombre}», el modelo dice " + "; ".join(partes) + "."
            tramos, inicio = [], 0
            pred = tabla["prediccion"].tolist()
            for i in range(1, len(pred) + 1):
                if i == len(pred) or pred[i] != pred[inicio]:
                    tramos.append((tabla["valor"].iloc[inicio], tabla["valor"].iloc[i - 1], pred[inicio]))
                    inicio = i
            if len(tramos) == 1:
                return f"En todo el rango de «{nombre}» el modelo dice «{tramos[0][2]}»: este dato solo, con el resto fijo, no cambia la respuesta."
            partes = [f"de {_fmt(a)} a {_fmt(b)}: «{c}»" for a, b, c in tramos]
            return f"Al mover «{nombre}» la respuesta cambia — " + "; ".join(partes) + "."
        v = tabla["prediccion"].astype(float)
        texto = f"Al mover «{nombre}», la predicción va de {_fmt(v.min())} a {_fmt(v.max())}."
        if categorica:
            texto += f" La más alta con «{tabla['valor'].iloc[v.idxmax()]}» y la más baja con «{tabla['valor'].iloc[v.idxmin()]}»."
        elif v.max() - v.min() > 1e-9:
            r = float(np.corrcoef(tabla["valor"].astype(float), v)[0, 1])
            texto += (" En general **sube** cuando «{0}» aumenta." if r > 0.7 else
                      " En general **baja** cuando «{0}» aumenta." if r < -0.7 else
                      " Sube y baja: no sigue una tendencia simple.").format(nombre)
        error = (self.ficha.get("error_tipico") or {}).get("p80")
        if error is not None and v.max() - v.min() < error:
            texto += f" Toda esa variación es menor que el error típico (±{_fmt(error)}): este dato apenas mueve la predicción."
        return texto

    def comparar_grupos(self, columna: str, clases: Sequence[str] | None = None) -> dict[str, Any]:
        """Compara grupos de ``columna`` usando el resumen de Train y el efecto medio en la red (PDP)."""
        if self.tipo != "tabular":
            raise ValueError("La comparación por grupos solo aplica a modelos tabulares.")
        nombre = self._columna(columna)
        objetivo_clases = [c for c in (clases or []) if c in (self.clases or [])]
        if self.tarea == "classification" and not objetivo_clases and self.clases:
            objetivo_clases = [self.clases[-1]]

        resumen_cols = (self.ficha.get("resumen_train") or {}).get("columnas") or {}
        res_col = resumen_cols.get(nombre)
        datos_rows: list[dict[str, Any]] | None = None
        n_total = 0
        if isinstance(res_col, dict):
            datos_rows = []
            for grupo, info in res_col.items():
                n = int(info.get("n") or 0)
                n_total += n
                dist = info.get("dist") or {}
                tasa = sum(float(dist.get(c, 0.0)) for c in objetivo_clases) if self.tarea == "classification" else None
                datos_rows.append(
                    {
                        "grupo": str(grupo),
                        "n": n,
                        "tasa": round(tasa, 4) if tasa is not None else None,
                        "media": info.get("media"),
                        "mediana": info.get("mediana"),
                    }
                )
        elif isinstance(res_col, list):
            datos_rows = []
            for b in res_col:
                n = int(b.get("n") or 0)
                n_total += n
                dist = b.get("dist") or {}
                tasa = sum(float(dist.get(c, 0.0)) for c in objetivo_clases) if self.tarea == "classification" else None
                datos_rows.append(
                    {
                        "grupo": f"{_fmt(b.get('desde'))}–{_fmt(b.get('hasta'))}",
                        "desde": b.get("desde"),
                        "hasta": b.get("hasta"),
                        "n": n,
                        "tasa": round(tasa, 4) if tasa is not None else None,
                        "media": b.get("media"),
                        "mediana": b.get("mediana"),
                    }
                )
        if datos_rows is not None:
            key_sort = "tasa" if self.tarea == "classification" else "media"
            datos_rows.sort(key=lambda r: float(r.get(key_sort) or 0.0), reverse=True)

        efecto_cols = (self.ficha.get("efecto_modelo") or {}).get("columnas") or {}
        efecto_col = efecto_cols.get(nombre)
        modelo_rows: list[dict[str, Any]] = []
        if isinstance(efecto_col, list) and efecto_col:
            fuente_modelo = "pdp"
            for entry in efecto_col:
                val = entry.get("valor")
                lbl = _fmt(val) if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool) else str(val)
                dist = entry.get("dist") or {}
                tasa = sum(float(dist.get(c, 0.0)) for c in objetivo_clases) if self.tarea == "classification" else None
                modelo_rows.append(
                    {
                        "grupo": lbl,
                        "tasa": round(tasa, 4) if tasa is not None else None,
                        "media": entry.get("media"),
                    }
                )
        else:
            fuente_modelo = "fila_tipica"
            tabla = self.barrido(self.ejemplo(), nombre, puntos=8)
            for _, row in tabla.iterrows():
                val = row["valor"]
                lbl = _fmt(val) if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool) else str(val)
                if self.tarea == "classification":
                    tasa = sum(float(row.get(c, 0.0)) for c in objetivo_clases)
                    modelo_rows.append({"grupo": lbl, "tasa": round(tasa, 4), "media": None})
                else:
                    modelo_rows.append({"grupo": lbl, "tasa": None, "media": round(float(row["prediccion"]), 4)})

        key_sort = "tasa" if self.tarea == "classification" else "media"
        modelo_rows.sort(key=lambda r: float(r.get(key_sort) or 0.0), reverse=True)
        return {
            "columna": nombre,
            "clases": objetivo_clases,
            "tarea": self.tarea,
            "objetivo": self.objetivo,
            "n_total": n_total,
            "datos": datos_rows,
            "modelo": modelo_rows,
            "fuente_modelo": fuente_modelo,
        }

    def resumir_comparacion(self, res: dict[str, Any], clases: Sequence[str] | None = None) -> str:
        """Formatea la comparación en español claro separando datos de Train vs predicción de la red."""
        col = res["columna"]
        objetivo_clases = list(clases or res.get("clases") or [])
        etiqueta_obj = ", ".join(objetivo_clases) if self.tarea == "classification" and objetivo_clases else (
            self.objetivo or "el objetivo"
        )
        lineas: list[str] = []

        if res.get("datos"):
            lineas.append(f"**En los datos de entrenamiento ({res['n_total']} casos)** para «{col}» ({etiqueta_obj}):")
            for r in res["datos"]:
                if self.tarea == "classification" and r.get("tasa") is not None:
                    lineas.append(f"- **{r['grupo']}**: **{r['tasa']:.1%}** ({r['n']} casos)")
                elif r.get("media") is not None:
                    lineas.append(f"- **{r['grupo']}**: media **{_fmt(r['media'])}** ({r['n']} casos)")
        else:
            lineas.append(
                "**En los datos de entrenamiento:** este modelo se exportó antes de guardar el resumen de Train; "
                "vuelve a entrenar o exportar para ver las cifras reales."
            )

        if res.get("modelo"):
            cabecera_mod = (
                f"**Lo que aprendió la red** (promedio de sus predicciones variando solo «{col}»):"
                if res.get("fuente_modelo") == "pdp"
                else f"**Lo que predice la red** sobre un caso típico variando «{col}» (paquete sin PDP completo):"
            )
            lineas.append("")
            lineas.append(cabecera_mod)
            for m in res["modelo"]:
                if self.tarea == "classification" and m.get("tasa") is not None:
                    lineas.append(f"- **{m['grupo']}**: **{m['tasa']:.1%}** de probabilidad media")
                elif m.get("media") is not None:
                    lineas.append(f"- **{m['grupo']}**: **{_fmt(m['media'])}**")

        lineas.append("")
        lineas.append("_Nota: esto muestra patrones aprendidos con las columnas de Train; no prueba causalidad en la realidad._")
        return "\n".join(lineas)

    def _columna(self, columna: str) -> str:
        nombre = self._buscar(columna)
        if nombre is None:
            raise ValueError(f"El modelo no usa «{columna}». Puede cambiar: {', '.join(self._entradas)}.")
        return nombre

    def _normalizar_claves(self, valores: Mapping[str, Any]) -> dict[str, Any]:
        return {(self._buscar(k) or k): v for k, v in valores.items()}

    # ------------------------------ predicción de imágenes ------------------------------

    def predecir_imagen(self, imagen: str | Path | Image.Image | np.ndarray) -> Prediccion:
        """Clasifica una imagen (ruta, ``PIL.Image`` o arreglo ``H×W`` / ``H×W×C``)."""
        if self.tipo != "image":
            raise ValueError("Este modelo es tabular: usa predecir().")
        pre = self.preprocessor
        if isinstance(imagen, (str, Path)):
            x = dm.load_images([Path(imagen)], pre.image_size, pre.mode)
        else:
            img = imagen if isinstance(imagen, Image.Image) else Image.fromarray(np.asarray(imagen).astype(np.uint8))
            arr = np.asarray(img.convert(pre.mode).resize((pre.image_size, pre.image_size), Image.BILINEAR), dtype=np.float32)
            x = ((arr[None] if pre.mode == "L" else arr.transpose(2, 0, 1)) / 255.0)[None]
        salida = self._motor().predict(self.model, pre.transform(x), self.tarea)
        return self._armar(salida[0], [], {})

    # ------------------------------ internos ------------------------------

    def _motor(self) -> Any:
        return paquete._motor(self._engine)

    def _buscar(self, clave: Any) -> str | None:
        if clave in self._entradas:
            return clave
        return self._por_nombre.get(_normalizar(clave))

    def _limpiar_fila(self, valores: Mapping[str, Any]) -> tuple[dict[str, Any], list[Aviso]]:
        """Valores crudos → valores que puede consumir el preprocesador, con sus avisos."""
        avisos: list[Aviso] = []
        recibidos: dict[str, Any] = {}
        ignorar = {_normalizar(c) for c in [*(self.ficha.get("descartadas") or {}), self.objetivo] if c}
        for clave, valor in valores.items():
            nombre = self._buscar(clave)
            if nombre is not None:
                recibidos[nombre] = valor
            elif _normalizar(clave) not in ignorar:
                avisos.append(Aviso("columna_desconocida", f"El modelo no usa «{clave}»: se ignoró.", str(clave)))

        fila: dict[str, Any] = {}
        for nombre, e in self._entradas.items():
            valor = recibidos.get(nombre)
            if e["tipo"] == "numerica":
                fila[nombre] = self._numerica(nombre, e, valor, avisos)
            elif e["tipo"] == "categoria":
                fila[nombre] = self._categoria(nombre, e, valor, avisos)
            else:
                fila[nombre] = self._fecha(nombre, e, valor, avisos)
        return fila, avisos

    @staticmethod
    def _numerica(nombre: str, e: dict[str, Any], valor: Any, avisos: list[Aviso]) -> float:
        relleno = e["relleno"]
        if _vacio(valor):
            avisos.append(Aviso("faltante", f"Faltó «{nombre}»: se usó {_fmt(relleno)}, el valor típico en Train.", nombre))
            return relleno
        x = _a_numero(valor)
        if x is None:
            avisos.append(Aviso("no_numerico", f"«{nombre}» debe ser un número y llegó «{valor}»: se usó {_fmt(relleno)}.", nombre))
            return relleno
        if "min" in e and not e["min"] <= x <= e["max"]:
            msg = (
                f"«{nombre}» = {_fmt(x)} está fuera de lo visto en Train ({_fmt(e['min'])} a {_fmt(e['max'])}): "
                "la red está extrapolando y la predicción es menos confiable."
            )
            if e.get("recorte"):
                lo, hi = e["recorte"]
                msg += f" La red lo trata como {_fmt(min(max(x, lo), hi))}."
            avisos.append(Aviso("fuera_de_rango", msg, nombre))
        return x

    @staticmethod
    def _categoria(nombre: str, e: dict[str, Any], valor: Any, avisos: list[Aviso]) -> str:
        relleno, categorias = e["relleno"], e["categorias"]
        if _vacio(valor):
            avisos.append(Aviso("faltante", f"Faltó «{nombre}»: se usó «{relleno}», el valor más frecuente en Train.", nombre))
            return relleno
        candidatos = [str(valor).strip()]
        if isinstance(valor, (float, np.floating)) and float(valor).is_integer():
            candidatos.append(str(int(valor)))  # 3.0 → "3"
        for c in candidatos:
            if c in categorias:
                return c
        parecidas = [cat for cat in categorias if _normalizar(cat) == _normalizar(candidatos[0])]
        if len(parecidas) == 1:  # "SETOSA" → "setosa"
            return parecidas[0]
        opciones = ", ".join(categorias[:8]) + ("…" if len(categorias) > 8 else "")
        avisos.append(Aviso(
            "categoria_nueva",
            f"«{nombre}» = «{valor}» no apareció en Train (opciones: {opciones}): se usó «{relleno}».",
            nombre,
        ))
        return relleno

    @staticmethod
    def _fecha(nombre: str, e: dict[str, Any], valor: Any, avisos: list[Aviso]) -> Any:
        if _vacio(valor):
            avisos.append(Aviso("faltante", f"Faltó «{nombre}»: se usaron el año, mes y día típicos de Train.", nombre))
            return None
        fecha = pd.to_datetime(str(valor), errors="coerce", format="mixed") if not isinstance(valor, pd.Timestamp) else valor
        if pd.isna(fecha):
            avisos.append(Aviso("fecha_invalida", f"No pude leer «{valor}» como fecha en «{nombre}»: se usaron valores típicos de Train.", nombre))
            return None
        if "anio_min" in e and not e["anio_min"] <= fecha.year <= e["anio_max"]:
            avisos.append(Aviso(
                "fuera_de_rango",
                f"«{nombre}» es de {fecha.year}, fuera de los años vistos en Train ({e['anio_min']} a {e['anio_max']}): "
                "la predicción es menos confiable.",
                nombre,
            ))
        return fecha.strftime("%Y-%m-%d")

    def _armar(self, salida: np.ndarray, avisos: list[Aviso], entrada: dict[str, Any]) -> Prediccion:
        if self.tarea == "classification":
            probs = np.asarray(salida, dtype=float)
            orden = np.argsort(-probs)
            clases = self.clases or [str(i) for i in range(len(probs))]
            clase, p1 = clases[orden[0]], float(probs[orden[0]])
            confianza = "alta" if p1 >= CONFIANZA_ALTA else "media" if p1 >= CONFIANZA_MEDIA else "baja"
            if confianza == "baja" and len(orden) > 1:
                otra, p2 = clases[orden[1]], float(probs[orden[1]])
                avisos.append(Aviso("poca_confianza", f"El modelo duda: «{clase}» {p1:.0%} frente a «{otra}» {p2:.0%}."))
            return Prediccion(
                tarea=self.tarea,
                objetivo=self.objetivo,
                clase=clase,
                probabilidades={clases[i]: round(float(probs[i]), 4) for i in orden},
                confianza=confianza,
                precision_test=self._precision_test(clase),
                entrada=entrada,
                avisos=avisos,
            )
        valor = float(np.asarray(salida, dtype=float).ravel()[0])
        error = self.ficha.get("error_tipico") or {}
        rango = (valor - error["p80"], valor + error["p80"]) if error.get("p80") is not None else None
        return Prediccion(tarea=self.tarea, objetivo=self.objetivo, valor=valor, rango=rango, entrada=entrada, avisos=avisos)

    def _precision_test(self, clase: str) -> float | None:
        info = ((self.ficha.get("metricas_test") or {}).get("por_clase") or {}).get(clase)
        if not info or not info.get("predichos"):
            return None
        return info.get("precision")
