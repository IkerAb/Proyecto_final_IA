"""Perfil del dataset crudo y detección de hallazgos para el asistente.

El LLM nunca ve el dataset completo: ve este perfil (calculado aquí, con código que se puede
probar) y la lista de hallazgos. Cada hallazgo dice si es una decisión **técnica** (la toma el
asistente y solo la informa) o **de negocio** (solo el usuario la puede responder).

El perfil se calcula sobre el archivo completo porque solo sirve para *mostrar* y *decidir
estrategias* (excluir una columna, marcar un código como "sin dato"). Ningún valor calculado aquí
entra al modelo: medianas, modas, percentiles y escalas los sigue ajustando ``data_manager`` solo
con Train, así que no hay data leakage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

import data_manager as dm

Clase = Literal["tecnico", "negocio", "info"]

MAX_COLUMNAS_PERFIL = 40  # columnas que se describen al LLM (el resto solo se cuenta)
NULOS_ALTOS = 0.5  # igual que max_null_frac de prepare_tabular: por encima, data_manager la descarta
NULOS_MEDIOS = 0.2  # entre 20 % y 50 %: el asistente decide si imputar o descartar
CENTINELAS = (0, -1, -9, -99, -999, 99, 999, 9999)
CENTINELA_MIN_FRAC = 0.02
CENTINELA_MIN_DISTINTOS = 10  # solo en columnas casi continuas (no en "número de hijos")
FUGA_PUREZA = 0.98  # una sola columna acierta el objetivo en ≥98 % de las filas
FUGA_CORR = 0.97  # regresión: correlación absoluta con el objetivo
ATIPICOS_IQR = 3.0
ATIPICOS_MIN_FRAC = 0.01

# Escalas con orden natural; una columna cuyos valores caen todos en una escala se puede codificar
# en ese orden en vez de one-hot. El orden lo confirma el usuario (puede que no sea el suyo).
ESCALAS: tuple[tuple[str, ...], ...] = (
    ("muy bajo", "bajo", "medio", "alto", "muy alto"),
    ("muy baja", "baja", "media", "alta", "muy alta"),
    ("very low", "low", "med", "medium", "high", "vhigh", "very high"),
    ("pésimo", "malo", "regular", "bueno", "muy bueno", "excelente"),
    ("poor", "fair", "average", "good", "very good", "excellent"),
    ("nunca", "casi nunca", "a veces", "casi siempre", "siempre"),
    ("never", "rarely", "sometimes", "often", "always"),
    ("pequeño", "chico", "mediano", "grande", "muy grande"),
    ("small", "med", "medium", "big", "large"),
    ("ninguno", "primaria", "secundaria", "preparatoria", "bachillerato", "licenciatura", "maestría", "doctorado"),
    ("totalmente en desacuerdo", "en desacuerdo", "neutral", "de acuerdo", "totalmente de acuerdo"),
)


@dataclass
class Hallazgo:
    """Anomalía técnica o pregunta de negocio detectada sobre una columna del dataset."""

    id: str
    tipo: str
    clase: Clase
    columna: str | None
    evidencia: str  # hechos con números, en lenguaje llano
    datos: dict[str, Any] = field(default_factory=dict)
    opciones: list[str] = field(default_factory=list)  # lo que el LLM puede elegir
    por_defecto: str | None = None  # lo que se hace si el LLM no responde o responde mal

    def to_dict(self) -> dict[str, Any]:
        """Serializa el hallazgo a un diccionario."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Perfil
# ---------------------------------------------------------------------------


def _numeric_view(s: pd.Series) -> tuple[pd.Series | None, int]:
    """La columna como números si lo es (o casi: ≥90 % convertible, como hace data_manager)."""
    if pd.api.types.is_bool_dtype(s):
        return None, 0
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float), 0
    non_null = int(s.notna().sum())
    if not non_null:
        return None, 0
    coerced = pd.to_numeric(s, errors="coerce")
    ok = int(coerced.notna().sum())
    if ok / non_null >= dm.NUMERIC_COERCE_THRESHOLD:
        return coerced.astype(float), non_null - ok
    return None, 0


def _ejemplos(s: pd.Series, k: int = 3) -> list[str]:
    vals = s.dropna().astype(str).unique()[:k]
    return [v if len(v) <= 30 else v[:27] + "…" for v in vals]


def perfil_columna(name: str, s: pd.Series) -> dict[str, Any]:
    """Calcula estadísticas compactas (nulos, cardinalidad, tipo y rango) de una columna."""
    n = len(s)
    nulls = int(s.isna().sum())
    num, invalidos = _numeric_view(s)
    info: dict[str, Any] = {
        "columna": str(name),
        "nulos": nulls,
        "pct_nulos": round(100 * nulls / n, 1) if n else 0.0,
        "distintos": int(s.nunique(dropna=True)),
        "ejemplos": _ejemplos(s),
    }
    if num is not None:
        v = num.dropna()
        info["tipo"] = "numérica"
        if invalidos:
            info["texto_no_numerico"] = invalidos
        if len(v):
            info.update(
                minimo=round(float(v.min()), 4),
                mediana=round(float(v.median()), 4),
                maximo=round(float(v.max()), 4),
            )
    elif pd.api.types.is_bool_dtype(s):
        info["tipo"] = "sí/no"
    else:
        info["tipo"] = "texto/categoría"
    return info


def perfil_dataset(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    """Resumen compacto del dataset crudo (lo que ve el LLM)."""
    cols = list(df.columns)
    perfil: dict[str, Any] = {
        "filas": int(len(df)),
        "columnas": len(cols),
        "duplicados_exactos": int(df.duplicated().sum()),
        "objetivo": target,
        "detalle_columnas": [perfil_columna(c, df[c]) for c in cols[:MAX_COLUMNAS_PERFIL]],
    }
    if len(cols) > MAX_COLUMNAS_PERFIL:
        perfil["columnas_no_detalladas"] = len(cols) - MAX_COLUMNAS_PERFIL
    if target is not None and target in df.columns:
        y = df[target]
        task = dm.infer_task(y.dropna())
        perfil["tarea_sugerida"] = task
        perfil["filas_sin_objetivo"] = int(y.isna().sum())
        if task == "classification":
            counts = y.dropna().astype(str).value_counts()
            perfil["clases"] = {str(k): int(v) for k, v in counts.head(20).items()}
        else:
            yn = pd.to_numeric(y, errors="coerce").dropna()
            if len(yn):
                perfil["objetivo_rango"] = [round(float(yn.min()), 4), round(float(yn.max()), 4)]
    return perfil


# ---------------------------------------------------------------------------
# Hallazgos
# ---------------------------------------------------------------------------


def _parece_id(name: str, s: pd.Series, num: pd.Series | None) -> bool:
    v = s.dropna()
    n = len(v)
    if n < 10:
        return False
    if dm._ID_NAME.search(str(name)) and v.nunique() >= 0.9 * n:
        return True
    if num is not None:
        nv = num.dropna()
        if nv.nunique() == len(nv) and np.allclose(nv, np.round(nv)):
            span = float(nv.max() - nv.min()) + 1.0
            return len(nv) / span >= dm.SEQUENTIAL_ID_DENSITY
        return False
    return v.astype(str).nunique() >= dm.ID_UNIQUE_FRAC * n


def _escala_de(values: set[str]) -> list[str] | None:
    if len(values) < 3:
        return None
    lower = {v.strip().lower(): v for v in values}
    for escala in ESCALAS:
        if set(lower) <= set(escala):
            return [lower[w] for w in escala if w in lower]
    return None


def _centinela(num: pd.Series) -> tuple[float, int] | None:
    """Un código (0, -1, 999…) separado del resto por un salto mucho mayor que el paso normal.

    En un conteo (0, 1, 2, 3…) el 0 está a un paso del 1: es un valor real. En una presión arterial
    (0, 24, 30, 31…) el 0 está a 24 de lo siguiente: probablemente significa "no se midió".
    """
    v = num.dropna()
    n = len(v)
    if n < 20 or v.nunique() < CENTINELA_MIN_DISTINTOS:
        return None
    for c in CENTINELAS:
        count = int((v == c).sum())
        if count < max(3, CENTINELA_MIN_FRAC * n) or count > 0.6 * n:
            continue
        rest = v[v != c]
        distinct = np.sort(rest.unique())
        if len(distinct) < 3:
            continue
        step = float(np.median(np.diff(distinct)))  # separación típica entre valores vecinos
        med = float(rest.median())
        if c < distinct[0]:  # código por debajo de todo lo demás (0 en presión arterial)
            gap, spread = float(distinct[0]) - c, med - float(distinct[0])
        elif c > distinct[-1]:  # código por encima de todo lo demás (999 = "no sabe")
            gap, spread = c - float(distinct[-1]), float(distinct[-1]) - med
        else:
            continue
        if gap > 3 * step and gap >= 0.25 * max(spread, 0.0):
            return float(c), count
    return None


def _grupos(s: pd.Series, num: pd.Series | None) -> pd.Series:
    if num is not None and num.nunique() > 20:
        try:
            return pd.qcut(num, 10, duplicates="drop").astype(str)
        except ValueError:
            return num.astype(str)
    return s.astype(str)


def _fuga(df: pd.DataFrame, col: str, target: str, task: str, num: pd.Series | None) -> float | None:
    """Qué tan bien predice el objetivo la columna sola (pureza o |correlación|)."""
    data = df[[col, target]].dropna()
    n = len(data)
    if n < 30:
        return None
    if task == "classification":
        y = data[target].astype(str)
        baseline = y.value_counts(normalize=True).iloc[0]
        if baseline >= 0.9:
            return None
        groups = _grupos(data[col], num.loc[data.index] if num is not None else None)
        if groups.nunique() > max(20, n // 20):  # casi un valor por fila: eso es un ID, no una fuga
            return None
        purity = float(pd.crosstab(groups, y).max(axis=1).sum() / n)
        return purity if purity >= FUGA_PUREZA else None
    y = pd.to_numeric(data[target], errors="coerce")
    if num is None or y.isna().all():
        return None
    corr = abs(float(num.loc[data.index].corr(y)))
    return corr if np.isfinite(corr) and corr >= FUGA_CORR else None


def detectar_hallazgos(df: pd.DataFrame, target: str | None = None) -> list[Hallazgo]:
    """Problemas y decisiones pendientes, cada uno con su clase y sus opciones permitidas."""
    hallazgos: list[Hallazgo] = []
    n = len(df)
    task = dm.infer_task(df[target].dropna()) if target in df.columns else None

    dup = int(df.duplicated().sum())
    if dup:
        hallazgos.append(Hallazgo(
            "duplicados", "duplicados", "info", None,
            f"Hay {dup} filas repetidas exactamente; se quitan antes de partir para que ninguna fila de "
            "evaluación esté también en entrenamiento.",
            {"filas": dup},
        ))
    if target in df.columns and df[target].isna().any():
        k = int(df[target].isna().sum())
        hallazgos.append(Hallazgo(
            "sin_objetivo", "sin_objetivo", "info", target,
            f"{k} filas no tienen valor en «{target}»; no sirven para aprender y se descartan.",
            {"filas": k},
        ))

    atipicos: dict[str, int] = {}
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        num, invalidos = _numeric_view(s)
        frac_null = float(s.isna().mean()) if n else 0.0
        nunique = int(s.nunique(dropna=True))

        if nunique <= 1:
            hallazgos.append(Hallazgo(
                f"constante:{col}", "constante", "info", col,
                f"«{col}» tiene siempre el mismo valor; no aporta información y se descarta.",
            ))
            continue
        if _parece_id(col, s, num):
            hallazgos.append(Hallazgo(
                f"id:{col}", "identificador", "info", col,
                f"«{col}» parece un identificador (casi un valor distinto por fila); no generaliza y se descarta.",
            ))
            continue
        if frac_null > NULOS_ALTOS:
            hallazgos.append(Hallazgo(
                f"nulos_altos:{col}", "nulos_altos", "info", col,
                f"«{col}» está vacía en el {frac_null:.0%} de las filas; se descarta.",
                {"pct_nulos": round(100 * frac_null, 1)},
            ))
            continue
        if frac_null >= NULOS_MEDIOS:
            hallazgos.append(Hallazgo(
                f"nulos_medios:{col}", "nulos_medios", "tecnico", col,
                f"«{col}» está vacía en el {frac_null:.0%} de las filas.",
                {"pct_nulos": round(100 * frac_null, 1)},
                opciones=["imputar", "excluir"], por_defecto="imputar",
            ))
        if invalidos:
            hallazgos.append(Hallazgo(
                f"texto_en_numero:{col}", "texto_en_numero", "info", col,
                f"«{col}» es numérica pero tiene {invalidos} valores que no son números; se tratan como vacíos.",
                {"valores": invalidos},
            ))

        if num is not None:
            cent = _centinela(num)
            if cent is not None:
                valor, count = cent
                valor_txt = str(int(valor)) if valor.is_integer() else str(valor)
                hallazgos.append(Hallazgo(
                    f"centinela:{col}", "centinela", "negocio", col,
                    f"En «{col}» el valor {valor_txt} aparece en {count} filas y está separado del resto "
                    "de valores; puede ser un código de 'no se registró'.",
                    {"valor": valor, "filas": count},
                    opciones=["preguntar", "ignorar"], por_defecto="preguntar",
                ))
            v = num.dropna()
            if v.nunique() >= CENTINELA_MIN_DISTINTOS:
                q1, q3 = np.percentile(v, [25, 75])
                iqr = q3 - q1
                if iqr > 0:
                    out = int(((v < q1 - ATIPICOS_IQR * iqr) | (v > q3 + ATIPICOS_IQR * iqr)).sum())
                    if out >= max(1, ATIPICOS_MIN_FRAC * len(v)):
                        atipicos[col] = out
        else:
            escala = _escala_de(set(s.dropna().astype(str).unique()))
            if escala:
                hallazgos.append(Hallazgo(
                    f"orden:{col}", "orden", "negocio", col,
                    f"Los valores de «{col}» parecen tener un orden: {' < '.join(escala)}.",
                    {"orden": escala},
                    opciones=["preguntar", "ignorar"], por_defecto="preguntar",
                ))

        if task is not None:
            score = _fuga(df, col, target, task, num)
            if score is not None:
                medida = "acierta" if task == "classification" else "tiene correlación"
                hallazgos.append(Hallazgo(
                    f"fuga:{col}", "fuga", "negocio", col,
                    f"«{col}» por sí sola {medida} con «{target}» en un {score:.0%}: puede ser un dato que "
                    "solo se conoce después del resultado.",
                    {"puntaje": round(score, 4)},
                    # Siempre se pregunta: si se ignora una fuga, el modelo parece perfecto y no sirve.
                    opciones=["preguntar"], por_defecto="preguntar",
                ))

    if atipicos:
        detalle = ", ".join(f"«{c}» ({k})" for c, k in atipicos.items())
        hallazgos.append(Hallazgo(
            "atipicos", "atipicos", "tecnico", None,
            f"Hay valores muy alejados del resto en {detalle}.",
            {"columnas": atipicos},
            opciones=["recortar", "mantener"], por_defecto="recortar",
        ))

    if task == "classification":
        counts = df[target].dropna().astype(str).value_counts()
        if len(counts) >= 2 and counts.iloc[0] / counts.iloc[-1] >= dm.IMBALANCE_WARN_RATIO:
            hallazgos.append(Hallazgo(
                "desbalance", "desbalance", "info", target,
                f"Las clases de «{target}» están desbalanceadas ({counts.index[0]}: {counts.iloc[0]} vs "
                f"{counts.index[-1]}: {counts.iloc[-1]}); se tendrá en cuenta al entrenar.",
                {"mayor": int(counts.iloc[0]), "menor": int(counts.iloc[-1])},
            ))
    return hallazgos
