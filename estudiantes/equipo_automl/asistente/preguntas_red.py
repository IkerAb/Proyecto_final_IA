"""Preguntas a la red en lenguaje natural (fase D de usoRed, lado del LLM).

La persona escribe el caso con sus palabras («una flor con pétalo de 5 cm, ¿qué especie es?»).
El reparto de trabajo evita que el LLM toque los números de la red:

1. **Qwen interpreta**: saca de la frase los datos que pide el modelo (con la lista de columnas,
   tipos, opciones y rangos de la ficha) y la intención (predecir, recorrer un dato, preguntar por
   el modelo). La salida está acotada por un JSON Schema: las categorías solo pueden ser las de Train.
2. **El código comprueba** cada dato contra la cita que Qwen copia del mensaje: la cita tiene que
   estar en el mensaje y un número tiene que salir de ella (tal cual, en letra o con cambio de
   unidades, p. ej. 160 cm → 1.60). Lo comprobado se da al ``Predictor`` de ``uso_red``, que valida rangos, rellena lo
   que falte con valores típicos de Train y arma el vector exactamente como en el entrenamiento.
3. **La red responde**.
4. **Qwen explica** el resultado en 1 a 3 frases usando solo los números del resultado; si menciona
   otro número, se usa la frase fija del ``Predictor``. Los avisos se muestran siempre, aparte.

Sin Qwen (``INTAKE_LLM_PROVIDER`` distinto de ``ollama`` o Ollama apagado) se usan reglas: nombre de
la columna seguido de un número, o una categoría escrita tal cual.

La conversación guarda el **caso** (la fila) entre mensajes: «¿y si el pétalo midiera 6?» cambia
solo ese dato y compara con la respuesta anterior.
"""

from __future__ import annotations

import dataclasses
import json
import re
import unicodedata
from typing import Any

from asistente import decision
from asistente.decision import numeros_permitidos, numeros_verificados

INTENCIONES = ("predecir", "recorrer", "comparar", "explicar_modelo", "otro")
MAX_COLUMNAS = 120  # el contexto de Qwen crece con el tamaño del pedido
MAX_TURNOS_HISTORIAL = 4
MAX_TOKENS_INTERPRETAR = 1600  # tope; se ajusta al número de columnas
MAX_TOKENS_EXPLICAR = 220

# Cómo leer un valor según su tipo. Vale para cualquier dataset; de qué habla cada columna lo dice su
# 'significado' (ver asistente/significados.py).
GUIA_TIPOS = (
    "Cómo leer cada tipo de dato:\n"
    "- número decimal (medidas): se mide en una unidad; dedúcela por el rango_visto y convierte si la persona "
    "usa otra. Los números pueden venir en letra.\n"
    "- número entero (conteos): 'cuántos' o 'cuántas veces'; 'nunca' o 'ninguno' es 0.\n"
    "- número en escala corta (por ejemplo de 1 a 3): las palabras de frecuencia van de menor a mayor: nunca, "
    "a veces, casi siempre.\n"
    "- categoría sí/no: afirmar la acción es 'yes' o 'sí'; negarla es 'no'.\n"
    "- categoría de frecuencia: no < a veces < frecuentemente < siempre.\n"
    "- categoría de nombres: elige la opción que signifique lo mismo, aunque la persona use un sinónimo o una "
    "palabra regional.\n"
    "Un mensaje puede traer muchos datos: revisa cada frase separada por comas y no dejes ninguna."
)

SISTEMA_INTERPRETAR = (
    "Conviertes el mensaje de una persona en los datos que pide un modelo de predicción. La persona no "
    "sabe de modelos: habla de su caso con sus palabras, en español, aunque las columnas estén en otro "
    "idioma o abreviadas.\n"
    "Recibes 'datos_que_pide' (nombre de cada columna, tipo, opciones o rango y, a veces, su 'significado': "
    "úsalo para decidir a qué columna va cada dato), 'caso_actual' (datos que ya dio antes), 'conversacion_previa' y 'mensaje'.\n"
    "Devuelve:\n"
    "- intencion: 'predecir' si describe un caso, pide una predicción o cambia un dato del caso ('¿y si…?'); "
    "'recorrer' si pregunta cómo cambia la respuesta según un dato en general ('¿cómo influye la edad?'); "
    "'comparar' si compara grupos o pregunta qué categoría/rango tiene más o menos de un resultado ('¿qué género tiene más obesidad?'); "
    "'explicar_modelo' si pregunta qué predice el modelo o qué tan bueno es; 'otro' para lo demás.\n"
    "- datos: una entrada SOLO por cada dato que dice ESTE mensaje. Si el mensaje no habla de una columna, "
    "NO la incluyas; no copies el caso_actual ni inventes valores típicos.\n"
    "  cita: las palabras EXACTAS del mensaje de donde sale el dato, copiadas tal cual, lo más cortas posible.\n"
    "  columna: nombre exacto. valor: en las unidades de la columna (mira rango_visto) y, en categorías, "
    "la opción de la lista que corresponda.\n"
    "- columna: para 'recorrer' o 'comparar', la columna de la que pregunta; si no, null.\n"
    "- clases_objetivo: para 'comparar', lista de clases objetivo mencionadas; si no, [].\n"
    "Cada cita habla de una sola cosa: 'no hago dieta' no dice nada sobre otras columnas.\n"
    "Ejemplo (columnas Smoker yes/no, Pet yes/no, Height en metros, Sex Female/Male): "
    "'soy hombre, mido 172 cm y no fumo' → datos: [{cita 'hombre', columna Sex, valor Male}, "
    "{cita '172 cm', columna Height, valor 1.72}, {cita 'no fumo', columna Smoker, valor no}]\n"
    + GUIA_TIPOS
)

SISTEMA_EXPLICAR = (
    "Explicas a una persona sin conocimientos técnicos lo que respondió su modelo de predicción.\n"
    "Reglas: español sencillo, 1 a 3 frases; usa SOLO los números de 'resultado' y 'antes' (probabilidades "
    "en %); di qué tan seguro está el modelo; si hay 'antes', di qué cambió respecto a la respuesta anterior; "
    "no repitas la lista de avisos ni de supuestos (se muestran aparte); no hables de vectores ni de capas.\n"
    "Devuelve SOLO JSON: {\"respuesta\": \"...\"}."
)

ESQUEMA_EXPLICAR: dict[str, Any] = {
    "type": "object",
    "properties": {"respuesta": {"type": "string"}},
    "required": ["respuesta"],
}

NOTA_CAUSA = "_Esto muestra cómo reacciona el modelo con el resto del caso fijo; no prueba que en la realidad pase lo mismo._"


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _norm(texto: Any) -> str:
    s = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[_\-]+", " ", s).split())


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _usa_qwen() -> bool:
    return decision.resolve_provider() == "ollama" and decision.ollama_healthy()


def ejemplo_de_pregunta(esquema: dict[str, Any]) -> str:
    """Una frase de ejemplo con 2 o 3 datos del modelo, para orientar a la persona."""
    partes = []
    for e in esquema.get("entradas", [])[:3]:
        if e["tipo"] == "numerica":
            partes.append(f"{e['nombre']} {_fmt(e.get('mediana', e.get('relleno')))}")
        elif e["tipo"] == "categoria":
            partes.append(f"{e['nombre']} {e['relleno']}")
    objetivo = esquema.get("objetivo") or "el resultado"
    return f"«con {', '.join(partes)}, ¿qué {objetivo} tendría?»" if partes else "«¿qué respondería para este caso?»"


def ejemplos_preguntas(esquema: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Devuelve 3 ejemplos adaptados al modelo cargado: predecir, comparar y qué pasaría si."""
    if not esquema or not esquema.get("entradas"):
        return [
            ("Predecir caso", "Carga primero un modelo para probar un caso."),
            ("Comparar grupos", "Carga primero un modelo para comparar grupos."),
            ("¿Cómo influye un dato?", "Carga primero un modelo para variar una entrada."),
        ]
    entradas = esquema["entradas"]
    pred_txt = ejemplo_de_pregunta(esquema).strip("«»")
    cat = next((e for e in entradas if e.get("tipo") == "categoria"), entradas[0])
    num = next((e for e in entradas if e.get("tipo") == "numerica"), entradas[0])
    clases = list(esquema.get("clases") or [])
    objetivo = str(esquema.get("objetivo") or "el objetivo")
    if clases:
        obes = [c for c in clases if "obes" in _norm(c)]
        cls_ej = "obesidad" if obes else str(clases[-1])
        cmp_txt = f"¿Cuál {cat['nombre']} tiene más {cls_ej}?"
    else:
        cmp_txt = f"¿Cuál {cat['nombre']} tiene mayor {objetivo}?"
    sim_txt = f"¿Cómo cambia según {num['nombre']}?"
    return [
        ("Predecir caso", pred_txt),
        ("Comparar grupos", cmp_txt),
        ("¿Cómo influye un dato?", sim_txt),
    ]


def saludo(predictor: Any) -> str:
    """Genera el mensaje de bienvenida contextualizado con ejemplos reales del modelo activo."""
    if predictor is None:
        return "Carga un modelo arriba y luego cuéntame el caso con tus palabras."
    if predictor.tipo != "tabular":
        return "Este modelo es de imágenes: usa el formulario de imagen de abajo."
    esquema = predictor.esquema()
    nombres = ", ".join(e["nombre"] for e in esquema["entradas"])
    ejs = ejemplos_preguntas(esquema)
    return (
        f"Puedo ayudarte con **3 tipos de preguntas** sobre este modelo ({nombres}):\n"
        f"- **Predecir un caso:** «{ejs[0][1]}»\n"
        f"- **Comparar grupos (Train + red):** «{ejs[1][1]}»\n"
        f"- **Variar un dato:** «{ejs[2][1]}»\n\n"
        "Lo que no indiques al predecir se rellena con un valor típico de Train."
    )


# ---------------------------------------------------------------------------
# 1. Interpretar el mensaje
# ---------------------------------------------------------------------------


def _esquema_interpretar(entradas: list[dict[str, Any]], clases: list[str] | None = None) -> dict[str, Any]:
    nombres = [e["nombre"] for e in entradas]
    dato = {
        "type": "object",
        "properties": {
            "cita": {"type": "string"},
            "columna": {"type": "string", "enum": nombres},
            "valor": {"type": ["number", "string"]},
        },
        "required": ["cita", "columna", "valor"],
    }
    extra_cls: dict[str, Any] = (
        {"type": "array", "items": {"type": "string", "enum": list(clases)}}
        if clases
        else {"type": "array", "items": {"type": "string"}}
    )
    return {
        "type": "object",
        "properties": {
            "intencion": {"type": "string", "enum": list(INTENCIONES)},
            "columna": {"type": ["string", "null"], "enum": [*nombres, None]},
            "clases_objetivo": extra_cls,
            "datos": {"type": "array", "items": dato, "maxItems": len(nombres)},
        },
        "required": ["intencion", "columna", "datos"],
    }


def _describir_entradas(entradas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for e in entradas:
        d: dict[str, Any] = {"nombre": e["nombre"], "tipo": e["tipo"]}
        if e.get("descripcion"):
            d["significado"] = e["descripcion"]
        if e["tipo"] == "categoria":
            d["opciones"] = e["categorias"][:30]
        elif e["tipo"] == "numerica" and "min" in e:
            d["rango_visto"] = [e["min"], e["max"]]
        elif e["tipo"] == "fecha":
            d["formato"] = "aaaa-mm-dd"
        out.append(d)
    return out


def interpretar_con_qwen(mensaje: str, entradas: list[dict[str, Any]], caso: dict[str, Any],
                         historial: list[dict[str, Any]] | None, clases: list[str] | None = None) -> dict[str, Any]:
    """Solicita al LLM local la intención, columna objetivo y valores citados literalmente."""
    previos = [m for m in (historial or []) if m.get("role") == "user"][-MAX_TURNOS_HISTORIAL:]
    payload_user: dict[str, Any] = {
        "datos_que_pide": _describir_entradas(entradas),
        "caso_actual": caso,
        "conversacion_previa": [str(m.get("content"))[:300] for m in previos],
        "mensaje": mensaje[:1000],
    }
    if clases:
        payload_user["clases_del_objetivo"] = list(clases)
    user = json.dumps(payload_user, ensure_ascii=False, default=str)
    out, _ = decision._llamar_ollama(SISTEMA_INTERPRETAR, user, _esquema_interpretar(entradas, clases),
                                     max_tokens=min(MAX_TOKENS_INTERPRETAR, 200 + 40 * len(entradas)))
    if not isinstance(out, dict) or not out:
        return {}
    valores: dict[str, Any] = {}
    citas: dict[str, str] = {}
    for d in out.get("datos") or []:
        if isinstance(d, dict) and d.get("columna") not in valores:
            valores[d.get("columna")] = d.get("valor")
            citas[d.get("columna")] = str(d.get("cita") or "")
    return {
        "intencion": out.get("intencion"),
        "columna": out.get("columna"),
        "clases_objetivo": out.get("clases_objetivo") or [],
        "valores": valores,
        "citas": citas,
    }


_RECORRER = re.compile(r"como (cambia|influye|afecta|varia)|segun|depende|influye|afecta")
_COMPARAR = re.compile(
    r"\bcual(?:es)?\b.*\b(?:mas|menos|mayor|menor)\b|"
    r"\bcompar|"
    r"\bquien(?:es)?\b.*\b(?:mas|menos|mayor|menor)\b|"
    r"\b(?:mas|menos)\s+(?:probable|propens|riesgo|casos|frecuente)|"
    r"\b(?:a\s+)?que\s+\w+(?:\s+\w+)?\s+(?:tiene|tienen|hay|presenta|presentan)\s+(?:mas|menos|mayor|menor)\b"
)
_MODELO = re.compile(r"que tan (bueno|confiable|seguro)|que predice|que hace el modelo|acierta|precision")

_ALIAS_COLUMNAS: dict[str, tuple[str, ...]] = {
    "genero": ("gender", "sex", "genero", "sexo"),
    "sexo": ("sex", "gender", "sexo", "genero"),
    "edad": ("age", "edad", "anos"),
    "peso": ("weight", "peso", "mass"),
    "altura": ("height", "altura", "estatura"),
    "estatura": ("height", "estatura", "altura"),
    "pais": ("country", "entity", "nation", "pais"),
    "paises": ("country", "entity", "nation", "pais"),
    "ano": ("year", "ano", "anio"),
    "anio": ("year", "anio", "ano"),
    "ingreso": ("income", "salary", "ingreso", "salario", "pib", "gdp"),
    "ingresos": ("income", "salary", "ingreso", "salario", "pib", "gdp"),
    "salario": ("salary", "income", "salario", "ingreso"),
    "fuma": ("smoke", "smoker", "smoking", "fuma"),
    "fumador": ("smoke", "smoker", "smoking", "fuma"),
    "region": ("region", "area", "zone"),
    "transporte": ("trans", "mtrans", "transport", "transporte"),
}

_CLASES_ES_ALIAS: dict[str, tuple[str, ...]] = {
    "sobrepeso": ("overweight",),
    "obesidad": ("obes",),
    "obeso": ("obes",),
    "obesa": ("obes",),
    "obesos": ("obes",),
    "normal": ("normal",),
    "saludable": ("normal",),
    "insuficiente": ("insufficient", "under"),
    "delgado": ("insufficient", "under"),
    "delgada": ("insufficient", "under"),
    "bajo": ("insufficient", "under"),
}


def _resolver_columna(texto_norm: str, entradas: list[dict[str, Any]]) -> str | None:
    por_norm = {_norm(e["nombre"]): e["nombre"] for e in entradas}
    for n_col, orig in por_norm.items():
        if re.search(rf"\b{re.escape(n_col)}\b", texto_norm):
            return orig
    toks = [t for t in texto_norm.split() if len(t) >= 3]
    for tok in toks:
        cands = _ALIAS_COLUMNAS.get(tok, (tok,) if len(tok) >= 4 else ())
        for cand in cands:
            for n_col, orig in por_norm.items():
                if cand == n_col or (len(cand) >= 4 and cand in n_col):
                    return orig
    return None


def _clases_mencionadas(texto_norm: str, clases: list[str] | None) -> list[str]:
    if not clases:
        return []
    toks = [t for t in re.split(r"[^a-z0-9]+", texto_norm) if t]
    stems: list[str] = []
    for tok in toks:
        if tok in _CLASES_ES_ALIAS:
            stems.extend(_CLASES_ES_ALIAS[tok])
        elif len(tok) >= 4 and tok not in {"cual", "cuales", "como", "tiene", "tienen", "para", "sobre", "menos", "mayor", "menor"}:
            stems.append(tok[:4])
            stems.append(tok)
    elegidas: list[str] = []
    for c in clases:
        cn = _norm(c)
        if any(st in cn for st in stems) or (len(cn) >= 2 and re.search(rf"\b{re.escape(cn)}\b", texto_norm)):
            elegidas.append(c)
    return elegidas


def interpretar_con_reglas(
    mensaje: str, entradas: list[dict[str, Any]], clases: list[str] | None = None
) -> dict[str, Any]:
    """Respaldo sin LLM: reglas para predecir, recorrer y comparar grupos (con alias ES↔EN)."""
    texto = _norm(mensaje)
    valores: dict[str, Any] = {}
    mencionadas = []
    for e in entradas:
        nombre = _norm(e["nombre"])
        if re.search(rf"\b{re.escape(nombre)}\b", texto):
            mencionadas.append(e["nombre"])
        if e["tipo"] == "categoria":
            for cat in e["categorias"]:
                if re.search(rf"(?<![\w.]){re.escape(_norm(cat))}(?![\w.])", texto):
                    valores[e["nombre"]] = cat
                    break
        elif e["tipo"] == "numerica":
            m = re.search(rf"\b{re.escape(nombre)}\b\s*(?:=|:|de|es|en|igual a|a)?\s*(-?\d+(?:[.,]\d+)?)", texto)
            if m:
                valores[e["nombre"]] = float(m.group(1).replace(",", "."))
        else:
            m = re.search(rf"\b{re.escape(nombre)}\b\D{{0,15}}(\d{{4}}-\d{{1,2}}-\d{{1,2}})", texto)
            if m:
                valores[e["nombre"]] = m.group(1)

    col_resuelta = mencionadas[0] if mencionadas else _resolver_columna(texto, entradas)
    if _COMPARAR.search(texto):
        return {
            "intencion": "comparar",
            "columna": col_resuelta,
            "clases_objetivo": _clases_mencionadas(texto, clases),
            "valores": valores,
        }
    if _RECORRER.search(texto) and col_resuelta:
        return {"intencion": "recorrer", "columna": col_resuelta, "valores": valores}
    if _MODELO.search(texto) and not valores:
        return {"intencion": "explicar_modelo", "columna": None, "valores": {}}
    return {"intencion": "predecir" if valores else "otro", "columna": None, "valores": valores}


_UNIDADES = ("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
             "dieciseis diecisiete dieciocho diecinueve veinte veintiuno veintidos veintitres veinticuatro "
             "veinticinco veintiseis veintisiete veintiocho veintinueve").split()
_PALABRAS = {p: i for i, p in enumerate(_UNIDADES)} | {"un": 1, "una": 1, "veintiun": 21}
_DECENAS = {p: 10 * i for i, p in enumerate("treinta cuarenta cincuenta sesenta setenta ochenta noventa".split(), 3)}
_CENTENAS = {"cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300, "cuatrocientos": 400,
             "quinientos": 500}
_LIBRAS = re.compile(r"\b(libras?|lbs?|pounds?)\b")
_CERO = re.compile(r"\b(nunca|jamas|ningun[oa]?|cero|never|none)\b")
_ANIOS = re.compile(r"\b(anos?|years?)\b")
_MESES = re.compile(r"(?<![a-z])(mes|meses|months?)(?![a-z])")
_NO_SABE = re.compile(r"\bno (se|recuerdo|estoy segur[oa])\b|\b(don t|do not) know\b")


def _numeros_de(cita: str) -> list[float]:
    """Números de la cita en orden, escritos con cifras o en letra («treinta y dos», «uno setenta»)."""
    fichas = re.findall(r"\d+(?:[.,]\d+)?|[a-z]+", _norm(cita))
    out: list[float] = []
    i = 0
    while i < len(fichas):
        t = fichas[i]
        if t[0].isdigit():
            out.append(float(t.replace(",", ".")))
            i += 1
            continue
        total, hay = 0, False
        if t in _CENTENAS:
            total, hay, i = _CENTENAS[t], True, i + 1
        if i < len(fichas) and fichas[i] in _DECENAS:
            total, hay, i = total + _DECENAS[fichas[i]], True, i + 1
            if i + 1 < len(fichas) and fichas[i] == "y" and 0 < _PALABRAS.get(fichas[i + 1], 0) < 10:
                total, i = total + _PALABRAS[fichas[i + 1]], i + 2
        elif i < len(fichas) and fichas[i] in _PALABRAS:
            total, hay, i = total + _PALABRAS[fichas[i]], True, i + 1
        if hay:
            out.append(float(total))
        else:
            i += 1
    return out


def _numero_respaldado(x: float, cita: str, e: dict[str, Any]) -> bool:
    """``True`` si ``x`` sale de la cita: tal cual, convirtiendo unidades o por una clave del significado."""
    numeros = _numeros_de(cita)
    igual = lambda a: abs(x - a) <= 1e-6  # noqa: E731
    if any(igual(n) for n in numeros):
        return True
    if x == 0 and _CERO.search(_norm(cita)):  # «nunca ha llamado»
        return True
    # «dos años» en una columna que va en meses
    if (_ANIOS.search(_norm(cita)) and _MESES.search(_norm(f"{e.get('nombre', '')} {e.get('descripcion', '')}"))
            and any(igual(12 * n) for n in numeros)):
        return True
    # Claves que explica el significado («1 nunca, 2 a veces, 3 siempre»): «siempre» respalda un 3
    for codigo, etiqueta in re.findall(r"(\d+)\s*=?\s+([^\d,;()]+)", str(e.get("descripcion") or "")):
        frase = _norm(etiqueta).strip(" .")
        if frase and igual(float(codigo)) and re.search(rf"(?<!\w){re.escape(frase)}(?!\w)", _norm(cita)):
            return True
    if _LIBRAS.search(_norm(cita)) and any(abs(x - 0.45359237 * n) <= 0.51 for n in numeros):
        return True
    if "min" not in e or not e["min"] <= x <= e["max"]:
        return False
    # «1 metro 70» / «uno setenta» → 1.70
    if any(b < 100 and igual(a + b / 100) for a, b in zip(numeros, numeros[1:])):
        return True
    # 160 cm → 1.60: solo si lo escrito no cabe en el rango de la columna y lo convertido sí
    return any(not e["min"] <= n <= e["max"] and igual(n * f) for n in numeros for f in (0.01, 100, 0.001, 1000))


def _de_libras(x: float, cita: str, e: dict[str, Any]) -> float:
    """Qwen a veces copia las libras tal cual en una columna de kilos: si así no cabe y convertido sí."""
    kilos = round(0.45359237 * x, 2)
    if _LIBRAS.search(_norm(cita)) and "min" in e and not e["min"] <= x <= e["max"] and e["min"] <= kilos <= e["max"]:
        return kilos
    return x


def _cita_en(cita: str, mensaje: str) -> bool:
    """La cita está en el mensaje, en palabras completas, y dice algo más que «sí» o «no»."""
    c = _norm(cita).strip(" .,;:!?¿¡\"'")
    if not c or c in {"no", "si", "yes"}:
        return False
    return re.search(rf"(?<!\w){re.escape(c)}(?!\w)", _norm(mensaje)) is not None


def _aterrizar(valores: dict[str, Any], mensaje: str, entradas: list[dict[str, Any]],
               citas: dict[str, str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """Deja solo los valores que salen del mensaje.

    Con ``citas`` (Qwen), cada dato se comprueba contra las palabras que Qwen copió: así valen
    «mujer» → ``Female`` o «160 cm» → 1.60. Sin ellas (reglas), el valor debe estar escrito tal cual.
    """
    por_nombre = {e["nombre"]: e for e in entradas}
    aceptados, descartados = {}, []
    for col, v in (valores or {}).items():
        e = por_nombre.get(col)
        if e is None or v is None or (isinstance(v, str) and not v.strip()):
            continue
        cita = mensaje if citas is None else citas.get(col, "")
        if citas is not None and (not _cita_en(cita, mensaje) or _NO_SABE.search(_norm(cita))):
            descartados.append(col)
            continue
        if e["tipo"] == "numerica":
            try:
                x = float(str(v).replace(",", "."))
            except ValueError:
                descartados.append(col)
                continue
            if _numero_respaldado(x, cita, e):
                x = _de_libras(x, cita, e)
                aceptados[col] = int(x) if x.is_integer() and e.get("entero") else x
            else:
                descartados.append(col)
        elif e["tipo"] == "categoria":
            cat = str(v)
            fichas = [t for t in _norm(cat).split() if len(t) >= 3] or [_norm(cat)]
            if cat in e["categorias"] and (citas is not None or any(t in _norm(mensaje) for t in fichas)):
                aceptados[col] = cat
            else:
                descartados.append(col)
        else:
            anio = re.search(r"\d{4}", str(v))
            if anio and anio.group(0) in cita:
                aceptados[col] = str(v)
            else:
                descartados.append(col)
    return aceptados, descartados


# ---------------------------------------------------------------------------
# 2-4. Predecir y explicar
# ---------------------------------------------------------------------------


def _resultado(pred: Any) -> dict[str, Any]:
    if pred.tarea == "classification":
        top = dict(list((pred.probabilidades or {}).items())[:3])
        return {"respuesta_del_modelo": pred.clase, "probabilidad": top.get(pred.clase), "confianza": pred.confianza,
                "otras_opciones": top, "acierto_en_test_cuando_dice_esto": pred.precision_test}
    return {"valor_predicho": round(pred.valor, 4),
            "rango_probable": [round(x, 4) for x in pred.rango] if pred.rango else None}


def _explicar(mensaje: str, pred: Any, antes: Any, objetivo: str | None, usar_qwen: bool) -> tuple[str, dict[str, Any], bool]:
    """``(texto, meta, es_frase_fija)``."""
    fija = dataclasses.replace(pred, avisos=[]).resumen()
    if not usar_qwen:
        return fija, {"provider": "reglas"}, True
    pedido = {"pregunta": mensaje[:500], "objetivo": objetivo, "resultado": _resultado(pred),
              "antes": _resultado(antes) if antes is not None else None}
    try:
        out, model = decision._llamar_ollama(SISTEMA_EXPLICAR, json.dumps(pedido, ensure_ascii=False, default=str),
                                             ESQUEMA_EXPLICAR, max_tokens=MAX_TOKENS_EXPLICAR)
    except Exception as exc:  # noqa: BLE001 - cualquier fallo de Qwen cae a la frase fija
        return fija, {"provider": "reglas", "error": type(exc).__name__}, True
    texto = str(out.get("respuesta") or "").strip()
    if not texto or not numeros_verificados(texto, numeros_permitidos(pedido)):
        return fija, {"provider": "ollama", "model": model, "explicacion_descartada": True}, True
    return texto, {"provider": "ollama", "model": model}, False


def _pie(pred: Any, caso: dict[str, Any], entendido: dict[str, str] | None = None) -> str:
    supuestos = [a.columna for a in pred.avisos if a.tipo == "faltante"]
    otros = [a.mensaje for a in pred.avisos if a.tipo != "faltante"]
    lineas = []
    dados = ", ".join(f"{k} = {_fmt(v)}" for k, v in caso.items())
    if entendido:
        pares = "; ".join(f"«{cita}» → {col} = {_fmt(caso[col])}" for col, cita in entendido.items())
        lineas.append(f"_Esto entendí de tu mensaje (corrígeme si algo no cuadra): {pares}._")
    if dados:
        lineas.append(f"_Datos del caso: {dados}._")
    if supuestos:
        lineas.append(f"_Supuse con valores típicos de Train: {', '.join(supuestos)} (dímelos si los sabes)._")
    lineas += [f"⚠️ {m}" for m in otros]
    return "\n\n".join(lineas)


def responder(mensaje: str, predictor: Any, caso: dict[str, Any] | None = None,
              historial: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Una vuelta: ``{"respuesta", "caso", "intencion", "llm"}``. ``caso`` son los datos ya dados."""
    caso = dict(caso or {})
    mensaje = (mensaje or "").strip()
    if predictor is None:
        return {"respuesta": "Primero carga un modelo (botón «Usar el modelo recién entrenado» o abre uno exportado).",
                "caso": caso, "intencion": "otro", "llm": {}}
    if predictor.tipo != "tabular":
        return {"respuesta": saludo(predictor), "caso": caso, "intencion": "otro", "llm": {}}
    if not mensaje:
        return {"respuesta": saludo(predictor), "caso": caso, "intencion": "otro", "llm": {}}

    esquema = predictor.esquema()
    entradas = esquema["entradas"][:MAX_COLUMNAS]
    clases = list(esquema.get("clases") or [])
    usar_qwen = _usa_qwen()
    meta: dict[str, Any] = {"provider": "ollama" if usar_qwen else "reglas"}
    interp: dict[str, Any] = {}
    if usar_qwen:
        try:
            interp = interpretar_con_qwen(mensaje, entradas, caso, historial, clases)
        except Exception as exc:  # noqa: BLE001
            meta = {"provider": "reglas", "error": type(exc).__name__}
    if not interp:
        interp = interpretar_con_reglas(mensaje, entradas, clases)
    citas = interp.get("citas")  # solo las trae Qwen
    valores, descartados = _aterrizar(interp.get("valores") or {}, mensaje, entradas, citas)
    if descartados:
        meta["valores_descartados"] = descartados
    intencion = interp.get("intencion") if interp.get("intencion") in INTENCIONES else "predecir"
    if intencion == "otro" and valores:
        intencion = "predecir"

    if intencion == "explicar_modelo":
        from uso_red.ui import describir

        return {"respuesta": describir(predictor), "caso": caso, "intencion": intencion, "llm": meta}

    if intencion == "comparar":
        nombres = [e["nombre"] for e in entradas]
        columna = interp.get("columna")
        if columna not in nombres:
            columna = _resolver_columna(_norm(mensaje), entradas)
        if not columna:
            return {
                "respuesta": f"¿Sobre qué columna quieres comparar grupos? Puedo comparar: {', '.join(nombres)}.",
                "caso": caso,
                "intencion": intencion,
                "llm": meta,
            }
        clases_cand = [c for c in (interp.get("clases_objetivo") or []) if c in clases]
        if not clases_cand and clases:
            clases_cand = _clases_mencionadas(_norm(mensaje), clases)
        if clases and not clases_cand:
            if len(clases) == 2:
                clases_cand = [clases[1]]
            else:
                return {
                    "respuesta": f"¿Qué resultado quieres comparar para «{columna}»? Opciones: {', '.join(clases)}.",
                    "caso": caso,
                    "intencion": intencion,
                    "llm": meta,
                }
        try:
            res_cmp = predictor.comparar_grupos(columna, clases_cand or None)
        except ValueError as exc:
            return {"respuesta": str(exc), "caso": caso, "intencion": intencion, "llm": meta}
        texto_cmp = predictor.resumir_comparacion(res_cmp, clases_cand or None)
        return {"respuesta": texto_cmp, "caso": caso, "intencion": intencion, "llm": meta}

    if intencion == "recorrer":
        columna = interp.get("columna")
        nombres = [e["nombre"] for e in entradas]
        if columna not in nombres:
            columna = _resolver_columna(_norm(mensaje), entradas)
        if not columna:
            return {"respuesta": f"¿De qué dato quieres ver el efecto? Puedo recorrer: {', '.join(nombres)}.",
                    "caso": caso, "intencion": intencion, "llm": meta}
        caso = {**caso, **valores}
        try:
            tabla = predictor.barrido(caso, columna)
        except ValueError as exc:
            return {"respuesta": str(exc), "caso": caso, "intencion": intencion, "llm": meta}
        texto = predictor.resumir_barrido(tabla, columna)
        if not caso:
            texto += "\n\n_Lo calculé con un caso típico de Train; si me das tu caso, lo recorro con tus datos._"
        return {"respuesta": f"{texto}\n\n{NOTA_CAUSA}", "caso": caso, "intencion": intencion, "llm": meta}

    if intencion == "otro" or (not valores and not caso):
        return {"respuesta": "No encontré datos ni una comparación clara en tu mensaje. " + saludo(predictor),
                "caso": caso, "intencion": "otro", "llm": meta}

    antes = predictor.predecir(caso) if caso and valores else None
    caso = {**caso, **valores}
    pred = predictor.predecir(caso)
    # Sin datos nuevos no hay nada que explicar: se repite la frase fija y se dice por qué.
    texto, meta_exp, es_fija = _explicar(mensaje, pred, antes, esquema.get("objetivo"),
                                         bool(valores) and usar_qwen and meta["provider"] == "ollama")
    meta.update({k: v for k, v in meta_exp.items() if k != "provider"})
    if not valores:
        texto = f"No saqué ningún dato nuevo de tu mensaje, así que el caso sigue igual. {texto}"
    if antes is not None and es_fija:
        previo = antes.clase if antes.tarea == "classification" else _fmt(antes.valor)
        texto += f"\n\n_Antes del cambio decía: {previo}._"
    entendido = {col: citas[col] for col in valores} if citas else None
    pie = _pie(pred, caso, entendido)
    return {"respuesta": texto + (f"\n\n{pie}" if pie else ""), "caso": caso, "intencion": intencion, "llm": meta}
