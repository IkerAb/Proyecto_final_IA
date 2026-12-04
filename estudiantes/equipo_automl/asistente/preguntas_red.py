"""Preguntas a la red en lenguaje natural (fase D de usoRed, lado del LLM).

La persona escribe el caso con sus palabras («una flor con pétalo de 5 cm, ¿qué especie es?»).
El reparto de trabajo evita que el LLM toque los números de la red:

1. **Qwen interpreta**: saca de la frase los datos que pide el modelo (con la lista de columnas,
   tipos, opciones y rangos de la ficha) y la intención (predecir, recorrer un dato, preguntar por
   el modelo). La salida está acotada por un JSON Schema: las categorías solo pueden ser las de Train.
2. **El código comprueba** que cada valor salga de verdad del mensaje (un número que la persona no
   escribió se descarta) y se los da al ``Predictor`` de ``uso_red``, que valida rangos, rellena lo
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

INTENCIONES = ("predecir", "recorrer", "explicar_modelo", "otro")
MAX_COLUMNAS = 40
MAX_TURNOS_HISTORIAL = 4
MAX_TOKENS_INTERPRETAR = 400
MAX_TOKENS_EXPLICAR = 220

SISTEMA_INTERPRETAR = (
    "Conviertes el mensaje de una persona en los datos que pide un modelo de predicción. La persona no "
    "sabe de modelos: habla de su caso con sus palabras, en español, aunque las columnas estén en otro idioma.\n"
    "Recibes 'datos_que_pide' (nombre de cada columna, tipo, opciones o rango), 'caso_actual' (datos que ya "
    "dio antes), 'conversacion_previa' y 'mensaje'.\n"
    "Devuelve:\n"
    "- intencion: 'predecir' si describe un caso, pide una predicción o cambia un dato del caso ('¿y si…?'); "
    "'recorrer' si pregunta cómo cambia la respuesta según un dato en general ('¿cómo influye la edad?'); "
    "'explicar_modelo' si pregunta qué predice el modelo o qué tan bueno es; 'otro' para lo demás.\n"
    "- valores: SOLO los datos que la persona dice en ESTE mensaje, con el nombre exacto de la columna y en "
    "sus unidades; para categorías, la opción de la lista que corresponda. null en todo lo que no diga. "
    "No copies el caso_actual ni inventes valores típicos.\n"
    "- columna: para 'recorrer', la columna de la que pregunta; si no, null.\n"
    "Ejemplos (columnas sepal_length, petal_length):\n"
    "'una flor con sépalo de 5.1 y pétalo de 1.4' → predecir, sepal_length 5.1, petal_length 1.4\n"
    "'¿y si el pétalo midiera 6?' → predecir, petal_length 6\n"
    "'¿cómo cambia según el largo del pétalo?' → recorrer, columna petal_length\n"
    "'¿qué tan confiable es el modelo?' → explicar_modelo"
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


def saludo(predictor: Any) -> str:
    if predictor is None:
        return "Carga un modelo arriba y luego cuéntame el caso con tus palabras."
    if predictor.tipo != "tabular":
        return "Este modelo es de imágenes: usa el formulario de imagen de abajo."
    esquema = predictor.esquema()
    nombres = ", ".join(e["nombre"] for e in esquema["entradas"])
    return (f"Cuéntame el caso con tus palabras y le pregunto a la red. Por ejemplo: {ejemplo_de_pregunta(esquema)}\n\n"
            f"Datos que usa el modelo: {nombres}. Lo que no me digas lo relleno con un valor típico y te aviso.")


# ---------------------------------------------------------------------------
# 1. Interpretar el mensaje
# ---------------------------------------------------------------------------


def _esquema_interpretar(entradas: list[dict[str, Any]]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for e in entradas:
        if e["tipo"] == "numerica":
            props[e["nombre"]] = {"type": ["number", "null"]}
        elif e["tipo"] == "categoria":
            props[e["nombre"]] = {"type": ["string", "null"], "enum": [*e["categorias"], None]}
        else:
            props[e["nombre"]] = {"type": ["string", "null"]}
    nombres = [e["nombre"] for e in entradas]
    return {
        "type": "object",
        "properties": {
            "intencion": {"type": "string", "enum": list(INTENCIONES)},
            "columna": {"type": ["string", "null"], "enum": [*nombres, None]},
            "valores": {"type": "object", "properties": props, "required": list(props)},
        },
        "required": ["intencion", "columna", "valores"],
    }


def _describir_entradas(entradas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for e in entradas:
        d: dict[str, Any] = {"nombre": e["nombre"], "tipo": e["tipo"]}
        if e["tipo"] == "categoria":
            d["opciones"] = e["categorias"][:30]
        elif e["tipo"] == "numerica" and "min" in e:
            d["rango_visto"] = [e["min"], e["max"]]
        elif e["tipo"] == "fecha":
            d["formato"] = "aaaa-mm-dd"
        out.append(d)
    return out


def interpretar_con_qwen(mensaje: str, entradas: list[dict[str, Any]], caso: dict[str, Any],
                         historial: list[dict[str, Any]] | None) -> dict[str, Any]:
    previos = [m for m in (historial or []) if m.get("role") == "user"][-MAX_TURNOS_HISTORIAL:]
    user = json.dumps({
        "datos_que_pide": _describir_entradas(entradas),
        "caso_actual": caso,
        "conversacion_previa": [str(m.get("content"))[:300] for m in previos],
        "mensaje": mensaje[:1000],
    }, ensure_ascii=False, default=str)
    out, _ = decision._llamar_ollama(SISTEMA_INTERPRETAR, user, _esquema_interpretar(entradas),
                                     max_tokens=MAX_TOKENS_INTERPRETAR)
    return out if isinstance(out, dict) else {}


_RECORRER = re.compile(r"como (cambia|influye|afecta|varia)|segun|depende|influye|afecta")
_MODELO = re.compile(r"que tan (bueno|confiable|seguro)|que predice|que hace el modelo|acierta|precision")


def interpretar_con_reglas(mensaje: str, entradas: list[dict[str, Any]]) -> dict[str, Any]:
    """Respaldo sin LLM: «columna = 5», «columna 5», «columna: 5» y categorías escritas tal cual."""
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
    if _RECORRER.search(texto) and mencionadas:
        return {"intencion": "recorrer", "columna": mencionadas[0], "valores": valores}
    if _MODELO.search(texto) and not valores:
        return {"intencion": "explicar_modelo", "columna": None, "valores": {}}
    return {"intencion": "predecir" if valores else "otro", "columna": None, "valores": valores}


def _aterrizar(valores: dict[str, Any], mensaje: str, entradas: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Deja solo los valores que salen del mensaje: Qwen a veces rellena datos que nadie dijo."""
    por_nombre = {e["nombre"]: e for e in entradas}
    texto = _norm(mensaje)
    numeros = {float(m.replace(",", ".")) for m in re.findall(r"-?\d+(?:[.,]\d+)?", mensaje)}
    aceptados, descartados = {}, []
    for col, v in (valores or {}).items():
        e = por_nombre.get(col)
        if e is None or v is None or (isinstance(v, str) and not v.strip()):
            continue
        if e["tipo"] == "numerica":
            try:
                x = float(v)
            except (TypeError, ValueError):
                descartados.append(col)
                continue
            if any(abs(x - n) <= 1e-6 for n in numeros):
                aceptados[col] = int(x) if x.is_integer() and e.get("entero") else x
            else:
                descartados.append(col)
        elif e["tipo"] == "categoria":
            cat = str(v)
            fichas = [t for t in _norm(cat).split() if len(t) >= 3] or [_norm(cat)]
            if cat in e["categorias"] and any(t in texto for t in fichas):
                aceptados[col] = cat
            else:
                descartados.append(col)
        else:
            anio = re.search(r"\d{4}", str(v))
            if anio and anio.group(0) in mensaje:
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


def _pie(pred: Any, caso: dict[str, Any]) -> str:
    supuestos = [a.columna for a in pred.avisos if a.tipo == "faltante"]
    otros = [a.mensaje for a in pred.avisos if a.tipo != "faltante"]
    lineas = []
    dados = ", ".join(f"{k} = {_fmt(v)}" for k, v in caso.items())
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
    usar_qwen = _usa_qwen()
    meta: dict[str, Any] = {"provider": "ollama" if usar_qwen else "reglas"}
    interp: dict[str, Any] = {}
    if usar_qwen:
        try:
            interp = interpretar_con_qwen(mensaje, entradas, caso, historial)
        except Exception as exc:  # noqa: BLE001
            meta = {"provider": "reglas", "error": type(exc).__name__}
    if not interp:
        interp = interpretar_con_reglas(mensaje, entradas)
    valores, descartados = _aterrizar(interp.get("valores") or {}, mensaje, entradas)
    if descartados:
        meta["valores_descartados"] = descartados
    intencion = interp.get("intencion") if interp.get("intencion") in INTENCIONES else "predecir"
    if intencion == "otro" and valores:
        intencion = "predecir"

    if intencion == "explicar_modelo":
        from uso_red.ui import describir

        return {"respuesta": describir(predictor), "caso": caso, "intencion": intencion, "llm": meta}

    if intencion == "recorrer":
        columna = interp.get("columna")
        nombres = [e["nombre"] for e in entradas]
        if columna not in nombres:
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
        return {"respuesta": "No encontré datos del caso en tu mensaje. " + saludo(predictor),
                "caso": caso, "intencion": "otro", "llm": meta}

    antes = predictor.predecir(caso) if caso and valores else None
    caso = {**caso, **valores}
    pred = predictor.predecir(caso)
    texto, meta_exp, es_fija = _explicar(mensaje, pred, antes, esquema.get("objetivo"), usar_qwen and meta["provider"] == "ollama")
    meta.update({k: v for k, v in meta_exp.items() if k != "provider"})
    if antes is not None and es_fija:
        previo = antes.clase if antes.tarea == "classification" else _fmt(antes.valor)
        texto += f"\n\n_Antes del cambio decía: {previo}._"
    pie = _pie(pred, caso)
    return {"respuesta": texto + (f"\n\n{pie}" if pie else ""), "caso": caso, "intencion": intencion, "llm": meta}
