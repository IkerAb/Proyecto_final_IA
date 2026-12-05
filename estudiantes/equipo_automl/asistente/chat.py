"""Chat con el asistente (fase 2): acompaña en todas las pestañas.

El usuario escribe en lenguaje de negocio ("quiero saber qué pacientes van a volver") y el
asistente responde con lo que sabe **de esta sesión**: un contexto que arma el código con el
estado real de la app (dataset, objetivo, revisión, receta, partición, entrenamiento, métricas).

Además de responder, el asistente puede **proponer** un cambio de configuración. Nunca lo aplica:
la propuesta pasa por ``validar_propuesta`` (columnas que existen, valores permitidos) y aparece
como una tarjeta que el usuario acepta o descarta.

Propuestas posibles:

* ``elegir_objetivo``   — qué columna predecir (la pregunta de negocio central).
* ``elegir_tarea``      — clasificación o regresión.
* ``excluir_columnas``  — quitar columnas del modelo.
* ``fijar_prioridad``   — qué error es más grave para el negocio; lo usará la fase 3 para
  elegir métrica y pesos de clase.
"""

from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from asistente import decision
from asistente.decision import numeros_permitidos, numeros_verificados

MAX_TURNOS_HISTORIAL = 4  # mensajes previos de la persona que se le pasan al modelo
MAX_TOKENS_CHAT = 450
MAX_COLUMNAS_CONTEXTO = 60

PRIORIDADES = {
    "no_perder_casos": "Es peor NO detectar un caso de la clase importante (preferir avisar de más).",
    "no_falsas_alarmas": "Es peor dar una falsa alarma (avisar solo cuando hay mucha seguridad).",
    "equilibrio": "Los dos errores pesan parecido.",
}
# Palabras con las que alguien habla de qué error le pesa más. Si el mensaje no tiene ninguna, el
# modelo detectó "prioridad" donde no la hay (pasó con «¿qué tan bueno salió mi modelo?").
_HABLA_DE_ERRORES = re.compile(
    r"peor|prefier|falsa|alarma|escap|detect|preocup|cuest|grave|error|equivoc|perder|pierd|molest|avis|seguro",
    re.IGNORECASE,
)
TIPOS_PROPUESTA = ("ninguna", "elegir_objetivo", "elegir_tarea", "excluir_columnas", "fijar_prioridad")

SISTEMA_CHAT = (
    "Eres el asistente del AutoML Harness: un científico de datos experto que acompaña a una persona "
    "que conoce su negocio pero no sabe de machine learning. Respondes SOLO con base en el CONTEXTO "
    "de la sesión (su archivo, su configuración, sus resultados).\n"
    "Reglas:\n"
    "1. Español sencillo, 1 a 4 frases, sin jerga; si usas un término técnico, explícalo.\n"
    "2. No inventes números: usa solo los del contexto. Si algo no está en el contexto, dilo.\n"
    "3. Si la persona cuenta su objetivo de negocio, di qué columna conviene predecir o qué cambiar; "
    "un botón le dejará confirmarlo.\n"
    "4. Preguntas sobre sus datos, su modelo, qué tan bueno es, qué hacer o cómo funciona la herramienta SÍ "
    "son de su proyecto: respóndelas (si aún no hay resultados, dilo y da el siguiente paso). Solo si "
    "preguntan algo ajeno (cultura general, otros temas), di que solo puedes ayudar con su proyecto.\n"
    "5. Los resultados de Test solo se explican; nunca sugieras cambios para mejorar Test.\n"
    "6. Si preguntan qué hacer, guíate por 'siguiente_paso' del contexto.\n"
    "Ejemplos:\n"
    "Persona: ¿cuál es la capital de Francia? → Asistente: Solo puedo ayudarte con tus datos y tu modelo. "
    "¿Qué quieres predecir?\n"
    "Persona: quiero saber qué clientes se van a ir → Asistente: Conviene predecir la columna que dice si el "
    "cliente se fue (por ejemplo «abandono»).\n"
    "Devuelve SOLO JSON: {\"respuesta\": \"...\"}."
)

ESQUEMA_CHAT: dict[str, Any] = {
    "type": "object",
    "properties": {"respuesta": {"type": "string"}},
    "required": ["respuesta"],
}

SISTEMA_PROPUESTA = (
    "Clasificas la intención de una conversación entre una persona y su asistente de datos. "
    "Decide, sobre todo por lo que dice la PERSONA, si sale UN cambio concreto de configuración:\n"
    "- elegir_objetivo: la persona dice qué quiere predecir o el asistente recomienda una columna a predecir.\n"
    "- elegir_tarea: hay que predecir un número (regression) o una categoría (classification).\n"
    "- excluir_columnas: no usar ciertas columnas (porque son trampa, irrelevantes o se conocen después).\n"
    "- fijar_prioridad: la persona dice qué error es peor (no detectar un caso o dar una falsa alarma).\n"
    "- ninguna: preguntas, dudas o charla sin un cambio claro.\n"
    "Si la persona compara dos errores ('es peor…', 'prefiero que…', 'me cuesta más…'), es fijar_prioridad, "
    "aunque mencione la columna que se predice.\n"
    "Usa SOLO columnas de la lista. 'motivo': una frase sencilla.\n"
    "Ejemplos:\n"
    "'quiero saber qué pacientes van a volver' + columna «reingreso» → elegir_objetivo, columna reingreso\n"
    "'es peor no detectar un fraude que revisar uno de más' → fijar_prioridad\n"
    "'es mucho peor no detectar a un paciente que va a reingresar que dar una falsa alarma' → fijar_prioridad\n"
    "'solo avísame cuando estés muy seguro' → fijar_prioridad\n"
    "'no uses el folio, es un número de expediente' → excluir_columnas, [folio]\n"
    "'¿qué hago ahora?' → ninguna"
)


_GUIA_PRIORIDAD = (
    " Elige 'prioridad' según qué error dice la PERSONA que es peor. Opciones: "
    + "; ".join(f"{k} = {v}" for k, v in PRIORIDADES.items())
)

ESQUEMA_TIPO: dict[str, Any] = {
    "type": "object",
    "properties": {"tipo": {"type": "string", "enum": list(TIPOS_PROPUESTA)}},
    "required": ["tipo"],
}


def _esquema_datos(tipo: str, columnas: list[str]) -> dict[str, Any]:
    """Segundo paso: los campos que exige ese tipo, con las columnas/clases reales como enum (el
    modelo no puede escribir una columna que no exista) y todos obligatorios."""
    cols = columnas or [""]
    campos: dict[str, Any] = {"motivo": {"type": "string"}}
    if tipo == "elegir_objetivo":
        campos["columna"] = {"type": "string", "enum": cols}
    elif tipo == "excluir_columnas":
        campos["columnas"] = {"type": "array", "items": {"type": "string", "enum": cols}, "minItems": 1}
    elif tipo == "elegir_tarea":
        campos["tarea"] = {"type": "string", "enum": ["classification", "regression"]}
    elif tipo == "fijar_prioridad":
        campos["prioridad"] = {"type": "string", "enum": list(PRIORIDADES)}
    return {"type": "object", "properties": campos, "required": list(campos)}


# ---------------------------------------------------------------------------
# Contexto de la sesión (lo arma el código, no el LLM)
# ---------------------------------------------------------------------------


def contexto_sesion(
    *,
    pestana: str | None = None,
    raw: dict | None = None,
    df: pd.DataFrame | None = None,
    target: str | None = None,
    task: str | None = None,
    exclude: list[str] | None = None,
    revision: dict | None = None,
    receta: dict | None = None,
    bundle: Any = None,
    result: Any = None,
    hp: dict | None = None,
    eval_res: dict | None = None,
    prioridad: dict | None = None,
) -> dict[str, Any]:
    """Estado de la app en un dict compacto y serializable: es todo lo que sabe el asistente."""
    ctx: dict[str, Any] = {"pestana_actual": pestana or "1 · Datos"}
    if not raw:
        ctx["paso"] = "Todavía no hay datos cargados."
        return ctx
    ctx["dataset"] = {"nombre": raw.get("name"), "tipo": raw.get("kind")}
    if df is not None:
        ctx["dataset"].update(filas=int(len(df)), columnas=[str(c) for c in df.columns[:MAX_COLUMNAS_CONTEXTO]])
        if len(df.columns) > MAX_COLUMNAS_CONTEXTO:
            ctx["dataset"]["columnas_no_listadas"] = len(df.columns) - MAX_COLUMNAS_CONTEXTO
    ctx["configuracion"] = {"objetivo": target, "tarea": task, "columnas_excluidas": list(exclude or [])}
    if prioridad:
        ctx["configuracion"]["prioridad_de_negocio"] = prioridad
    if revision:
        ctx["revision_del_asistente"] = {
            "resumen": revision.get("resumen"),
            "lo_resuelve_solo": revision.get("automatico", [])[:8],
            "ajustes_propuestos": [p.get("texto") for p in revision.get("propuestas", [])],
            "preguntas_al_usuario": [q.get("pregunta") for q in revision.get("preguntas", [])],
        }
    if receta and receta.get("acciones"):
        ctx["cambios_aceptados"] = [
            {"accion": a.get("op"), "args": a.get("args"), "por_que": _por_que(a.get("origen", ""), a.get("motivo", ""))}
            for a in receta["acciones"]
        ]
    if bundle is not None:
        sizes = bundle.split.sizes()
        ctx["datos_preparados"] = {
            "entrenamiento": sizes["train"], "validacion": sizes["val"], "prueba": sizes["test"],
            "variables_de_entrada": int(bundle.input_shape[0]) if len(bundle.input_shape) == 1 else list(bundle.input_shape),
            "clases": bundle.class_names,
            "avisos": bundle.report.get("avisos", []),
        }
    if result is not None and getattr(result, "history", None):
        last = result.history[-1]
        best = next((h for h in result.history if h.epoch == result.best_epoch), last)
        ctx["entrenamiento"] = {
            "epocas_corridas": len(result.history),
            "mejor_epoca": result.best_epoch,
            "se_detuvo_solo_por_no_mejorar": bool(result.stopped_early),
            "perdida_entrenamiento_final": round(float(last.train_loss), 4),
            "perdida_validacion_mejor": round(float(best.val_loss), 4),
            "metrica_validacion_mejor": round(float(best.val_metric), 4),
        }
        if hp:
            ctx["entrenamiento"]["parametros"] = {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()
                if k in {"learning_rate", "batch_size", "epochs", "hidden_layers", "dropout", "weight_decay", "patience"}
            }
            if hp.get("origen"):
                ctx["entrenamiento"]["origen"] = hp["origen"]
            if hp.get("criterio"):
                ctx["entrenamiento"]["criterio"] = hp["criterio"]
    if eval_res:
        name, value = eval_res.get("headline", ("", None))
        test: dict[str, Any] = {"metrica_principal": name, "valor": round(float(value), 4) if value is not None else None,
                                "ejemplos": eval_res.get("n_test")}
        pc = eval_res.get("per_class")
        if isinstance(pc, pd.DataFrame) and not pc.empty:
            test["por_clase"] = pc[["clase", "precision", "recall", "soporte"]].to_dict("records")
        for k in ("mae", "rmse", "r2"):
            if k in eval_res:
                test[k] = round(float(eval_res[k]), 4)
        ctx["resultado_en_prueba"] = test
    return ctx


# ---------------------------------------------------------------------------
# Propuestas
# ---------------------------------------------------------------------------


_RAZONES = {
    "fuga": "la persona confirmó que ese dato solo se conoce después del resultado (usarlo sería hacer trampa)",
    "centinela": "la persona confirmó que ese valor significa 'no se registró'",
    "orden": "la persona confirmó que sus valores tienen ese orden",
    "nulos_medios": "el asistente decidió quitarla por tener muchos vacíos",
    "atipicos": "el asistente decidió limitar los valores extremos",
    "chat": "la persona lo pidió en el chat",
}


def _por_que(origen: str, motivo: str) -> str:
    base = _RAZONES.get(origen.split(":", 1)[0], "")
    return f"{base}. {motivo}".strip(". ") if motivo else base


def _normalizar(texto: str) -> str:
    sin_acentos = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", sin_acentos)


def mencionada(columna: str, texto: str) -> bool:
    """¿Se habló de esta columna? Admite el nombre exacto o una raíz común sin acentos, porque la
    persona habla en español y las columnas pueden estar en inglés («especie» ~ «species»)."""
    norm = _normalizar(texto)
    if _normalizar(columna).strip() and _normalizar(columna).strip() in norm:
        return True
    palabras = norm.split()
    for token in _normalizar(columna).split():
        if len(token) < 4:
            continue
        minimo = max(4, round(0.7 * len(token)))
        for w in palabras:
            m = SequenceMatcher(None, token, w).find_longest_match(0, len(token), 0, len(w))
            if m.size >= minimo:
                return True
    return False


def validar_propuesta(raw: Any, columnas: list[str], target: str | None,
                      excluidas: list[str] | None = None, mencionado: str | None = None) -> dict[str, Any] | None:
    """Devuelve la propuesta normalizada si es aplicable y cambia algo; ``None`` si no.

    ``mencionado`` (mensaje + respuesta): si se da, una columna solo se propone si alguien la nombró
    en la conversación. Así el modelo no puede "decidir" excluir media tabla por su cuenta.
    """
    if not isinstance(raw, dict):
        return None
    tipo = str(raw.get("tipo", "ninguna"))
    motivo = str(raw.get("motivo") or "").strip()[:300]
    if len(motivo) < 12 or motivo in TIPOS_PROPUESTA or motivo in PRIORIDADES:  # relleno, no un motivo
        motivo = ""
    if motivo and mencionado and motivo.lower().strip(" .") in mencionado.lower():  # eco de lo que se dijo
        motivo = ""
    cols = set(columnas)
    if mencionado is not None:
        cols = {c for c in cols if mencionada(c, mencionado)}
    if tipo == "elegir_objetivo":
        col = str(raw.get("columna", ""))
        if col in cols and col != target:
            return {"tipo": tipo, "columna": col, "motivo": motivo}
    elif tipo == "elegir_tarea":
        if raw.get("tarea") in ("classification", "regression"):
            return {"tipo": tipo, "tarea": raw["tarea"], "motivo": motivo}
    elif tipo == "excluir_columnas":
        pedidas = raw.get("columnas") or ([raw["columna"]] if raw.get("columna") else [])
        ya = set(excluidas or [])
        validas = [c for c in map(str, pedidas) if c in cols and c != target and c not in ya]
        if validas:
            return {"tipo": tipo, "columnas": list(dict.fromkeys(validas)), "motivo": motivo}
    elif tipo == "fijar_prioridad":
        # Qwen sugiere la dirección (con qwen2.5:7b acierta 7 de 8; el 1.5b, 4 de 8) y la tarjeta la
        # muestra preseleccionada, pero la confirma el usuario y puede cambiarla.
        prioridad = raw.get("prioridad") if raw.get("prioridad") in PRIORIDADES else None
        return {"tipo": tipo, "prioridad": prioridad, "motivo": motivo}
    return None


def describir_propuesta(p: dict[str, Any]) -> str:
    """Texto de la tarjeta de confirmación."""
    if p["tipo"] == "elegir_objetivo":
        txt = f"Predecir la columna **«{p['columna']}»**."
    elif p["tipo"] == "elegir_tarea":
        txt = "Tratarlo como **" + ("clasificación** (elegir entre categorías)." if p["tarea"] == "classification"
                                     else "regresión** (predecir un número).")
    elif p["tipo"] == "excluir_columnas":
        txt = "No usar " + ", ".join(f"**«{c}»**" for c in p["columnas"]) + " en el modelo."
    elif p.get("prioridad"):
        txt = (f"Entendí esto: **{PRIORIDADES[p['prioridad']]}**\n\n"
               "Si no es así, elige la opción correcta antes de aplicar.")
    else:
        txt = "Me estás contando qué error es más grave para tu negocio. **Elige la opción que mejor lo describe:**"
    return f"{txt}\n\n_{p['motivo']}_" if p.get("motivo") else txt


# ---------------------------------------------------------------------------
# Respuesta
# ---------------------------------------------------------------------------


def siguiente_paso(contexto: dict[str, Any]) -> str:
    """El siguiente paso real según el estado de la app (lo decide el código, no el LLM)."""
    if "dataset" not in contexto:
        return "En la pestaña «1 · Datos», elegir un dataset o subir un archivo y pulsar «Cargar»."
    if not (contexto.get("configuracion") or {}).get("objetivo") and contexto["dataset"].get("tipo") == "tabular":
        return "Contarle al asistente qué quieres predecir, o elegir la «Variable a predecir»."
    if "revision_del_asistente" not in contexto and contexto["dataset"].get("tipo") == "tabular" \
            and "datos_preparados" not in contexto:
        return "Pulsar «🧠 Revisar con el asistente» en «1 · Datos» para que revise el archivo."
    if "datos_preparados" not in contexto:
        return "Pulsar «Preparar datos» en «1 · Datos» (parte los datos en entrenamiento, validación y prueba)."
    if "entrenamiento" not in contexto:
        return "Ir a «2 · Entrenamiento» y pulsar «Entrenar» (o «AutoML · búsqueda» para que busque los parámetros)."
    if "resultado_en_prueba" not in contexto:
        return "Esperar a que termine el entrenamiento; luego ver «3 · Evaluación en Test»."
    return "Revisar los resultados en «3 · Evaluación en Test» y probar predicciones en «4 · Inferencia»."


def _respuesta_sin_llm(contexto: dict[str, Any], motivo: str) -> str:
    """Sin Ollama: al menos le dice al usuario dónde está y qué sigue."""
    partes = [f"⚠️ **No puedo contestar preguntas libres:** {motivo}. Solo te digo dónde estás y qué sigue."]
    if "dataset" in contexto:
        d, c = contexto["dataset"], contexto["configuracion"]
        partes.append(f"Archivo **{d.get('nombre')}**" + (f" con {d['filas']} filas." if "filas" in d else "."))
        partes.append(f"Vas a predecir **{c.get('objetivo') or '(sin elegir)'}**.")
    partes.append(f"Siguiente paso: {siguiente_paso(contexto)}")
    return "\n\n".join(partes)


def responder(mensaje: str, historial: list[dict[str, Any]], contexto: dict[str, Any],
              columnas: list[str]) -> dict[str, Any]:
    """Una vuelta del chat: ``{"respuesta", "propuesta" | None, "llm": meta}``."""
    provider = decision.resolve_provider()
    if provider != "ollama":
        return {"respuesta": _respuesta_sin_llm(contexto, "esta versión de la app corre sin Qwen (INTAKE_LLM_PROVIDER no es «ollama»)"), "propuesta": None, "llm": {"provider": "reglas"}}
    if not decision.ollama_healthy():
        return {"respuesta": _respuesta_sin_llm(contexto, "Qwen no responde (¿está corriendo `ollama serve`?)"), "propuesta": None,
                "llm": {"provider": "reglas"}}

    # Solo los mensajes previos de la PERSONA: con sus propias respuestas en el historial, los modelos
    # pequeños tienden a repetirlas palabra por palabra (medido con qwen2.5:1.5b). El estado ya va
    # en el contexto, así que no se pierde nada.
    previos = [m for m in (historial or []) if m.get("role") == "user"][-MAX_TURNOS_HISTORIAL:]
    conversacion = "\n".join(f"Persona: {str(m.get('content'))[:300]}" for m in previos)
    contexto = {**contexto, "siguiente_paso": siguiente_paso(contexto)}
    user = json.dumps({"contexto": contexto, "conversacion_previa": conversacion, "mensaje": mensaje[:1000]},
                      ensure_ascii=False, default=str)
    try:
        out, model = decision._llamar_ollama(SISTEMA_CHAT, user, ESQUEMA_CHAT, max_tokens=MAX_TOKENS_CHAT)
    except Exception as exc:
        return {"respuesta": _respuesta_sin_llm(contexto, f"falló la llamada ({type(exc).__name__})"), "propuesta": None,
                "llm": {"provider": "reglas"}}

    texto = str(out.get("respuesta") or "").strip() or "No supe qué responder; ¿puedes decirlo de otra forma?"
    meta: dict[str, Any] = {"provider": "ollama", "model": model}
    if not numeros_verificados(texto, numeros_permitidos(contexto, mensaje, conversacion)):
        texto += ("\n\n⚠️ _Esta respuesta menciona números que no aparecen en tus datos ni en la conversación: "
                  "tómalos con cuidado._")
        meta["numeros_no_verificados"] = True

    # Segunda llamada, corta y acotada: ¿sale de aquí un cambio concreto? (los modelos pequeños
    # aciertan mucho más clasificando con opciones cerradas que generando y proponiendo a la vez).
    propuesta = None
    if columnas:
        config = contexto.get("configuracion") or {}
        pedido = json.dumps({"columnas": columnas, "objetivo_actual": config.get("objetivo"),
                             "asistente": texto[:800], "persona": mensaje[:1000]}, ensure_ascii=False)
        raw_prop = None
        try:
            tipo = str(decision._llamar_ollama(SISTEMA_PROPUESTA, pedido, ESQUEMA_TIPO, max_tokens=30)[0].get("tipo"))
            if tipo == "fijar_prioridad" and not _HABLA_DE_ERRORES.search(mensaje):
                tipo = "ninguna"
            if tipo in TIPOS_PROPUESTA and tipo != "ninguna":
                raw_prop = {"tipo": tipo, "motivo": ""}
                datos, _ = decision._llamar_ollama(
                    SISTEMA_PROPUESTA + f"\nLa intención ya está decidida: {tipo}. Completa sus datos."
                    + (_GUIA_PRIORIDAD if tipo == "fijar_prioridad" else ""),
                    pedido, _esquema_datos(tipo, columnas), max_tokens=150)
                raw_prop = {**datos, "tipo": tipo}
        except Exception:
            # Si falló el segundo paso, raw_prop queda sin datos: para la prioridad basta (el usuario
            # elige en la tarjeta); para los demás tipos validar_propuesta la descarta.
            pass
        propuesta = validar_propuesta(raw_prop, columnas, config.get("objetivo"), config.get("columnas_excluidas"),
                                      mencionado=f"{mensaje}\n{texto}")
        if isinstance(raw_prop, dict) and raw_prop.get("tipo") not in (None, "ninguna") and propuesta is None:
            meta["propuesta_rechazada"] = True
        if propuesta is not None:
            texto += "\n\n👇 _Te dejo la propuesta abajo para que la confirmes o la descartes._"
    return {"respuesta": texto, "propuesta": propuesta, "llm": meta}
