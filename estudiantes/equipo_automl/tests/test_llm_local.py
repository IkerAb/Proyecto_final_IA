"""Pruebas offline para la configuración y detección del LLM local (Ollama + Qwen)."""

from __future__ import annotations

import io
import json
import urllib.error

from intake import llm_client
import ui_theme


def test_ollama_host_y_model_overrides(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("INTAKE_LLM_MODEL", raising=False)
    assert llm_client.ollama_host() == "http://127.0.0.1:11434"
    assert llm_client.ollama_model() == "qwen2.5:7b"

    monkeypatch.setenv("OLLAMA_HOST", "ollama:11434/")
    monkeypatch.setenv("INTAKE_LLM_MODEL", "qwen2.5:3b")
    assert llm_client.ollama_host() == "http://ollama:11434"
    assert llm_client.ollama_model() == "qwen2.5:3b"


def test_ollama_estado_parsea_tags_y_errores(monkeypatch):
    llm_client.reset_estado_cache()
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    monkeypatch.setenv("INTAKE_LLM_MODEL", "qwen2.5:3b")

    class Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # Modelo presente
    monkeypatch.setattr(
        llm_client.urllib.request,
        "urlopen",
        lambda req, timeout=1.5: Resp(json.dumps({"models": [{"name": "qwen2.5:3b"}]}).encode("utf-8")),
    )
    est_ok = llm_client.ollama_estado()
    assert est_ok == {"servidor": True, "modelo_listo": True, "host": "http://ollama:11434", "modelo": "qwen2.5:3b"}
    assert llm_client.ollama_healthy() is True

    # Modelo aún descargándose (servidor arriba, tag distinto)
    llm_client.reset_estado_cache()
    monkeypatch.setattr(
        llm_client.urllib.request,
        "urlopen",
        lambda req, timeout=1.5: Resp(json.dumps({"models": [{"name": "llama3:8b"}]}).encode("utf-8")),
    )
    est_pull = llm_client.ollama_estado()
    assert est_pull["servidor"] is True and est_pull["modelo_listo"] is False
    assert llm_client.ollama_healthy() is False

    # Servidor caído
    llm_client.reset_estado_cache()

    def down(req, timeout=1.5):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(llm_client.urllib.request, "urlopen", down)
    est_down = llm_client.ollama_estado()
    assert est_down["servidor"] is False and est_down["modelo_listo"] is False
    assert llm_client.ollama_healthy() is False


def test_render_llm_status_estados():
    ok_html = ui_theme.render_llm_status({"servidor": True, "modelo_listo": True, "modelo": "qwen2.5:3b"})
    assert "Qwen local listo (qwen2.5:3b)" in ok_html and "harness-alert--ok" in ok_html

    dl_html = ui_theme.render_llm_status({"servidor": True, "modelo_listo": False, "modelo": "qwen2.5:3b"})
    assert "descargando modelo qwen2.5:3b" in dl_html and "harness-alert--warn" in dl_html

    off_html = ui_theme.render_llm_status({"servidor": False, "modelo_listo": False, "modelo": "qwen2.5:3b"})
    assert "modo básico sin LLM" in off_html and "harness-alert--warn" in off_html
