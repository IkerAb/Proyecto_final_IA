"""Identidad visual minimalista en modo oscuro, tooltips on-hover, alertas y validadores en vivo.

Fija explícitamente tokens oscuros base y ``*_dark`` + ``DARK_HEAD`` para que el modo oscuro sea
el predeterminado sin perder contraste en Markdown, bloques de código ni tablas.
"""

from __future__ import annotations

import html
from typing import Any

import gradio as gr

import metrics

PALETTE = {
    "canvas": "#07090D",
    "window": "#0E1219",
    "surface": "#121721",
    "surface_alt": "#161C27",
    "surface_hover": "#1D2535",
    "ink": "#F1F5F9",
    "muted": "#8A99B0",
    "code_bg": "#182234",
    "code_fg": "#7DD3FC",
    "code_border": "#283952",
    "primary": "#38BDF8",
    "primary_hover": "#7DD3FC",
    "primary_ink": "#06131F",
    "done_bg": "rgba(52, 211, 153, 0.12)",
    "done_fg": "#6EE7B7",
    "done_border": "rgba(52, 211, 153, 0.36)",
    "ready_bg": "rgba(56, 189, 248, 0.12)",
    "ready_fg": "#7DD3FC",
    "ready_border": "rgba(56, 189, 248, 0.38)",
    "missing_bg": "rgba(248, 113, 113, 0.13)",
    "missing_fg": "#FCA5A5",
    "missing_border": "rgba(248, 113, 113, 0.42)",
    "warn_bg": "rgba(251, 191, 36, 0.12)",
    "warn_fg": "#FCD34D",
    "warn_border": "rgba(251, 191, 36, 0.38)",
    "border": "#222B3A",
    "border_strong": "#334155",
}

DARK_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">'
    "<script>(function(){"
    "const apply=()=>{document.documentElement.classList.add('dark');"
    "if(document.body)document.body.classList.add('dark');};"
    "apply();document.addEventListener('DOMContentLoaded',apply);"
    "})();</script>"
)

APP_CSS = f"""
:root, .dark {{
    color-scheme: dark !important;
    --body-background-fill: {PALETTE["canvas"]} !important;
    --body-text-color: {PALETTE["ink"]} !important;
    --body-text-color-subdued: {PALETTE["muted"]} !important;
    --background-fill-primary: {PALETTE["surface"]} !important;
    --background-fill-secondary: {PALETTE["surface_alt"]} !important;
    --block-background-fill: {PALETTE["surface"]} !important;
    --block-border-color: {PALETTE["border"]} !important;
    --block-label-background-fill: {PALETTE["surface_alt"]} !important;
    --block-label-text-color: {PALETTE["ink"]} !important;
    --block-title-text-color: {PALETTE["ink"]} !important;
    --block-info-text-color: {PALETTE["muted"]} !important;
    --panel-background-fill: {PALETTE["surface"]} !important;
    --panel-border-color: {PALETTE["border"]} !important;
    --border-color-primary: {PALETTE["border"]} !important;
    --border-color-accent: {PALETTE["primary"]} !important;
    --border-color-accent-subdued: {PALETTE["border_strong"]} !important;
    --code-background-fill: {PALETTE["code_bg"]} !important;
    --input-background-fill: {PALETTE["surface_alt"]} !important;
    --input-border-color: {PALETTE["border"]} !important;
    --input-placeholder-color: {PALETTE["muted"]} !important;
    --button-secondary-background-fill: {PALETTE["surface_alt"]} !important;
    --button-secondary-text-color: {PALETTE["ink"]} !important;
    --table-text-color: {PALETTE["ink"]} !important;
    --table-even-background-fill: {PALETTE["surface"]} !important;
    --table-odd-background-fill: {PALETTE["surface_alt"]} !important;
    --table-border-color: {PALETTE["border"]} !important;
}}
.gradio-container {{
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 0.9rem 1.25rem 2rem !important;
    background-color: {PALETTE["canvas"]} !important;
    color: {PALETTE["ink"]} !important;
    font-variant-numeric: tabular-nums;
}}
.gradio-container * {{
    scrollbar-color: {PALETTE["border_strong"]} {PALETTE["window"]};
    scrollbar-width: thin;
}}
.chrome-bar {{
    align-items: center !important;
    gap: 0.45rem !important;
    flex-wrap: wrap !important;
}}
.chrome-bar button,
.btn-row button,
.hub-card button {{
    min-width: fit-content !important;
    white-space: nowrap !important;
}}
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose li,
.gradio-container .prose span,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4,
.gradio-container .prose strong {{
    color: {PALETTE["ink"]} !important;
}}
.gradio-container .prose em {{
    color: {PALETTE["muted"]} !important;
}}
.gradio-container .prose a {{
    color: {PALETTE["code_fg"]} !important;
}}
.gradio-container .prose code,
.gradio-container code {{
    background: {PALETTE["code_bg"]} !important;
    color: {PALETTE["code_fg"]} !important;
    border: 1px solid {PALETTE["code_border"]} !important;
    padding: 0.08rem 0.34rem !important;
    border-radius: 5px !important;
    font-size: 0.85em !important;
}}
.gradio-container .prose pre,
.gradio-container pre {{
    background: {PALETTE["surface_alt"]} !important;
    color: {PALETTE["ink"]} !important;
    border: 1px solid {PALETTE["border"]} !important;
    border-radius: 8px !important;
    padding: 0.7rem 0.85rem !important;
}}
.gradio-container .prose pre code {{
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    color: {PALETTE["ink"]} !important;
}}
.gradio-container .prose th {{
    color: {PALETTE["ink"]} !important;
    background: {PALETTE["surface_alt"]} !important;
    border-color: {PALETTE["border"]} !important;
}}
.gradio-container .prose td {{
    color: {PALETTE["ink"]} !important;
    border-color: {PALETTE["border"]} !important;
}}
.gradio-container details.clean-details {{
    margin-top: 0.45rem;
    padding: 0.45rem 0.7rem;
    border-radius: 8px;
    border: 1px solid {PALETTE["border"]};
    background: {PALETTE["surface_alt"]};
}}
.gradio-container details.clean-details > summary {{
    cursor: pointer;
    font-size: 0.84rem;
    font-weight: 600;
    color: {PALETTE["code_fg"]};
    user-select: none;
    list-style-position: inside;
}}
.gradio-container details.clean-details[open] > summary {{
    margin-bottom: 0.45rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid {PALETTE["border"]};
}}
.app-masthead {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    padding: 0.58rem 0.9rem;
    background: {PALETTE["surface"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    margin-bottom: 0.45rem;
}}
.app-masthead__title {{
    margin: 0;
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {PALETTE["ink"]};
    line-height: 1.2;
}}
.app-masthead__sub {{
    margin: 0.14rem 0 0 0;
    font-size: 0.8rem;
    color: {PALETTE["muted"]};
}}
.section-head {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin: 0.1rem 0 0.35rem 0;
}}
.section-head__title {{
    margin: 0;
    font-size: 0.98rem;
    font-weight: 650;
    color: {PALETTE["ink"]};
}}
.opt-head {{
    display: flex;
    align-items: center;
    gap: 0.4rem;
    margin: 0.35rem 0 0.15rem 0;
    font-size: 0.76rem;
    font-weight: 650;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: {PALETTE["muted"]};
}}
.opt-head__label {{
    color: {PALETTE["muted"]};
}}
.tip-host,
.tip-host > div,
.tip-host .prose,
.gradio-container .prose:has(.tip-wrap),
.gradio-container .html-container:has(.tip-wrap) {{
    overflow: visible !important;
}}
.tip-host:has(.tip-wrap:hover),
.tip-host:has(.tip-wrap:focus-within) {{
    position: relative;
    z-index: 90;
}}
.tip-wrap {{
    position: relative;
    display: inline-flex;
    align-items: center;
}}
.tip-trigger {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 999px;
    border: 1px solid {PALETTE["border_strong"]};
    background: {PALETTE["surface_alt"]};
    color: {PALETTE["muted"]};
    font-family: ui-serif, Georgia, serif;
    font-style: italic;
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: none;
    cursor: help;
    user-select: none;
}}
.tip-trigger:hover,
.tip-trigger:focus-visible {{
    border-color: {PALETTE["primary"]};
    color: {PALETTE["code_fg"]};
    background: {PALETTE["ready_bg"]};
}}
.tip-pop {{
    display: none;
    position: absolute;
    z-index: 95;
    top: calc(100% + 6px);
    left: 0;
    width: min(310px, 75vw);
    padding: 0.55rem 0.7rem;
    border-radius: 8px;
    border: 1px solid #3B4963;
    background: #1E2638;
    color: #F8FAFC;
    font-size: 0.8rem;
    font-weight: 400;
    line-height: 1.4;
    text-transform: none !important;
    letter-spacing: normal !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.45);
    pointer-events: none;
}}
.app-masthead .tip-pop {{
    left: auto;
    right: 0;
    width: 260px;
}}
.sidebar .tip-pop {{
    left: -60px;
    right: auto;
    width: 250px;
}}
.tip-wrap:hover .tip-pop,
.tip-wrap:focus-within .tip-pop {{
    display: block;
}}
.step-nav {{
    gap: 0.4rem !important;
    margin-bottom: 0.45rem !important;
    flex-wrap: wrap !important;
}}
button.step-btn, .step-btn button {{
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    min-height: 34px !important;
    padding: 0.32rem 0.6rem !important;
    border-radius: 7px !important;
    border-width: 1px !important;
    border-style: solid !important;
    box-shadow: none !important;
    text-align: left !important;
    white-space: nowrap !important;
}}
button.step-done, .step-done button {{
    background: {PALETTE["done_bg"]} !important;
    color: {PALETTE["done_fg"]} !important;
    border-color: {PALETTE["done_border"]} !important;
}}
button.step-ready, .step-ready button {{
    background: {PALETTE["ready_bg"]} !important;
    color: {PALETTE["ready_fg"]} !important;
    border-color: {PALETTE["ready_border"]} !important;
}}
button.step-missing, .step-missing button {{
    background: {PALETTE["missing_bg"]} !important;
    color: {PALETTE["missing_fg"]} !important;
    border-color: {PALETTE["missing_border"]} !important;
}}
#main-tabs > .tab-wrapper,
#main-tabs .tab-wrapper,
#main-tabs [role="tablist"],
#main-tabs .tab-nav {{
    display: none !important;
}}
.compact-radio .wrap {{
    gap: 0.3rem !important;
}}
.compact-radio label {{
    padding: 0.3rem 0.5rem !important;
    font-size: 0.8rem !important;
}}
.tip-host,
.compact-html {{
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
}}
.gradio-container .form,
.gradio-container .block.padded {{
    padding: 0.55rem 0.7rem !important;
}}
.align-end {{
    align-items: flex-end !important;
    gap: 0.5rem !important;
}}
.guide-row {{
    align-items: center !important;
    gap: 0.5rem !important;
    margin-bottom: 0.35rem !important;
}}
.guide-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.55rem 0.85rem;
    border-radius: 8px;
    border: 1px solid;
    font-size: 0.84rem;
    line-height: 1.35;
}}
.guide-bar--info {{
    background: {PALETTE["surface"]};
    color: {PALETTE["ink"]};
    border-color: {PALETTE["border"]};
}}
.guide-bar--ready {{
    background: {PALETTE["done_bg"]};
    color: {PALETTE["done_fg"]};
    border-color: {PALETTE["done_border"]};
}}
.guide-bar--missing {{
    background: {PALETTE["missing_bg"]};
    color: {PALETTE["missing_fg"]};
    border-color: {PALETTE["missing_border"]};
}}
button.step-locked, .step-locked button {{
    background: {PALETTE["surface_alt"]} !important;
    color: {PALETTE["muted"]} !important;
    border-color: {PALETTE["border"]} !important;
    border-style: dashed !important;
}}
button.step-locked:disabled, .step-locked button:disabled {{
    opacity: 0.58 !important;
    cursor: not-allowed !important;
}}
button.step-active, .step-active button {{
    border-color: {PALETTE["primary"]} !important;
    border-style: solid !important;
    box-shadow: 0 0 0 1px {PALETTE["primary"]}, 0 0 14px rgba(59, 130, 246, 0.22) !important;
}}
.harness-alert {{
    padding: 0.55rem 0.78rem;
    border-radius: 8px;
    font-size: 0.84rem;
    line-height: 1.4;
    margin: 0.3rem 0;
    border: 1px solid;
}}
.harness-alert--missing {{
    background: {PALETTE["missing_bg"]};
    color: {PALETTE["missing_fg"]};
    border-color: {PALETTE["missing_border"]};
}}
.harness-alert--warn {{
    background: {PALETTE["warn_bg"]};
    color: {PALETTE["warn_fg"]};
    border-color: {PALETTE["warn_border"]};
}}
.harness-alert--ok {{
    background: {PALETTE["done_bg"]};
    color: {PALETTE["done_fg"]};
    border-color: {PALETTE["done_border"]};
}}
.harness-alert ul {{
    margin: 0.25rem 0 0 1.1rem;
    padding: 0;
}}
.btn-row {{
    display: flex !important;
    gap: 0.5rem !important;
}}
.scroll-table {{
    overflow: auto !important;
    max-height: 340px !important;
}}
.scroll-table table {{
    min-width: 1080px;
    font-variant-numeric: tabular-nums;
}}
.scroll-table th {{
    min-width: 78px !important;
    white-space: nowrap !important;
    padding: 0.42rem 0.62rem !important;
    color: {PALETTE["ink"]} !important;
    background: {PALETTE["surface_alt"]} !important;
    border-color: {PALETTE["border"]} !important;
}}
.scroll-table td {{
    white-space: nowrap !important;
    padding: 0.38rem 0.62rem !important;
    color: {PALETTE["ink"]} !important;
    background: {PALETTE["surface"]} !important;
    border-color: {PALETTE["border"]} !important;
}}
.compact-accordion {{
    border-color: {PALETTE["border"]} !important;
    background: {PALETTE["surface"]} !important;
    margin-top: 0.35rem !important;
}}
.compact-accordion > button {{
    white-space: normal !important;
    overflow: visible !important;
    line-height: 1.3 !important;
    padding: 0.48rem 0.7rem !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: {PALETTE["ink"]} !important;
}}
.tab-nav button {{
    padding: 0.45rem 0.68rem !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: {PALETTE["muted"]} !important;
}}
.tab-nav button.selected {{
    color: {PALETTE["code_fg"]} !important;
    border-bottom: 2px solid {PALETTE["primary"]} !important;
}}
@keyframes stageIn {{
    from {{
        opacity: 0;
        transform: translateY(4px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
.chrome-bar {{
    align-items: center !important;
    gap: 0.45rem !important;
    margin-bottom: 0.65rem !important;
}}
button.step-back, .step-back button {{
    background: {PALETTE["surface"]} !important;
    color: #CBD5E1 !important;
    border: 1px solid {PALETTE["border"]} !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    min-height: 34px !important;
    padding: 0.3rem 0.65rem !important;
    border-radius: 7px !important;
    white-space: nowrap !important;
}}
button.step-back:hover, .step-back button:hover {{
    border-color: {PALETTE["border_strong"]} !important;
    background: {PALETTE["surface_hover"]} !important;
}}
.launchpad-shell {{
    max-width: 960px;
    margin: 1.2rem auto 0;
    padding: 2rem 1.85rem 1.65rem;
    border-radius: 16px;
    border: 1px solid {PALETTE["border"]};
    background:
        radial-gradient(circle at 50% 0%, rgba(56, 189, 248, 0.09), transparent 58%),
        radial-gradient(rgba(148, 163, 184, 0.07) 1px, transparent 1px),
        #0B0F16;
    background-size: 100% 100%, 24px 24px, 100% 100%;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.48);
}}
.lp-hero {{
    text-align: center;
    max-width: 680px;
    margin: 0 auto 0.5rem;
}}
.lp-eyebrow {{
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    border: 1px solid rgba(56, 189, 248, 0.34);
    background: rgba(56, 189, 248, 0.09);
    color: {PALETTE["primary"]};
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}}
.lp-title {{
    margin: 0.75rem 0 0.45rem;
    font-family: "Space Grotesk", "Inter", system-ui, sans-serif;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: {PALETTE["ink"]};
    line-height: 1.15;
}}
.lp-sub {{
    margin: 0 auto;
    font-size: 0.94rem;
    color: {PALETTE["muted"]};
    line-height: 1.5;
}}
.lp-telemetry {{
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.55rem;
    margin-top: 1rem;
}}
.lp-chip {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.72rem;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    border: 1px solid {PALETTE["border"]};
    background: {PALETTE["window"]};
    color: {PALETTE["muted"]};
}}
.lp-chip strong {{
    color: {PALETTE["ink"]};
    font-weight: 600;
}}
.lp-chip--ok {{
    border-color: {PALETTE["done_border"]};
    color: {PALETTE["done_fg"]};
    background: {PALETTE["done_bg"]};
}}
.lp-chip--warn {{
    border-color: {PALETTE["warn_border"]};
    color: {PALETTE["warn_fg"]};
    background: {PALETTE["warn_bg"]};
}}
.llm-pill-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}}
.hub-grid {{
    gap: 1.15rem !important;
    margin-top: 1.35rem !important;
    align-items: stretch !important;
}}
.hub-card {{
    background: {PALETTE["window"]} !important;
    border: 1px solid {PALETTE["border"]} !important;
    border-radius: 14px !important;
    padding: 1.2rem 1.3rem !important;
    transition: transform 180ms cubic-bezier(0.16, 1, 0.3, 1), border-color 180ms ease, box-shadow 180ms ease !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}}
.hub-card:hover {{
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.48) !important;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
}}
.hub-card--train {{
    border-top: 2px solid {PALETTE["primary"]} !important;
}}
.hub-card--lib {{
    border-top: 2px solid #34D399 !important;
}}
.hub-card__head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}}
.hub-meta {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {PALETTE["primary"]};
}}
.hub-card--lib .hub-meta {{
    color: #34D399;
}}
.hub-title {{
    margin: 0 0 0.4rem 0;
    font-family: "Space Grotesk", "Inter", system-ui, sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {PALETTE["ink"]};
}}
.hub-desc {{
    margin: 0 0 0.8rem 0;
    font-size: 0.86rem;
    color: {PALETTE["muted"]};
    line-height: 1.48;
}}
.hub-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.5rem;
}}
.hub-pill {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.7rem;
    padding: 0.16rem 0.48rem;
    border-radius: 5px;
    border: 1px solid {PALETTE["border"]};
    background: {PALETTE["surface_alt"]};
    color: {PALETTE["ink"]};
}}
.hub-footer {{
    margin-top: 1.15rem !important;
    padding-top: 0.85rem !important;
    border-top: 1px solid {PALETTE["border"]} !important;
    align-items: center !important;
    justify-content: space-between !important;
}}
.stage-window {{
    background: {PALETTE["window"]} !important;
    border: 1px solid {PALETTE["border"]} !important;
    border-radius: 14px !important;
    padding: 1.05rem 1.25rem !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.44);
    animation: stageIn 190ms cubic-bezier(0.16, 1, 0.3, 1);
}}
.stage-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    padding-bottom: 0.72rem;
    margin-bottom: 0.82rem;
    border-bottom: 1px solid {PALETTE["border"]};
    flex-wrap: wrap;
}}
.stage-hdr__left {{
    display: flex;
    flex-direction: column;
    gap: 0.16rem;
}}
.stage-kicker {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {PALETTE["primary"]};
}}
.stage-title-row {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
}}
.stage-title {{
    margin: 0;
    font-family: "Space Grotesk", "Inter", system-ui, sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {PALETTE["ink"]};
}}
.split-rail {{
    min-width: 240px;
    max-width: 340px;
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
}}
.split-rail__bar {{
    display: flex;
    height: 6px;
    border-radius: 999px;
    overflow: hidden;
    background: {PALETTE["surface_alt"]};
    border: 1px solid {PALETTE["border"]};
    gap: 1px;
}}
.split-rail__seg--train {{
    flex: 8;
    background: {PALETTE["primary"]};
}}
.split-rail__seg--val {{
    flex: 1;
    background: #818CF8;
}}
.split-rail__seg--test {{
    flex: 1;
    background: #34D399;
}}
.split-rail--pending .split-rail__seg--train,
.split-rail--pending .split-rail__seg--val,
.split-rail--pending .split-rail__seg--test {{
    opacity: 0.35;
}}
.split-rail__meta {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.69rem;
    color: {PALETTE["muted"]};
    text-align: right;
    letter-spacing: 0.02em;
}}
.split-rail__meta strong {{
    color: {PALETTE["done_fg"]};
    font-weight: 600;
}}
.view-crumb {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
    padding: 0.2rem 0.25rem;
}}
.view-crumb__kicker {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #34D399;
    padding: 0.14rem 0.45rem;
    border-radius: 5px;
    border: 1px solid rgba(52, 211, 153, 0.34);
    background: rgba(52, 211, 153, 0.1);
}}
.view-crumb__title {{
    font-family: "Space Grotesk", "Inter", system-ui, sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: {PALETTE["ink"]};
}}
.view-crumb__sub {{
    font-size: 0.8rem;
    color: {PALETTE["muted"]};
}}
.stage-footer {{
    border-top: 1px solid {PALETTE["border"]} !important;
    margin-top: 0.9rem !important;
    padding-top: 0.8rem !important;
    align-items: center !important;
    gap: 0.65rem !important;
}}
@media (max-width: 760px) {{
    .gradio-container {{
        padding: 0.55rem 0.65rem 1.5rem !important;
    }}
    .chrome-bar {{
        padding-right: 2.3rem !important;
        gap: 0.35rem !important;
    }}
    .chrome-bar > *,
    .step-nav > * {{
        min-width: 0 !important;
        flex: 1 1 46% !important;
        max-width: 100% !important;
    }}
    button.step-btn, .step-btn button,
    .chrome-bar button,
    .hub-card button {{
        min-width: 0 !important;
        width: 100% !important;
        white-space: normal !important;
        line-height: 1.25 !important;
    }}
    .launchpad-shell {{
        margin-top: 0.4rem;
        padding: 1.25rem 0.95rem 1.1rem;
    }}
    .lp-title {{
        font-size: 1.5rem;
    }}
    .stage-window {{
        padding: 0.85rem 0.8rem !important;
    }}
    .split-rail {{
        width: 100%;
        max-width: none;
    }}
    .split-rail__meta {{
        text-align: left;
    }}
}}
button:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible {{
    outline: 2px solid {PALETTE["primary"]} !important;
    outline-offset: 2px !important;
}}
@media (prefers-reduced-motion: reduce) {{
    .tip-pop,
    .hub-card,
    .stage-window {{
        transition: none !important;
        animation: none !important;
    }}
}}
"""


def build_theme() -> gr.themes.Base:
    """Tema oscuro minimalista con valores explícitos base y ``*_dark``."""
    slate = gr.themes.Color(
        c50="#ECEFF4",
        c100="#CBD5E1",
        c200="#94A3B8",
        c300="#64748B",
        c400="#475569",
        c500="#364359",
        c600="#263042",
        c700="#1F2838",
        c800="#181F2C",
        c900="#121721",
        c950="#0B0E14",
        name="studio_slate",
    )
    blue = gr.themes.Color(
        c50="#EFF6FF",
        c100="#DBEAFE",
        c200="#BFDBFE",
        c300="#93C5FD",
        c400="#60A5FA",
        c500="#3B82F6",
        c600="#2563EB",
        c700="#1D4ED8",
        c800="#1E40AF",
        c900="#1E3A8A",
        c950="#0F172A",
        name="studio_blue",
    )
    return gr.themes.Base(
        primary_hue=blue,
        neutral_hue=slate,
        font=[gr.themes.Font("Inter"), gr.themes.Font("Segoe UI"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
        font_mono=[gr.themes.Font("JetBrains Mono"), gr.themes.Font("Cascadia Code"), gr.themes.Font("ui-monospace"), gr.themes.Font("monospace")],
    ).set(
        body_background_fill=PALETTE["canvas"],
        body_background_fill_dark=PALETTE["canvas"],
        body_text_color=PALETTE["ink"],
        body_text_color_dark=PALETTE["ink"],
        body_text_color_subdued=PALETTE["muted"],
        body_text_color_subdued_dark=PALETTE["muted"],
        background_fill_primary=PALETTE["surface"],
        background_fill_primary_dark=PALETTE["surface"],
        background_fill_secondary=PALETTE["surface_alt"],
        background_fill_secondary_dark=PALETTE["surface_alt"],
        block_background_fill=PALETTE["surface"],
        block_background_fill_dark=PALETTE["surface"],
        block_border_color=PALETTE["border"],
        block_border_color_dark=PALETTE["border"],
        block_border_width="1px",
        block_radius="8px",
        block_label_background_fill=PALETTE["surface_alt"],
        block_label_background_fill_dark=PALETTE["surface_alt"],
        block_label_text_color=PALETTE["ink"],
        block_label_text_color_dark=PALETTE["ink"],
        block_title_text_color=PALETTE["ink"],
        block_title_text_color_dark=PALETTE["ink"],
        block_info_text_color=PALETTE["muted"],
        block_info_text_color_dark=PALETTE["muted"],
        panel_background_fill=PALETTE["surface"],
        panel_background_fill_dark=PALETTE["surface"],
        panel_border_color=PALETTE["border"],
        panel_border_color_dark=PALETTE["border"],
        border_color_primary=PALETTE["border"],
        border_color_primary_dark=PALETTE["border"],
        border_color_accent=PALETTE["primary"],
        border_color_accent_dark=PALETTE["primary"],
        border_color_accent_subdued=PALETTE["border_strong"],
        border_color_accent_subdued_dark=PALETTE["border_strong"],
        code_background_fill=PALETTE["code_bg"],
        code_background_fill_dark=PALETTE["code_bg"],
        input_background_fill=PALETTE["surface_alt"],
        input_background_fill_dark=PALETTE["surface_alt"],
        input_background_fill_focus=PALETTE["surface_hover"],
        input_background_fill_focus_dark=PALETTE["surface_hover"],
        input_border_color=PALETTE["border"],
        input_border_color_dark=PALETTE["border"],
        input_border_color_focus=PALETTE["primary"],
        input_border_color_focus_dark=PALETTE["primary"],
        input_placeholder_color=PALETTE["muted"],
        input_placeholder_color_dark=PALETTE["muted"],
        button_primary_background_fill=PALETTE["primary"],
        button_primary_background_fill_dark=PALETTE["primary"],
        button_primary_background_fill_hover=PALETTE["primary_hover"],
        button_primary_background_fill_hover_dark=PALETTE["primary_hover"],
        button_primary_text_color=PALETTE["primary_ink"],
        button_primary_text_color_dark=PALETTE["primary_ink"],
        button_secondary_background_fill=PALETTE["surface_alt"],
        button_secondary_background_fill_dark=PALETTE["surface_alt"],
        button_secondary_background_fill_hover=PALETTE["surface_hover"],
        button_secondary_background_fill_hover_dark=PALETTE["surface_hover"],
        button_secondary_text_color=PALETTE["ink"],
        button_secondary_text_color_dark=PALETTE["ink"],
        button_secondary_border_color=PALETTE["border_strong"],
        button_secondary_border_color_dark=PALETTE["border_strong"],
        button_cancel_background_fill=PALETTE["missing_bg"],
        button_cancel_background_fill_dark=PALETTE["missing_bg"],
        button_cancel_background_fill_hover="rgba(239, 68, 68, 0.24)",
        button_cancel_background_fill_hover_dark="rgba(239, 68, 68, 0.24)",
        button_cancel_text_color=PALETTE["missing_fg"],
        button_cancel_text_color_dark=PALETTE["missing_fg"],
        button_cancel_border_color=PALETTE["missing_border"],
        button_cancel_border_color_dark=PALETTE["missing_border"],
        checkbox_background_color=PALETTE["surface_alt"],
        checkbox_background_color_dark=PALETTE["surface_alt"],
        checkbox_border_color=PALETTE["border_strong"],
        checkbox_border_color_dark=PALETTE["border_strong"],
        checkbox_label_background_fill=PALETTE["surface_alt"],
        checkbox_label_background_fill_dark=PALETTE["surface_alt"],
        checkbox_label_text_color=PALETTE["ink"],
        checkbox_label_text_color_dark=PALETTE["ink"],
        table_text_color=PALETTE["ink"],
        table_text_color_dark=PALETTE["ink"],
        table_even_background_fill=PALETTE["surface"],
        table_even_background_fill_dark=PALETTE["surface"],
        table_odd_background_fill=PALETTE["surface_alt"],
        table_odd_background_fill_dark=PALETTE["surface_alt"],
        table_border_color=PALETTE["border"],
        table_border_color_dark=PALETTE["border"],
        table_row_focus=PALETTE["surface_hover"],
        table_row_focus_dark=PALETTE["surface_hover"],
    )


def _tooltip_html(texto: str, label: str = "Información") -> str:
    safe_txt = html.escape(texto)
    safe_lbl = html.escape(label)
    return (
        '<span class="tip-wrap">'
        f'<span class="tip-trigger" tabindex="0" role="note" aria-label="{safe_lbl}">i</span>'
        f'<span class="tip-pop">{safe_txt}</span>'
        "</span>"
    )


def render_masthead() -> str:
    """Encabezado compacto y estructurado con ayuda emergente al pasar el cursor."""
    ayuda = (
        "Flujo guiado en 4 pasos sin data leakage: 1) Carga o busca datos y prepara Train/Val/Test (80/10/10). "
        "2) Entrena Automático (Auto-Train) o Manual usando solo Train y Validation. "
        "3) Revisa métricas reales una vez en Test aislado. 4) Predice o reutiliza modelos guardados."
    )
    return (
        '<header class="app-masthead">'
        '<div>'
        '<h1 class="app-masthead__title">AutoML Harness</h1>'
        '<p class="app-masthead__sub">PyTorch · Flujo guiado en 4 pasos · Sin data leakage</p>'
        "</div>"
        f"{_tooltip_html(ayuda, 'Información del flujo')}"
        "</header>"
    )


def render_section_tip(titulo: str, ayuda: str) -> str:
    """Título compacto de sección con explicación show-on-hover en el icono i."""
    return (
        '<div class="section-head">'
        f'<h3 class="section-head__title">{html.escape(titulo)}</h3>'
        f"{_tooltip_html(ayuda, titulo)}"
        "</div>"
    )


def render_llm_status(estado: dict[str, Any] | None = None, *, compact: bool = False) -> str:
    """Etiqueta de estado del LLM local (Qwen + Ollama) sin emojis, con tooltip explicativo."""
    est = estado or {}
    modelo = str(est.get("modelo") or "qwen2.5:3b")
    servidor = bool(est.get("servidor"))
    listo = bool(est.get("modelo_listo"))
    ayuda = (
        "Corre 100 % en local sin APIs de pago. Se activa automáticamente con «docker compose up» "
        "(descarga Qwen una sola vez en el volumen ollama_models) o apuntando a tu Ollama local con "
        "OLLAMA_HOST=http://host.docker.internal:11434."
    )
    if servidor and listo:
        texto = f"Asistente IA: Qwen local listo ({modelo})"
        ok = True
    elif servidor:
        texto = f"Asistente IA: descargando modelo {modelo}… (mientras tanto, modo básico)"
        ok = False
    else:
        texto = "Asistente IA: modo básico sin LLM (reglas)"
        ok = False

    if compact:
        cls = "lp-chip--ok" if ok else "lp-chip--warn"
        return f'<span class="lp-chip {cls}">{html.escape(texto)} {_tooltip_html(ayuda, "Estado de Ollama")}</span>'

    cls_alert = "harness-alert--ok" if ok else "harness-alert--warn"
    return (
        f'<div class="harness-alert {cls_alert} llm-pill-row" role="status">'
        f'<span>{html.escape(texto)}</span>'
        f'{_tooltip_html(ayuda, "Estado del asistente IA local")}'
        "</div>"
    )


def render_launchpad_hero(n_saved: int = 0, n_runs: int = 0, llm_estado: dict[str, Any] | None = None) -> str:
    """Portada centrada del menú principal con telemetría real del proyecto."""
    llm_chip = render_llm_status(llm_estado, compact=True) if llm_estado is not None else ""
    return (
        '<section class="lp-hero">'
        '<span class="lp-eyebrow">PYTORCH · ANTI-LEAKAGE STUDIO</span>'
        '<h1 class="lp-title">AutoML Harness</h1>'
        '<p class="lp-sub">'
        "Entrena redes neuronales paso a paso con partición 80/10/10 aislada o abre modelos "
        "guardados en la biblioteca persistente para predecir y simular escenarios."
        "</p>"
        '<div class="lp-telemetry">'
        f'<span class="lp-chip"><strong>{int(n_saved)}</strong> en biblioteca</span>'
        f'<span class="lp-chip"><strong>{int(n_runs)}</strong> corridas registradas</span>'
        '<span class="lp-chip">Partición <strong>80 / 10 / 10</strong></span>'
        f"{llm_chip}"
        "</div>"
        "</section>"
    )


def render_hub_card(kicker: str, title: str, desc: str, badges: list[str], ayuda: str) -> str:
    """Contenido HTML estructurado para cada tarjeta del menú principal."""
    pills = "".join(f'<span class="hub-pill">{html.escape(b)}</span>' for b in badges)
    return (
        '<div>'
        '<div class="hub-card__head">'
        f'<span class="hub-meta">{html.escape(kicker)}</span>'
        f"{_tooltip_html(ayuda, title)}"
        "</div>"
        f'<h2 class="hub-title">{html.escape(title)}</h2>'
        f'<p class="hub-desc">{html.escape(desc)}</p>'
        f'<div class="hub-pills">{pills}</div>'
        "</div>"
    )


def _split_rail_html(bundle: Any = None, eval_res: dict[str, Any] | None = None) -> str:
    test_done = bool(isinstance(eval_res, dict) and eval_res.get("headline"))
    if bundle is not None:
        s = bundle.split.sizes()
        if test_done:
            m_name, m_val = eval_res["headline"]
            estado = f"TEST {s['test']} [{m_name} {metrics.format_metric(m_name, m_val)}]"
        else:
            estado = f"TEST {s['test']} [SELLADO]"
        meta = f"TRAIN {s['train']} · VAL {s['val']} · <strong>{html.escape(estado)}</strong>"
        cls = "split-rail"
    else:
        meta = "80% TRAIN · 10% VAL · 10% TEST [SIN PREPARAR]"
        cls = "split-rail split-rail--pending"
    return (
        f'<div class="{cls}" aria-label="Integridad de partición 80/10/10">'
        '<div class="split-rail__bar">'
        '<span class="split-rail__seg--train"></span>'
        '<span class="split-rail__seg--val"></span>'
        '<span class="split-rail__seg--test"></span>'
        "</div>"
        f'<div class="split-rail__meta">{meta}</div>'
        "</div>"
    )


def render_stage_header(
    kicker: str,
    title: str,
    ayuda: str,
    *,
    bundle: Any = None,
    eval_res: dict[str, Any] | None = None,
    show_rail: bool = True,
) -> str:
    """Encabezado de ventana por etapa con riel de integridad 80/10/10 e icono i."""
    rail = _split_rail_html(bundle, eval_res) if show_rail else ""
    return (
        '<header class="stage-hdr">'
        '<div class="stage-hdr__left">'
        f'<span class="stage-kicker">{html.escape(kicker)}</span>'
        '<div class="stage-title-row">'
        f'<h2 class="stage-title">{html.escape(title)}</h2>'
        f"{_tooltip_html(ayuda, title)}"
        "</div>"
        "</div>"
        f"{rail}"
        "</header>"
    )


def render_view_breadcrumb(kicker: str, title: str, subtitle: str) -> str:
    """Barra superior limpia para vistas independientes (Biblioteca o Benchmarks)."""
    return (
        '<div class="view-crumb">'
        f'<span class="view-crumb__kicker">{html.escape(kicker)}</span>'
        f'<span class="view-crumb__title">{html.escape(title)}</span>'
        f'<span class="view-crumb__sub">· {html.escape(subtitle)}</span>'
        "</div>"
    )


def render_option_tip(etiqueta: str, ayuda: str) -> str:
    """Encabezado sutil para grupo de controles con icono i desplegable al hover."""
    return (
        '<div class="opt-head">'
        f'<span class="opt-head__label">{html.escape(etiqueta)}</span>'
        f"{_tooltip_html(ayuda, etiqueta)}"
        "</div>"
    )


def render_alert(mensajes: list[str], *, nivel: str = "warn", titulo: str | None = None) -> str:
    """Caja compacta de advertencia, confirmación o requisito faltante (sin emojis)."""
    limpios = [m.strip() for m in mensajes if str(m).strip()]
    if not limpios:
        return ""
    if nivel in ("missing", "error"):
        cls = "harness-alert--missing"
    elif nivel in ("ok", "success"):
        cls = "harness-alert--ok"
    else:
        cls = "harness-alert--warn"
    cabecera = f"<strong>{html.escape(titulo)}</strong>" if titulo else ""
    if len(limpios) == 1 and not titulo:
        cuerpo = html.escape(limpios[0])
    else:
        items = "".join(f"<li>{html.escape(m)}</li>" for m in limpios)
        cuerpo = f"{cabecera}<ul>{items}</ul>"
    role = "alert" if nivel in ("missing", "error") else "status"
    return f'<div class="harness-alert {cls}" role="{role}">{cuerpo}</div>'


def step_bar_updates(
    raw: dict[str, Any] | None = None,
    bundle: Any = None,
    result: Any = None,
    eval_res: dict[str, Any] | None = None,
    hp: dict[str, Any] | None = None,
    active_tab: str = "datos",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Calcula etiqueta, bloqueo (gating) y estado visual de los 5 botones de navegación."""
    if bundle is not None:
        sizes = bundle.split.sizes()
        lbl_datos = f"01 Datos · {sizes['train']}/{sizes['val']}/{sizes['test']}"
        cls_datos = ["step-btn", "step-done"]
    elif raw is not None:
        lbl_datos = "01 Datos · Falta preparar"
        cls_datos = ["step-btn", "step-missing"]
    else:
        lbl_datos = "01 Datos · Cargar"
        cls_datos = ["step-btn", "step-missing"]

    origen = str((hp or {}).get("origen") or "")
    has_res = result is not None and bool(getattr(result, "history", None))
    ent_unlocked = bundle is not None
    if not ent_unlocked:
        lbl_ent = "02 Entrenar · Completa paso 1"
        cls_ent = ["step-btn", "step-locked"]
    elif has_res:
        modo = "Auto" if "Auto" in origen else "Manual"
        lbl_ent = f"02 Entrenar · {modo} Ep.{result.best_epoch}"
        cls_ent = ["step-btn", "step-done"]
    else:
        lbl_ent = "02 Entrenar · Listo"
        cls_ent = ["step-btn", "step-ready"]

    test_unlocked = bool(eval_res is not None and eval_res.get("headline"))
    if test_unlocked:
        m_name, m_val = eval_res["headline"]
        lbl_test = f"03 Test · {m_name} {metrics.format_metric(m_name, m_val)}"
        cls_test = ["step-btn", "step-done"]
        lbl_usar = "04 Usar red · Lista"
        cls_usar = ["step-btn", "step-done"]
    else:
        lbl_test = "03 Test · Entrena primero"
        cls_test = ["step-btn", "step-locked"]
        lbl_usar = "04 Usar red · Biblioteca"
        cls_usar = ["step-btn", "step-ready"]

    cls_bench = ["step-btn", "step-ready" if active_tab == "benchmarks" else "step-locked"]

    tabs_meta = (
        ("datos", lbl_datos, cls_datos, True),
        ("entrenar", lbl_ent, cls_ent, ent_unlocked),
        ("test", lbl_test, cls_test, test_unlocked),
        ("usar", lbl_usar, cls_usar, True),
        ("benchmarks", "Benchmarks", cls_bench, True),
    )
    out = []
    for tid, lbl, cls, enabled in tabs_meta:
        full_cls = [*cls, "step-active"] if active_tab == tid else list(cls)
        out.append(gr.update(value=lbl, elem_classes=full_cls, interactive=enabled))
    return tuple(out)  # type: ignore[return-value]


def render_guide_bar(
    raw: dict[str, Any] | None = None,
    bundle: Any = None,
    result: Any = None,
    eval_res: dict[str, Any] | None = None,
    hp: dict[str, Any] | None = None,
    active_tab: str = "datos",
) -> tuple[str, dict[str, Any], str | None]:
    """Devuelve ``(html_banner, update_boton_siguiente, id_siguiente_tab)`` para guiar al usuario."""
    test_ready = bool(eval_res is not None and eval_res.get("headline"))
    if active_tab == "datos":
        if bundle is not None:
            sizes = bundle.split.sizes()
            txt = (
                f"Paso 1 completado · Datos partidos sin data leakage "
                f"(Train {sizes['train']} / Val {sizes['val']} / Test {sizes['test']}). Continúa al paso 2."
            )
            return (
                f'<div class="guide-bar guide-bar--ready" role="status">{html.escape(txt)}</div>',
                gr.update(value="Continuar a 2 · Entrenar →", visible=True, interactive=True),
                "entrenar",
            )
        if raw is not None:
            txt = "Paso 1 de 4 · Confirma la variable a predecir y pulsa «Preparar datos (80 / 10 / 10)»."
            return (
                f'<div class="guide-bar guide-bar--info" role="status">{html.escape(txt)}</div>',
                gr.update(visible=False),
                None,
            )
        txt = "Paso 1 de 4 · Elige un dataset incluido, sube un archivo o busca una tabla web."
        return (
            f'<div class="guide-bar guide-bar--missing" role="status">{html.escape(txt)}</div>',
            gr.update(visible=False),
            None,
        )

    if active_tab == "entrenar":
        if test_ready:
            txt = "Paso 2 completado · Modelo entrenado y evaluado una vez en Test. Revisa las métricas."
            return (
                f'<div class="guide-bar guide-bar--ready" role="status">{html.escape(txt)}</div>',
                gr.update(value="Ver resultados en 3 · Test →", visible=True, interactive=True),
                "test",
            )
        txt = "Paso 2 de 4 · Elige Automático (Auto-Train) o Manual — ambos generan tu modelo final — y pulsa ejecutar."
        return (
            f'<div class="guide-bar guide-bar--info" role="status">{html.escape(txt)}</div>',
            gr.update(visible=False),
            None,
        )

    if active_tab == "test":
        if test_ready:
            txt = "Paso 3 de 4 · Resultado real en Test aislado listo. Ahora puedes probar predicciones o simular escenarios."
            return (
                f'<div class="guide-bar guide-bar--ready" role="status">{html.escape(txt)}</div>',
                gr.update(value="Ir a 4 · Usar red →", visible=True, interactive=True),
                "usar",
            )
        txt = "Paso 3 de 4 · Evalúa un modelo entrenado para ver métricas en Test."
        return (
            f'<div class="guide-bar guide-bar--info" role="status">{html.escape(txt)}</div>',
            gr.update(visible=False),
            None,
        )

    if active_tab == "usar":
        txt = "Paso 4 de 4 · Usa tu modelo recién entrenado o recarga cualquier red guardada en la biblioteca persistente."
        return (
            f'<div class="guide-bar guide-bar--info" role="status">{html.escape(txt)}</div>',
            gr.update(visible=False),
            None,
        )

    txt = "Referencia · Historial persistente de corridas y benchmarks reproducibles del proyecto."
    return (
        f'<div class="guide-bar guide-bar--info" role="status">{html.escape(txt)}</div>',
        gr.update(visible=False),
        None,
    )


def render_pipeline_strip(
    raw: dict[str, Any] | None = None,
    bundle: Any = None,
    result: Any = None,
    eval_res: dict[str, Any] | None = None,
    hp: dict[str, Any] | None = None,
) -> str:
    """Resumen HTML limpio sin emojis del estado actual del pipeline."""
    upds = step_bar_updates(raw, bundle, result, eval_res, hp)
    chips = " · ".join(html.escape(str(u["value"])) for u in upds)
    return f'<div class="harness-alert harness-alert--warn" role="status">{chips}</div>'


# ---------------------------------------------------------------------------
# Advertencias en vivo al mover controles con efectos adversos
# ---------------------------------------------------------------------------


def advertencias_preprocesamiento(scaling: str, max_onehot: int | float, drop_dups: bool) -> list[str]:
    avisos: list[str] = []
    if scaling == "none":
        avisos.append(
            "Escalado en 'none': las columnas con escalas muy distintas pueden volver inestable el entrenamiento."
        )
    if float(max_onehot or 10) > 25:
        avisos.append(
            f"Máx. categorías one-hot = {int(max_onehot)}: muchas columnas binarias pueden causar sobreajuste en tablas chicas."
        )
    if not drop_dups:
        avisos.append(
            "Conservando duplicados: si hay filas repetidas, podrían quedar unas en Train y otras idénticas en Test."
        )
    return avisos


def advertencias_entrenamiento(
    bundle: Any,
    lr: Any,
    batch: Any,
    epochs: Any,
    hidden: str,
    dropout: Any,
    wd: Any,
    patience: Any,
    batch_norm: bool,
    class_weights: bool,
    augment: bool,
) -> list[str]:
    avisos: list[str] = []
    try:
        lr_f = float(lr)
        if lr_f <= 0:
            avisos.append("Learning rate <= 0: la red no actualizará sus pesos.")
        elif lr_f >= 0.05:
            avisos.append(f"Learning rate alto ({lr_f:g}): puede hacer oscilar o divergir la pérdida.")
        elif lr_f <= 1e-5:
            avisos.append(f"Learning rate muy bajo ({lr_f:g}): puede necesitar muchas épocas para avanzar.")
    except (TypeError, ValueError):
        avisos.append("Learning rate inválido.")

    try:
        drop_f = float(dropout)
        if drop_f >= 0.5:
            avisos.append(f"Dropout alto ({drop_f:.2f}): puede causar subajuste y perder señal útil.")
    except (TypeError, ValueError):
        pass

    try:
        wd_f = float(wd)
        if wd_f >= 0.05:
            avisos.append(f"Weight decay muy alto ({wd_f:g}): penaliza demasiado los pesos y puede subajustar.")
    except (TypeError, ValueError):
        pass

    try:
        pat_i = int(patience)
        ep_i = int(epochs)
        if pat_i > ep_i:
            avisos.append(f"Paciencia ({pat_i}) mayor que épocas máximas ({ep_i}): Early Stopping nunca se activará.")
        elif pat_i <= 2 and ep_i >= 20:
            avisos.append(f"Paciencia muy corta ({pat_i}): el entrenamiento podría cortarse por ruido en Validation.")
    except (TypeError, ValueError):
        pass

    if batch_norm and str(batch) == "8":
        avisos.append("BatchNorm con batch size 8: las medias por lote son ruidosas; considera batch >= 16.")

    if bundle is not None:
        if augment and getattr(bundle, "kind", None) != "image":
            avisos.append("Data augmentation solo aplica a imágenes; se ignorará en datos tabulares.")
        if class_weights and getattr(bundle, "task", None) == "regression":
            avisos.append("Pesos por clase no aplican en regresión.")
        try:
            capas = [int(x.strip()) for x in str(hidden or "").split(",") if x.strip()]
            n_train = len(bundle.y_train)
            if sum(capas) > 256 and n_train < 200:
                avisos.append(f"Red grande ({hidden}) para solo {n_train} filas de Train: alto riesgo de sobreajuste.")
        except ValueError:
            avisos.append("Capas ocultas inválidas: usa enteros separados por coma (ej. 64, 32).")
    return avisos


def advertencias_autotrain(
    n_trials: Any,
    search_epochs: Any,
    retrain_epochs: Any,
    auto_mode: bool,
) -> list[str]:
    avisos: list[str] = []
    try:
        tr = int(n_trials)
        ep = int(search_epochs)
        ret = int(retrain_epochs)
        if tr >= 25 and ep >= 60:
            avisos.append(
                f"{tr} intentos con hasta {ep} épocas pueden tardar varios minutos en CPU."
            )
        elif tr <= 3:
            avisos.append("Con <= 3 intentos la búsqueda explora muy pocas combinaciones.")
        if ret > 0 and ret <= ep:
            avisos.append(
                f"Reentrenamiento final ({ret}) <= épocas de búsqueda ({ep}): el ganador casi no tendrá épocas extra."
            )
    except (TypeError, ValueError):
        pass
    if not auto_mode:
        avisos.append("Auto-Train inteligente apagado: optimizará val_loss plano sin adaptar pesos por desbalance.")
    return avisos
