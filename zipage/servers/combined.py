"""Combined Anthropic + OpenAI compatible FastAPI server for Zipage."""

from __future__ import annotations

import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from zipage import ZipLLM
from zipage.servers.anthropic import build_app as build_anthropic_app
from zipage.servers.openai import build_app as build_openai_app
from zipage.servers.monitoring import engine_health, register_monitoring_routes


def build_app(
    llm: ZipLLM,
    model_name: str,
    default_temperature: float = 0.7,
    default_max_tokens: int = 4096,
    max_conversations: int = 256,
    session_idle_timeout: float = 3600.0,
    log_requests: bool = False,
    thinking_mode: str = "auto",
    request_log_path: str | None = None,
) -> FastAPI:
    anthropic_app = build_anthropic_app(
        llm,
        model_name,
        default_temperature=default_temperature,
        default_max_tokens=default_max_tokens,
        max_conversations=max_conversations,
        session_idle_timeout=session_idle_timeout,
        log_requests=log_requests,
        thinking_mode=thinking_mode,
        request_log_path=request_log_path,
    )
    openai_app = build_openai_app(
        llm,
        model_name,
        default_temperature=default_temperature,
        default_max_tokens=default_max_tokens,
        enable_thinking=(thinking_mode == "on"),
    )

    app = FastAPI(title="Zipage API (Anthropic + OpenAI compatible)")
    register_monitoring_routes(app, llm, model_name)

    @app.get("/health")
    async def health():
        snapshot = engine_health(llm)
        status_code = 200 if snapshot["status"] == "ok" else 503
        return JSONResponse(snapshot, status_code=status_code)

    def _model_payload() -> dict:
        return {
            "id": model_name,
            "object": "model",
            "type": "model",
            "display_name": model_name,
            "created": int(time.time()),
            "created_at": "2025-01-01T00:00:00Z",
            "owned_by": "zipage",
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [_model_payload()],
            "has_more": False,
            "first_id": model_name,
            "last_id": model_name,
        }

    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str):
        if model_id != model_name:
            return JSONResponse(
                {
                    "type": "error",
                    "error": {
                        "type": "not_found_error",
                        "message": f"model not found: {model_id}",
                    },
                },
                status_code=404,
            )
        return _model_payload()

    merged_paths = {
        "/health",
        "/v1/models",
        "/v1/models/{model_id}",
        "/stats",
        "/monitor",
        "/metrics",
        "/reset",
        "/admin/reset",
    }
    for sub_app in (anthropic_app, openai_app):
        for route in sub_app.routes:
            if not isinstance(route, APIRoute):
                continue
            if route.path in merged_paths:
                continue
            app.add_api_route(
                route.path,
                route.endpoint,
                methods=sorted(route.methods or ["POST"]),
            )

    return app
