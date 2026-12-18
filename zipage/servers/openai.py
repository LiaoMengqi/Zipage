"""Minimal OpenAI-compatible online server for Zipage.

Requires: pip install fastapi uvicorn
Run: zipage-serve /path/to/model --port 8000
(or: python examples/openai_server.py --model /path/to/model --port 8000)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from zipage import SamplingParams, ZipLLM
from zipage.engine.detokenizer import IncrementalDetokenizer


def _normalize_stop(stop) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return [s for s in stop if s]


def _finish_reason(reason: str | None) -> str:
    if reason in ("length", "stop"):
        return reason
    return "stop"


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def build_app(
    llm: ZipLLM,
    model_name: str,
    default_temperature: float = 1.0,
    default_max_tokens: int = 64,
    enable_thinking: bool = False,
) -> FastAPI:
    app = FastAPI(title="Zipage OpenAI-compatible API")
    from zipage.servers.monitoring import engine_health, register_monitoring_routes

    register_monitoring_routes(app, llm, model_name)
    next_async = asyncio.to_thread

    @app.get("/health")
    async def health():
        snapshot = engine_health(llm)
        status_code = 200 if snapshot["status"] == "ok" else 503
        return JSONResponse(snapshot, status_code=status_code)

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "zipage",
                }
            ],
        }

    @app.post("/abort")
    async def abort(request: Request):
        body = await request.json()
        request_id = body.get("request_id")
        if request_id is None:
            return JSONResponse({"error": "request_id is required"}, status_code=400)
        ok = llm.abort(request_id, reason=body.get("reason", "abort"))
        return {"aborted": ok}

    async def _next_event(handle):
        return await next_async(handle.get)

    async def _collect(handle, stop_strings, stop_token_ids):
        detokenizer = IncrementalDetokenizer(
            llm.tokenizer,
            stop_strings=stop_strings,
            stop_token_ids=stop_token_ids,
        )
        text_parts: list[str] = []
        token_ids: list[int] = []
        finish_reason = "stop"
        stopped = False
        while True:
            event = await _next_event(handle)
            if event.error:
                raise RuntimeError(event.error)
            for token_id in event.token_ids:
                token_ids.append(token_id)
                delta, stop_hit = detokenizer.add_token(token_id)
                if delta:
                    text_parts.append(delta)
                if stop_hit:
                    llm.abort(handle.request_id, reason="stop")
                    stopped = True
                    finish_reason = "stop"
                    break
            if stopped:
                break
            if event.finished:
                if event.finish_reason != "abort":
                    tail = detokenizer.finish()
                    if tail:
                        text_parts.append(tail)
                finish_reason = _finish_reason(event.finish_reason)
                break
        return "".join(text_parts), token_ids, finish_reason

    async def _stream(handle, stop_strings, stop_token_ids, chat: bool):
        detokenizer = IncrementalDetokenizer(
            llm.tokenizer,
            stop_strings=stop_strings,
            stop_token_ids=stop_token_ids,
        )
        created = int(time.time())
        request_id = handle.request_id
        def chunk(content: str, finish_reason=None):
            if chat:
                delta = {"role": "assistant", "content": content} if content else {}
                return {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
            return {
                "id": request_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": content,
                        "finish_reason": finish_reason,
                    }
                ],
            }

        completed = False
        try:
            while True:
                event = await _next_event(handle)
                if event.error:
                    yield _sse({"error": event.error})
                    yield "data: [DONE]\n\n"
                    return
                for token_id in event.token_ids:
                    delta, stop_hit = detokenizer.add_token(token_id)
                    if delta:
                        yield _sse(chunk(delta))
                    if stop_hit:
                        llm.abort(request_id, reason="stop")
                        completed = True
                        yield _sse(chunk("", "stop"))
                        yield "data: [DONE]\n\n"
                        return
                if event.finished:
                    if event.finish_reason != "abort":
                        tail = detokenizer.finish()
                        if tail:
                            yield _sse(chunk(tail))
                    completed = True
                    yield _sse(chunk("", _finish_reason(event.finish_reason)))
                    yield "data: [DONE]\n\n"
                    return
        except Exception as exc:
            yield _sse({"error": str(exc)})
            yield "data: [DONE]\n\n"
        finally:
            if not completed:
                # Client disconnected or stream cancelled: free the request.
                llm.abort(request_id, reason="abort")

    async def _handle_completion(body: dict, prompt, chat: bool):
        if prompt is None:
            return JSONResponse({"error": "prompt is required"}, status_code=400)
        temperature = float(body.get("temperature", default_temperature))
        if temperature <= 1e-10:
            temperature = 1e-9
        max_tokens = int(
            body.get(
                "max_tokens",
                body.get("max_completion_tokens", default_max_tokens),
            )
        )
        if max_tokens <= 0:
            return JSONResponse({"error": "max_tokens must be positive"}, status_code=400)
        try:
            priority = int(body.get("priority", 0) or 0)
        except (TypeError, ValueError):
            return JSONResponse(
                {"error": "priority must be an integer"}, status_code=400
            )
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            ignore_eos=bool(body.get("ignore_eos", False)),
            priority=priority,
        )
        stop_strings = _normalize_stop(body.get("stop"))
        stop_token_ids = body.get("stop_token_ids") or []
        request_id = body.get("request_id") or f"req-{uuid.uuid4().hex}"
        try:
            handle = llm.add_request(
                prompt,
                sampling_params,
                request_id=request_id,
                stream=True,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            if int(getattr(exc, "status_code", 500) or 500) == 429:
                return JSONResponse({"error": str(exc)}, status_code=429)
            raise

        if body.get("stream", False):
            return StreamingResponse(
                _stream(handle, stop_strings, stop_token_ids, chat),
                media_type="text/event-stream",
            )

        text, token_ids, finish_reason = await _collect(
            handle, stop_strings, stop_token_ids
        )
        created = int(time.time())
        if chat:
            return {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": len(handle.seq.prompt_token_ids),
                    "completion_tokens": len(token_ids),
                    "total_tokens": len(handle.seq.prompt_token_ids) + len(token_ids),
                },
            }
        return {
            "id": request_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "token_ids": token_ids,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(handle.seq.prompt_token_ids),
                "completion_tokens": len(token_ids),
                "total_tokens": len(handle.seq.prompt_token_ids) + len(token_ids),
            },
        }

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else None
        return await _handle_completion(body, prompt, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages")
        if not messages:
            return JSONResponse({"error": "messages is required"}, status_code=400)
        try:
            prompt = llm.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except Exception:
            prompt = "\n".join(
                str(message.get("content", "")) for message in messages
            )
        return await _handle_completion(body, prompt, chat=True)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max_cache_blocks_per_seq", type=int, default=19)
    parser.add_argument("--max_num_batched_tokens", type=int, default=8192)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--max_num_seqs", type=int, default=128)
    parser.add_argument("--enable_async_compress", action="store_true")
    parser.add_argument("--enable_hybrid_engine", action="store_true")
    parser.add_argument("--enable_prefix_cache", action="store_true")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    args = parser.parse_args()

    import uvicorn

    llm = ZipLLM(
        args.model,
        max_cache_blocks_per_seq=args.max_cache_blocks_per_seq,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_async_compress=args.enable_async_compress,
        enable_hybrid_engine=args.enable_hybrid_engine,
        enable_prefix_cache=args.enable_prefix_cache,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    llm.start()
    app = build_app(llm, args.model)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        llm.stop()
        llm.exit()


if __name__ == "__main__":
    main()
