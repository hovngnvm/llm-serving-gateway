"""FastAPI gateway entrypoint and web playground."""

import copy
import hashlib
import time
import uuid
from typing import Any
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Security, Depends, Request, BackgroundTasks
from fastapi.security.api_key import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import httpx
from prometheus_fastapi_instrumentator import Instrumentator

from gateway.app.config import STATIC_DIR, settings, ensure_directories
from gateway.app.utils.logger import get_logger
from gateway.app.core.presidio_engine import presidio_engine
from gateway.app.core.semantic_cache import semantic_cache
from gateway.app.core.output_validator import output_validator, FinancialTransactionSchema
from gateway.app.core.guardrails_engine import guardrails_engine
from gateway.app.core.intent_router import intent_router
from gateway.app.db.neon_audit_logger import neon_audit_logger

logger = get_logger(__name__)

MAX_OUTPUT_TOKENS_CEILING = 512
DEFAULT_FALLBACK_IP = "127.0.0.1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=3.0, read=60.0, write=10.0, pool=10.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
    )
    logger.info("AI Serving & Security Gateway initialized with connection pooling.")
    try:
        await neon_audit_logger.init_db()
    except Exception as e:
        logger.warning(f"Neon DB initialization notice: {e}")
    neon_audit_logger.start()
    yield
    await neon_audit_logger.close()
    if hasattr(app.state, "http_client") and app.state.http_client:
        await app.state.http_client.aclose()


app = FastAPI(
    title="AI Serving & Security Gateway",
    description="High-Performance LLM Serving, Semantic Caching & Privacy Guardrails.",
    version="1.0.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app, endpoint=settings.prometheus_metrics_path)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False, response_model=None)
@app.get("/playground", include_in_schema=False, response_model=None)
async def serve_playground():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "AI Serving & Security Gateway Live. Open /docs for Swagger UI."}


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    if not api_key or api_key != settings.gateway_api_key:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Invalid or missing X-API-Key in request header.",
        )
    return api_key


class MessageItem(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default="auto")
    messages: list[MessageItem]
    temperature: float | None = 0.2
    max_tokens: int | None = 512


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "healthy",
        "gateway_version": "1.0.0",
        "model": settings.vllm_model_name,
        "semantic_cache": {
            "hits": semantic_cache.hit_count,
            "misses": semantic_cache.miss_count,
        },
        "schema_validations": output_validator.validation_count,
        "json_auto_repairs": output_validator.auto_repair_count,
    }


@app.get("/v1/models")
async def list_available_models() -> dict[str, Any]:
    """Return the available base model and registered LoRA adapters."""
    return {
        "object": "list",
        "data": intent_router.get_registered_models()
    }


def _unmask_nested(obj: Any, mapping: dict[str, str]) -> Any:
    """Recursively restore PII placeholders inside strings, dicts, and lists."""
    if not mapping:
        return obj
    if isinstance(obj, str):
        return presidio_engine.unmask_text(obj, mapping)
    if isinstance(obj, list):
        return [_unmask_nested(item, mapping) for item in obj]
    if isinstance(obj, dict):
        return {k: _unmask_nested(v, mapping) for k, v in obj.items()}
    return obj


def _unmask_formats(masked_formats: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    """Return a copy of masked formats with only LLM output fields unmasked (keeping masked_prompt masked)."""
    out = dict(masked_formats)
    if "structured_data" in out:
        out["structured_data"] = _unmask_nested(out["structured_data"], mapping)
    for key in ("text_summary", "markdown_report"):
        if key in out:
            out[key] = presidio_engine.unmask_text(out[key], mapping)
    return out


def _audit_formats(masked_formats: dict[str, Any]) -> dict[str, Any]:
    """Return an audit-safe copy of masked formats with raw base64 images omitted."""
    out = dict(masked_formats)
    if "redacted_image_base64" in out:
        out["redacted_image_base64"] = "[REDACTED_IMAGE_OMITTED]"
    return out


@app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
async def chat_completions(
    request_data: ChatCompletionRequest,
    http_request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    start_time = time.time()
    request_id = f"req-{uuid.uuid4().hex[:12]}"
    client_ip = http_request.client.host if http_request.client else DEFAULT_FALLBACK_IP

    raw_prompt = ""
    masked_user_prompt = ""
    active_user_prompt = ""
    active_system_prompt = ""
    raw_images_b64: list[str] = []
    masked_messages = []
    pii_mapping: dict[str, str] = {}
    request_entity_counters: dict[str, int] = {}
    total_pii_count = 0

    for msg in request_data.messages:
        role = msg.role
        content = msg.content
        if role == "system" and isinstance(content, str):
            active_system_prompt = content
        if isinstance(content, str):
            masked_text, m_map, cnt = presidio_engine.mask_text(
                content, entity_counters=request_entity_counters
            )
            pii_mapping.update(m_map)
            total_pii_count += cnt
            if role == "user":
                raw_prompt += content + "\n"
                masked_user_prompt += masked_text + "\n"
                active_user_prompt = content
            masked_messages.append({"role": role, "content": masked_text})
        elif isinstance(content, list):
            raw_text_parts = []
            masked_text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_val = part.get("text", "")
                    masked_text, m_map, cnt = presidio_engine.mask_text(
                        text_val, entity_counters=request_entity_counters
                    )
                    pii_mapping.update(m_map)
                    total_pii_count += cnt
                    if role == "user":
                        raw_prompt += text_val + "\n"
                        masked_user_prompt += masked_text + "\n"
                    raw_text_parts.append(text_val)
                    masked_text_parts.append(masked_text)
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    img_url = part.get("image_url", {}).get("url", "")
                    if "base64" in img_url:
                        raw_images_b64.append(img_url)
            if role == "user" and raw_text_parts:
                active_user_prompt = " ".join(raw_text_parts)
            joined_masked = "\n".join(t for t in masked_text_parts if t)
            if joined_masked:
                masked_messages.append({"role": role, "content": joined_masked})
        else:
            masked_messages.append({"role": role, "content": str(content)})

    raw_prompt = raw_prompt.strip()
    masked_user_prompt = masked_user_prompt.strip()
    active_user_prompt = active_user_prompt.strip() or raw_prompt

    redacted_image_preview = ""
    ocr_masked_text_parts: list[str] = []
    if raw_images_b64:
        ocr_entity_counters: dict[str, int] = {}
        for img_b64 in raw_images_b64:
            img_preview, img_ocr_text, img_mapping, img_pii_count = presidio_engine.process_multimodal_ocr(
                img_b64, entity_counters=ocr_entity_counters
            )
            if img_preview and not redacted_image_preview:
                redacted_image_preview = img_preview
            pii_mapping.update(img_mapping)
            total_pii_count += img_pii_count
            if img_ocr_text:
                ocr_masked_text_parts.append(img_ocr_text)

    ocr_masked_text = "\n".join(ocr_masked_text_parts).strip()
    if ocr_masked_text:
        ocr_block = f"\n\n--- OCR EXTRACTED TEXT (SANITIZED) ---\n{ocr_masked_text}"
        if masked_messages and masked_messages[-1]["role"] == "user":
            masked_messages[-1]["content"] = f"{masked_messages[-1]['content']}{ocr_block}"
        else:
            masked_messages.append({"role": "user", "content": f"Extract invoice:{ocr_block}"})
    elif not masked_messages:
        masked_messages.append({"role": "user", "content": "Extract document details."})

    guardrails_input = "\n".join(part for part in (raw_prompt, ocr_masked_text) if part)
    is_safe, violation_msg = guardrails_engine.validate_input(guardrails_input)
    if not is_safe:
        raise HTTPException(status_code=400, detail=violation_msg)

    routing_prompt = "\n".join(part for part in (active_user_prompt, ocr_masked_text) if part)
    route_decision = intent_router.resolve_model(
        prompt=routing_prompt,
        requested_model=request_data.model,
    )
    resolved_model = route_decision["target_model"]
    logger.info(f"Route Decision: {route_decision['reason']}")

    is_multi_turn = len([m for m in request_data.messages if m.role != "system"]) > 1
    can_use_cache = (not raw_images_b64) and (not is_multi_turn) and bool(masked_user_prompt)
    sys_hash = hashlib.sha256(active_system_prompt.encode("utf-8")).hexdigest()[:12]
    cache_scope = f"{resolved_model or settings.vllm_model_name}:{sys_hash}"

    cached_payload = await semantic_cache.get(masked_user_prompt, scope_key=cache_scope) if can_use_cache else None
    if cached_payload and can_use_cache:
        execution_time_ms = (time.time() - start_time) * 1000
        # ponytail: unmask dynamically with current session mapping; never leak previous users' PII
        hit_response = copy.deepcopy(cached_payload)
        hit_response["request_id"] = request_id
        hit_response["meta"]["cached_hit"] = True
        hit_response["meta"]["execution_time_ms"] = round(execution_time_ms, 2)
        cached_model_id = hit_response["meta"].get("model_id") or resolved_model
        hit_response["meta"]["model_id"] = cached_model_id
        cached_formats = dict(hit_response.get("formats", {}))
        if "formats" in hit_response:
            cached_formats["masked_prompt"] = masked_user_prompt
            hit_response["formats"] = _unmask_formats(cached_formats, pii_mapping)
        audit_formats = _audit_formats(cached_formats)
        background_tasks.add_task(
            neon_audit_logger.log_request,
            request_id=request_id,
            client_ip=client_ip,
            masked_prompt=masked_user_prompt,
            model_id=cached_model_id,
            response_formats=audit_formats,
            pii_count=total_pii_count,
            cached_hit=True,
            execution_time_ms=execution_time_ms,
            status_code=200,
        )
        return hit_response

    effective_model = resolved_model or settings.vllm_model_name
    raw_llm_response = ""
    max_tokens_clamped = min(request_data.max_tokens or MAX_OUTPUT_TOKENS_CEILING, MAX_OUTPUT_TOKENS_CEILING)
    client = getattr(http_request.app.state, "http_client", None) or httpx.AsyncClient(
        timeout=httpx.Timeout(connect=3.0, read=60.0, write=10.0, pool=10.0)
    )

    try:
        vllm_payload = {
            "model": effective_model,
            "messages": masked_messages,
            "temperature": request_data.temperature,
            "max_tokens": max_tokens_clamped,
        }
        resp = await client.post(
            f"{settings.vllm_base_url}/chat/completions",
            json=vllm_payload,
        )
        if resp.status_code == 404 and effective_model != settings.vllm_model_name:
            logger.warning(
                f"vLLM returned 404 for adapter '{effective_model}'; falling back to base model '{settings.vllm_model_name}'."
            )
            effective_model = settings.vllm_model_name
            vllm_payload = {**vllm_payload, "model": effective_model}
            resp = await client.post(
                f"{settings.vllm_base_url}/chat/completions",
                json=vllm_payload,
            )
        if resp.status_code == 200:
            vllm_data = resp.json()
            raw_llm_response = vllm_data["choices"][0]["message"]["content"]
        else:
            logger.error(f"vLLM returned HTTP {resp.status_code}: {resp.text}")
            raise Exception(f"vLLM status {resp.status_code}: {resp.text}")
    except Exception as e:
        logger.error(f"vLLM inference serving error: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"AI Inference Engine is currently initializing or unreachable ({type(e).__name__}). Please ensure vLLM is loaded.",
        )

    is_output_safe, output_violation = guardrails_engine.validate_output(
        raw_llm_response, system_prompt=active_system_prompt
    )
    if not is_output_safe:
        raise HTTPException(status_code=502, detail=output_violation)

    target_schema = FinancialTransactionSchema if (resolved_model == "financial_adapter" or "financial" in str(resolved_model).lower()) else None
    parsed_json, is_valid, validation_errors, was_repaired = output_validator.parse_and_validate(
        raw_llm_response,
        schema_class=target_schema,
    )

    masked_formats: dict[str, Any] = {
        "text_summary": raw_llm_response,
        "markdown_report": raw_llm_response,
    }
    if masked_user_prompt or ocr_masked_text:
        masked_formats["masked_prompt"] = masked_user_prompt or f"[OCR Masked]\n{ocr_masked_text}"
    if parsed_json and isinstance(parsed_json, dict) and not parsed_json.get("error"):
        masked_formats["structured_data"] = parsed_json
    if redacted_image_preview:
        masked_formats["redacted_image_base64"] = redacted_image_preview

    if target_schema and not is_valid and validation_errors:
        masked_formats["validation_errors"] = validation_errors
        response_status = "validation_warning"
    else:
        response_status = "success"

    formats = _unmask_formats(masked_formats, pii_mapping)
    execution_time_ms = (time.time() - start_time) * 1000

    response_payload = {
        "request_id": request_id,
        "status": response_status,
        "meta": {
            "execution_time_ms": round(execution_time_ms, 2),
            "pii_redacted_count": total_pii_count,
            "cached_hit": False,
            "json_auto_repaired": was_repaired,
            "schema_validated": is_valid,
            "model_id": effective_model,
        },
        "formats": formats,
    }

    audit_prompt = masked_user_prompt or (f"[OCR Masked]\n{ocr_masked_text}" if ocr_masked_text else "")
    background_tasks.add_task(
        neon_audit_logger.log_request,
        request_id=request_id,
        client_ip=client_ip,
        masked_prompt=audit_prompt,
        model_id=effective_model,
        response_formats=_audit_formats(masked_formats),
        pii_count=total_pii_count,
        cached_hit=False,
        execution_time_ms=execution_time_ms,
        status_code=200,
    )

    if can_use_cache:
        # ponytail: cache invariant masked representation to prevent cross-session PII leakage
        background_tasks.add_task(
            semantic_cache.set,
            prompt=masked_user_prompt,
            payload={**response_payload, "formats": masked_formats},
            scope_key=cache_scope,
        )

    return response_payload


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("gateway.app.main:app", host=settings.gateway_host, port=settings.gateway_port, reload=True)
