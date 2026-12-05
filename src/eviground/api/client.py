"""Configured OpenAI-compatible multimodal Chat Completions client."""

from __future__ import annotations
import base64
from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import requests
from PIL import Image

_TEXT_ENDPOINT = "https://open.bigmodel.cn/api/paas/v4"
_HUAWEI_TEXT_ENDPOINT = "https://api.modelarts-maas.com/v2"
_TEXT_MODEL = "glm-5.3"
_text_parser_provider = ContextVar("text_parser_provider", default=None)


@contextmanager
def query_parser_route():
    """Use the optional text backend only for query parsing and its repairs."""
    provider = None
    if os.getenv("EVIGROUND_HUAWEI_TEXT_API_KEY", "").strip():
        provider = "huawei"
    elif os.getenv("EVIGROUND_ZHIPU_TEXT_API_KEY", "").strip():
        provider = "zhipu"
    token = _text_parser_provider.set(provider)
    try:
        yield
    finally:
        _text_parser_provider.reset(token)


class APIError(ValueError):
    """Structured model API failure with redacted diagnostics."""

    def __init__(self, message: str, *, diagnostic: dict[str, Any] | None = None):
        super().__init__(message)
        self.diagnostic = diagnostic or {}


def api_concurrency() -> int:
    """Maximum number of simultaneous outbound model requests per host."""
    raw = os.getenv("EVIGROUND_API_CONCURRENCY", "4").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise APIError("EVIGROUND_API_CONCURRENCY must be a positive integer") from exc
    if value < 1:
        raise APIError("EVIGROUND_API_CONCURRENCY must be a positive integer")
    return value


def api_slot_dir() -> Path:
    configured = os.getenv("EVIGROUND_API_SLOT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    identity = f"{os.getuid()}-{api_provider()}"
    return Path(tempfile.gettempdir()) / f"eviground-api-slots-{identity}"


@contextmanager
def api_request_slot():
    """Acquire one cross-process slot before sending an outbound API request."""
    from eviground.evaluation.run_storage import ensure_run_writable

    slot_dir = api_slot_dir()
    ensure_run_writable(slot_dir)
    slot_dir.mkdir(parents=True, exist_ok=True)
    limit = api_concurrency()
    started = time.perf_counter()
    while True:
        for index in range(limit):
            path = slot_dir / f"slot-{index}.lock"
            handle = path.open("a+")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield round(time.perf_counter() - started, 4)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(0.05)


def api_provider() -> str:
    if os.getenv("EVIGROUND_API_PROVIDER", "openai").strip().lower() != "openai":
        raise APIError("EviGround requires EVIGROUND_API_PROVIDER=openai")
    return "openai"


def thinking_enabled() -> bool:
    raw = os.getenv("EVIGROUND_ENABLE_THINKING", "0").strip()
    if raw not in ("0", "1"):
        raise APIError("EVIGROUND_ENABLE_THINKING must be 0 or 1")
    return raw == "1"


def thinking_token_floor() -> int:
    raw = os.getenv("EVIGROUND_THINKING_TOKEN_FLOOR", "8192").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise APIError(
            "EVIGROUND_THINKING_TOKEN_FLOOR must be a positive integer"
        ) from exc
    if value < 1:
        raise APIError("EVIGROUND_THINKING_TOKEN_FLOOR must be a positive integer")
    return value


def request_options(
    max_tokens: int,
    temperature: float | None,
    json_mode: bool,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    provider = api_provider()
    if type(max_tokens) is not int or max_tokens < 1:
        raise APIError("max_tokens must be a positive integer")
    if _text_parser_provider.get():
        if response_schema is not None:
            if not json_mode or response_schema.get("strict") is not True:
                raise APIError("Text parser schema requires strict JSON mode")
            from jsonschema import Draft202012Validator

            Draft202012Validator.check_schema(response_schema["schema"])
        if _text_parser_provider.get() == "huawei":
            return {
                "max_tokens": max(max_tokens, 4096),
                "chat_template_kwargs": {"thinking": True},
                "reasoning_effort": "low",
                "temperature": 0.01 if temperature is None else temperature,
            }
        return {
            "max_tokens": max(max_tokens, 4096),
            "thinking": {"type": "enabled"},
            "reasoning_effort": "low",
            "temperature": 0.01 if temperature is None else temperature,
            **({"response_format": {"type": "json_object"}} if json_mode else {}),
        }
    terminal_selection = (response_schema or {}).get("name") == "terminal_selection"
    thinking = json_mode and not terminal_selection and thinking_enabled()
    if thinking:
        max_tokens = max(max_tokens, thinking_token_floor())
    token_parameter = os.getenv(
        "EVIGROUND_OPENAI_TOKEN_PARAMETER", "max_completion_tokens"
    ).strip()
    if token_parameter not in ("max_completion_tokens", "max_tokens"):
        raise APIError(
            "EVIGROUND_OPENAI_TOKEN_PARAMETER must be max_completion_tokens or max_tokens"
        )
    options = {token_parameter: max_tokens}
    if json_mode:
        options["enable_thinking"] = thinking
    configured_temperature = os.getenv("EVIGROUND_OPENAI_TEMPERATURE", "").strip()
    if temperature is None and configured_temperature:
        try:
            temperature = float(configured_temperature)
        except ValueError as exc:
            raise APIError("EVIGROUND_OPENAI_TEMPERATURE must be a number") from exc
    if temperature is not None:
        options["temperature"] = temperature
    if "temperature" in options and (not 0 <= options["temperature"] <= 2):
        raise APIError("temperature must be finite and between 0 and 2")
    backend = os.getenv("EVIGROUND_GUIDED_DECODING_BACKEND", "").strip()
    if backend not in ("", "guidance"):
        raise APIError("EVIGROUND_GUIDED_DECODING_BACKEND must be empty or guidance")
    if backend and json_mode:
        # vLLM V1 rejects this unless its engine was started with the same backend.
        options["guided_decoding_backend"] = backend
    if response_schema is not None:
        if (
            provider != "openai"
            or not json_mode
            or response_schema.get("strict") is not True
        ):
            raise APIError(
                "Strict response_schema requires OpenAI provider and json_mode=True"
            )
        from jsonschema import Draft202012Validator

        Draft202012Validator.check_schema(response_schema["schema"])
        wire = _wire_schema(response_schema)
        if "x-eviground-acquired-actions" in wire["schema"]:
            from eviground.grounding.action_repetition import no_repeat_grammar

            if backend != "guidance":
                raise APIError("Action exclusion grammar requires the Guidance decoding backend")
            options["guided_grammar"] = no_repeat_grammar(wire["schema"])
        else:
            options["response_format"] = {"type": "json_schema", "json_schema": wire}
    elif json_mode:
        options["response_format"] = {"type": "json_object"}
    return options


def _wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Keep nonblank validation local: XGrammar's wildcard pattern can escape
    the JSON string and consume subsequent fields. minLength remains on wire.
    The original schema still validates the completed response in _chat_once.
    """
    from eviground.api.response_schemas import REASON

    def copy(value):
        if isinstance(value, dict):
            return {key: copy(item) for key, item in value.items()
                    if not (key == "pattern" and value == REASON)}
        if isinstance(value, list):
            return [copy(item) for item in value]
        return value

    return copy(schema)


def read_timeout() -> int:
    value = int(os.getenv("EVIGROUND_API_READ_TIMEOUT", "120"))
    if value < 1:
        raise ValueError("EVIGROUND_API_READ_TIMEOUT must be positive")
    return value


def api_config_summary() -> dict[str, Any]:
    """Include parameter choices in batch provenance without including secrets."""
    from eviground.api.prompts import prompt_profile
    options = request_options(512, None, True)
    options.pop("max_tokens", None)
    options.pop("max_completion_tokens", None)
    structured_outputs = api_provider() == "openai"
    if structured_outputs:
        options["response_format"] = {"type": "json_schema"}
    text_backend = {}
    with query_parser_route():
        if _text_parser_provider.get():
            base, model, _ = _settings()
            text_backend = {"query_parser": {"model": model, "base_url": base,
                                            "request_options": request_options(512, None, True)}}
    return {
        "provider": api_provider(),
        "prompt_profile": prompt_profile(),
        "request_options": options,
        **(
            {"thinking_token_floor": thinking_token_floor()}
            if thinking_enabled()
            else {}
        ),
        "structured_outputs": structured_outputs,
        "token_parameter": os.getenv(
            "EVIGROUND_OPENAI_TOKEN_PARAMETER", "max_completion_tokens"
        ).strip(),
        "allow_http": os.getenv("EVIGROUND_ALLOW_HTTP", "") == "1",
        "api_concurrency": api_concurrency(),
        "http_read_timeout_s": read_timeout(),
        "api_slot_dir": str(api_slot_dir()),
        **text_backend,
    }


def _settings() -> tuple[str, str, str]:
    if _text_parser_provider.get() == "huawei":
        return _HUAWEI_TEXT_ENDPOINT, _TEXT_MODEL, os.environ["EVIGROUND_HUAWEI_TEXT_API_KEY"].strip()
    if _text_parser_provider.get() == "zhipu":
        return _TEXT_ENDPOINT, _TEXT_MODEL, os.environ["EVIGROUND_ZHIPU_TEXT_API_KEY"].strip()
    base = os.getenv("EVIGROUND_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("EVIGROUND_MODEL", "").strip()
    key = os.getenv("EVIGROUND_API_KEY", "").strip()
    if not base or not model or (not key):
        raise APIError(
            "请配置 EVIGROUND_BASE_URL、EVIGROUND_MODEL 和 EVIGROUND_API_KEY"
        )
    api_provider()
    address = urlsplit(base)
    if (
        address.scheme not in ("https", "http")
        or not address.hostname
        or address.username
        or address.password
        or address.query
        or address.fragment
        or (not address.path.rstrip("/").endswith("/v1"))
    ):
        raise APIError(
            "EVIGROUND_BASE_URL must be an API base ending in /v1, without credentials or query"
        )
    if (
        address.scheme == "http"
        and address.hostname not in ("localhost", "127.0.0.1", "::1")
        and (os.getenv("EVIGROUND_ALLOW_HTTP", "") != "1")
    ):
        raise APIError(
            "HTTP API requires explicit EVIGROUND_ALLOW_HTTP=1; HTTPS is preferred"
        )
    return (base, model, key)


def image_part(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with Image.open(path) as im:
        mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(
            im.format
        )
        im.verify()
    if mime is None:
        raise APIError("图片必须是 PNG、JPEG 或 WEBP")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _redact(value: Any, *, limit: int | None = 4000) -> Any:
    """Keep diagnostics useful without persisting credentials or image payloads."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            key_text = re.sub("[^a-z0-9]", "", str(key).lower())
            if key_text in {
                "authorization",
                "proxyauthorization",
                "key",
                "token",
                "secret",
                "password",
                "passwd",
                "credential",
                "credentials",
                "privatekey",
            } or key_text.endswith(
                (
                    "apikey",
                    "authtoken",
                    "accesstoken",
                    "refreshtoken",
                    "apitoken",
                    "apisecret",
                    "idtoken",
                    "sessiontoken",
                    "bearertoken",
                    "clientsecret",
                    "subscriptionkey",
                    "secretkey",
                )
            ):
                result[str(key)] = "[REDACTED]"
            elif key_text in {
                "imageurl",
                "image",
                "b64json",
                "imagebase64",
                "base64image",
                "base64",
                "b64",
                "imagedata",
                "imagebytes",
                "imagecontent",
                "encodedimage",
            }:
                result[str(key)] = "[IMAGE_REDACTED]"
            else:
                result[str(key)] = _redact(item, limit=limit)
        return result
    if isinstance(value, (list, tuple)):
        return [_redact(item, limit=limit) for item in value]
    if isinstance(value, str):
        try:
            structured = json.loads(value)
        except (ValueError, TypeError):
            structured = None
        if isinstance(structured, (dict, list)):
            sanitized = _redact(structured, limit=limit)
            if sanitized != structured:
                value = json.dumps(sanitized, ensure_ascii=False)
        text = re.sub(
            "data:image/[^,\\s]+;base64,\\s*[A-Za-z0-9+/_=-]+(?:[ \\t]*[\\r\\n]+[ \\t]*[A-Za-z0-9+/_=-]+)*",
            "[IMAGE_REDACTED]",
            value,
            flags=re.I,
        )
        text = re.sub(
            "(?<![A-Za-z0-9+/_=-])(?:[A-Za-z0-9+/_-]{128,}={0,2}|(?:[A-Za-z0-9+/_-]{64,}={0,2}[ \\t]*[\\r\\n]+[ \\t]*)+[A-Za-z0-9+/_-]+={0,2})(?![A-Za-z0-9+/_=-])",
            "[IMAGE_REDACTED]",
            text,
        )
        text = re.sub("(?i)(bearer\\s+)[^\\s,;]+", "\\1[REDACTED]", text)
        text = re.sub(
            "(?i)([\"\\']?(?:(?:x[_-])?(?:api[_-]?(?:key|token|secret)|auth[_-]?token)|(?:proxy[_-]?)?authorization|(?:access|refresh|id|session|bearer)[_-]?token|token|(?:client[_-]?)?secret|password|passwd|credentials?|private[_-]?key|subscription[_-]?key|secret[_-]?key)[\"\\']?\\s*[:=]\\s*)(?:\"[^\"\\r\\n]*\"|\\'[^\\'\\r\\n]*\\'|[^\\s,;}]+)",
            "\\1[REDACTED]",
            text,
        )
        for variable in ("EVIGROUND_API_KEY", "EVIGROUND_ZHIPU_TEXT_API_KEY",
                         "EVIGROUND_HUAWEI_TEXT_API_KEY", "TYPESAFE_API_KEY"):
            secret = os.getenv(variable, "").strip()
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return (
            text[:limit] + ("...[TRUNCATED]" if len(text) > limit else "")
            if limit is not None
            else text
        )
    return value


def _request_summary(
    base: str, model: str, messages: list[dict[str, Any]], options: dict[str, Any]
) -> dict[str, Any]:
    return {
        "endpoint": _redact(base + "/chat/completions"),
        "model": model,
        "provider": api_provider(),
        "message_roles": [
            item.get("role") for item in messages if isinstance(item, dict)
        ],
        "message_count": len(messages),
        "message_chars": len(json.dumps(_redact(messages), ensure_ascii=False)),
        "contains_images": "image_url" in json.dumps(messages, ensure_ascii=False),
        **options,
    }


def _request_id(response: Any) -> str | None:
    headers = getattr(response, "headers", {}) or {}
    for name in ("x-request-id", "request-id", "x-amzn-requestid", "x-correlation-id"):
        value = headers.get(name) or headers.get(name.title())
        if value:
            return _redact(str(value), limit=256)
    try:
        body = response.json()
    except (ValueError, TypeError, AttributeError):
        body = None
    if isinstance(body, dict):
        value = body.get("request_id") or body.get("requestId")
        if value:
            return _redact(str(value), limit=256)
    return None


def repair_missing_nullable_fields(
    payload: dict[str, Any], schema: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Recursively fill required fields the gateway dropped when the model
    returns a partial object. Nullable fields get None; array fields get []
    (matching the prompt instruction to use empty arrays for unused fields);
    nested objects are repaired recursively. No decision content invented."""
    repaired = []

    def fill(value: Any, sch: dict[str, Any]) -> tuple[Any, bool]:
        if not isinstance(value, dict):
            return (value, False)
        changed = False
        for field in sch.get("required", []):
            if field in value:
                nested = sch.get("properties", {}).get(field)
                if (
                    nested
                    and nested.get("type") == "object"
                    and isinstance(value[field], dict)
                ):
                    value[field], sub = fill(value[field], nested)
                    changed = changed or sub
                elif (
                    nested
                    and nested.get("type") == "array"
                    and isinstance(value[field], list)
                ):
                    item_schema = nested.get("items", {})
                    if isinstance(item_schema, dict) and item_schema.get("type") == "object":
                        for item in value[field]:
                            if isinstance(item, dict):
                                fill(item, item_schema)
                continue
            field_schema = sch.get("properties", {}).get(field)
            if field_schema is None:
                continue
            allows_null = (
                field_schema.get("nullable") is True
                or "null" in field_schema.get("type", [])
                or any(
                    (sub.get("type") == "null" for sub in field_schema.get("anyOf", []))
                )
            )
            if allows_null:
                value[field] = None
                repaired.append(field)
                changed = True
            elif field_schema.get("type") == "array":
                value[field] = []
                repaired.append(field)
                changed = True
        return (value, changed)

    fill(payload, schema)
    return (payload, repaired)


def _factor_text_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Share identical schema fragments in prompt text; leave decoding untouched."""
    counts = {}

    def visit(value, replace=False, inline=False):
        if isinstance(value, list):
            return [visit(item, replace) for item in value]
        if not isinstance(value, dict):
            return value
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        candidate = len(encoded) > 120 and (
            isinstance(value.get("type"), str) or isinstance(value.get("anyOf"), list))
        if not replace and candidate:
            counts[encoded] = counts.get(encoded, 0) + 1
        if replace and candidate and counts.get(encoded, 0) > 1 and not inline:
            if encoded not in names:
                name = "text_part_" + str(len(names))
                while name in definitions:
                    name += "_"
                names[encoded] = name
                definitions[name] = visit(value, True, inline=True)
            return {"$ref": "#/$defs/" + names[encoded]}
        return {key: item if key in ("enum", "const", "default", "examples")
                else visit(item, replace) for key, item in value.items()}

    visit(schema)
    definitions = {}
    names = {}
    # Avoid colliding with names already used by the native contract.
    definitions.update({name: None for name in schema.get("$defs", {})})
    result = visit(schema, True, inline=True)
    result["$defs"] = {**result.get("$defs", {}),
                       **{name: value for name, value in definitions.items() if value is not None}}
    return result if len(json.dumps(result)) < len(json.dumps(schema)) else schema


def _schema_messages(
    messages: list[dict[str, Any]], schema: dict[str, Any], error: str | None = None
) -> list[dict[str, Any]]:
    """Include the output contract in text for compatible gateways."""
    from eviground.api.prompts import prompt_profile

    if prompt_profile() == "compact":
        text_schema = _wire_schema(schema["schema"])
        if "x-eviground-acquired-actions" in text_schema:
            # The decoder enforces exclusions, and feedback lists the acquired
            # actions. Repeating their expanded intersections wastes context.
            acquired = text_schema.pop("x-eviground-acquired-actions")
            invalid_groups = text_schema.pop("x-eviground-invalid-focus-groups", [])
            if len(text_schema.get("allOf", [])) != len(acquired) + len(invalid_groups):
                raise ValueError("Cannot omit unrelated schema intersections from the prompt")
            text_schema.pop("allOf")
        if schema.get("name") == "react_action":
            text_schema = _factor_text_schema(text_schema)
        instruction = "Return only the requested JSON object. Include all required fields; no invented evidence."
        native_react = (schema.get("name") == "react_action" and schema.get("strict") is True
                        and os.getenv("EVIGROUND_GUIDED_DECODING_BACKEND", "").strip() == "guidance")
        if native_react:
            # The same complete contract is still passed to the native decoder.
            instruction += " Follow the output contract enforced by the decoder."
        else:
            instruction += " Output JSON Schema: " + json.dumps(
                text_schema, ensure_ascii=False, separators=(",", ":")
            )
        if error is not None:
            instruction += " Previous validation error: " + error[:1500]
        result = [dict(message) for message in messages]
        if result and result[0]["role"] == "system" and isinstance(result[0]["content"], str):
            result[0]["content"] += "\n" + instruction
        else:
            result.insert(0, {"role": "system", "content": instruction})
        return result
    instruction = (
        "Return ONLY one JSON object matching this JSON Schema. No markdown fences or prose. Include every required field. Use null only where allowed. Do not invent evidence. JSON Schema: "
        + json.dumps(schema["schema"], ensure_ascii=False, separators=(",", ":"))
    )
    if error is not None:
        instruction += "\nThe previous response failed validation: " + error[:1500]
        instruction += "\nAnswer the original task again using the schema above."
    return [*messages, {"role": "user", "content": instruction}]


def _chat_schema_retry(messages: list[dict[str, Any]], *, allow_schema_retry=True, **kwargs: Any) -> dict[str, Any]:
    """Retry an invalid structured answer once, with validation feedback."""
    schema = kwargs.get("response_schema")
    request_messages = (
        _schema_messages(messages, schema) if schema is not None else messages
    )
    attempts = []
    started = time.perf_counter()
    for attempt in range(2 if allow_schema_retry else 1):
        local_attempt_id = uuid.uuid4().hex
        attempt_start = time.perf_counter()
        try:
            data = _chat_once(request_messages, _local_attempt_id=local_attempt_id, **kwargs)
            attempts.append(
                {
                    "status": "success",
                    "local_attempt_id": local_attempt_id,
                    "request_id": data["_request"].get("request_id"),
                    "latency_s": round(time.perf_counter() - attempt_start, 4),
                    "usage": data.get("usage"),
                }
            )
            from eviground.api.usage_log import log_attempt
            log_attempt(local_attempt_id, 'finished', status='success', usage=data.get('usage'),
                        request_id=data['_request'].get('request_id'))
            data["_request"].update(
                api_attempts=attempts,
                extra_attempts=len(attempts) - 1,
                schema_retry=attempt,
                latency_s=round(time.perf_counter() - started, 4),
            )
            return data
        except APIError as exc:
            diagnostic = exc.diagnostic
            from eviground.api.usage_log import log_attempt
            log_attempt(local_attempt_id, 'finished', status='failed', usage=diagnostic.get('usage'),
                        request_id=diagnostic.get('request_id'))
            attempts.append(
                {
                    "status": "failed",
                    "local_attempt_id": local_attempt_id,
                    "usage": diagnostic.get("usage"),
                    "latency_s": round(time.perf_counter() - attempt_start, 4),
                    "diagnostic": dict(diagnostic),
                }
            )
            diagnostic.update(api_attempts=attempts, extra_attempts=len(attempts) - 1)
            if (
                schema is None
                or not allow_schema_retry
                or diagnostic.get("failure_kind") != "response_schema"
                or attempt == 1
                or (diagnostic.get("stage") == "response_schema_complete")
            ):
                raise
            request_messages = _schema_messages(
                messages,
                schema,
                str(diagnostic.get("validation_error", "Expected a JSON object")),
            )


def _chat_once(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float | None = None,
    timeout: tuple[int, int] = (15, 120),
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
    _local_attempt_id: str | None = None,
) -> dict[str, Any]:
    base, model, key = _settings()
    options = request_options(max_tokens, temperature, json_mode, response_schema)
    payload = {"model": model, "messages": messages, **options}
    summary = _request_summary(base, model, messages, options)
    label = "OpenAI-compatible"
    started = time.perf_counter()
    try:
        with api_request_slot() as slot_wait_s:
            if _local_attempt_id is not None:
                from eviground.api.usage_log import log_attempt
                log_attempt(_local_attempt_id, 'started', model=model)
            response = requests.post(
                base + "/chat/completions",
                headers={"Authorization": "Bearer " + key},
                json=payload,
                timeout=timeout,
            )
    except requests.Timeout as exc:
        raise APIError(
            f"{label} API 请求超时",
            diagnostic={
                "failure_kind": "timeout",
                "http_status": None,
                "response_body": None,
                "request_id": None,
                "model": model,
                "request_summary": summary,
                "stage": "http_request",
            },
        ) from exc
    except requests.RequestException as exc:
        raise APIError(
            f"{label} API 网络连接失败",
            diagnostic={
                "failure_kind": "network",
                "http_status": None,
                "response_body": None,
                "request_id": None,
                "model": model,
                "request_summary": summary,
                "stage": "http_request",
            },
        ) from exc
    if not response.ok:
        status = int(getattr(response, "status_code", 0) or 0)
        kind = (
            "http_4xx"
            if 400 <= status < 500
            else "http_5xx" if status >= 500 else "http_error"
        )
        body = getattr(response, "text", "") or ""
        raise APIError(
            f"{label} API 返回 HTTP {status}",
            diagnostic={
                "failure_kind": kind,
                "http_status": status,
                "response_body": _redact(body),
                "request_id": _request_id(response),
                "model": model,
                "request_summary": summary,
                "stage": "http_response",
            },
        )
    try:
        data = response.json()
        content = data["choices"][0]["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        body = getattr(response, "text", "") or ""
        raise APIError(
            f"{label} API 返回格式不正确",
            diagnostic={
                "failure_kind": "response_parse",
                "http_status": int(getattr(response, "status_code", 200) or 200),
                "response_body": _redact(body),
                "request_id": _request_id(response),
                "model": model,
                "request_summary": summary,
                "stage": "response_parse",
            },
        ) from exc
    if not isinstance(content, str):
        raise APIError(
            f"{label} API 的回答必须是文本",
            diagnostic={
                "failure_kind": "response_parse",
                "http_status": int(getattr(response, "status_code", 200) or 200),
                "response_body": _redact(getattr(response, "text", "") or ""),
                "request_id": _request_id(response),
                "model": model,
                "request_summary": summary,
                "stage": "response_parse",
            },
        )
    if response_schema is not None:
        from jsonschema import Draft202012Validator, ValidationError

        payload = None
        parse_error = None
        choice = data["choices"][0]
        if choice["message"].get("refusal") or choice.get("finish_reason") != "stop":
            raise APIError(
                f"{label} API 结构化回答被拒绝或未完整结束",
                diagnostic={
                    "failure_kind": "response_schema",
                    "http_status": response.status_code,
                    "response_body": _redact(getattr(response, "text", "") or content),
                    "request_id": _request_id(response),
                    "model": model,
                    "request_summary": summary,
                    "schema_name": response_schema["name"],
                    "usage": data.get("usage"),
                    "finish_reason": choice.get("finish_reason"),
                    "validation_error": (
                        "Model refused"
                        if choice["message"].get("refusal")
                        else "Incomplete response"
                    ),
                    "stage": "response_schema_complete",
                },
            )
        try:
            payload = json.loads(content)
        except ValueError as exc:
            payload = None
            parse_error = str(exc)
        if payload is None:
            import re as _re

            _match = _re.search("\\{.*\\}", content, _re.DOTALL)
            if _match:
                try:
                    payload = json.loads(_match.group(0))
                    if not isinstance(payload, dict):
                        payload = None
                except ValueError:
                    try:
                        from json_repair import loads as json_repair_loads

                        payload = json_repair_loads(_match.group(0))
                        if not isinstance(payload, dict):
                            payload = None
                    except (ImportError, ValueError, TypeError):
                        payload = None
        if payload is None:
            raise APIError(
                f"{label} API 回答不符合严格 schema",
                diagnostic={
                    "failure_kind": "response_schema",
                    "http_status": response.status_code,
                    "response_body": _redact(getattr(response, "text", "") or content),
                    "request_id": _request_id(response),
                    "model": model,
                    "request_summary": summary,
                    "schema_name": response_schema["name"],
                    "usage": data.get("usage"),
                    "validation_error": parse_error or "content is not a JSON object",
                    "stage": "response_schema_parse",
                },
            )
        try:
            if isinstance(payload, dict):
                payload, _repaired = repair_missing_nullable_fields(
                    payload, response_schema["schema"]
                )
                content = json.dumps(payload, ensure_ascii=False)
            Draft202012Validator(response_schema["schema"]).validate(payload)
        except (ValueError, ValidationError) as exc:
            raise APIError(
                f"{label} API 回答不符合严格 schema",
                diagnostic={
                    "failure_kind": "response_schema",
                    "http_status": response.status_code,
                    "response_body": _redact(getattr(response, "text", "") or content),
                    "request_id": _request_id(response),
                    "model": model,
                    "request_summary": summary,
                    "schema_name": response_schema["name"],
                    "usage": data.get("usage"),
                    "validation_error": _redact(str(exc)),
                    "stage": "response_schema_validate",
                },
            ) from exc
    if api_provider() == "openai" and json_mode:
        try:
            if not isinstance(json.loads(content), dict):
                raise ValueError("JSON response must be an object")
        except ValueError as exc:
            raise APIError(
                f"{label} API 的 JSON 回答无法解析为对象",
                diagnostic={
                    "failure_kind": "response_parse",
                    "http_status": int(getattr(response, "status_code", 200) or 200),
                    "response_body": _redact(getattr(response, "text", "") or content),
                    "request_id": _request_id(response),
                    "model": model,
                    "request_summary": summary,
                    "stage": "response_json_parse",
                    "usage": data.get("usage"),
                },
            ) from exc
    data["_request"] = {
        "latency_s": round(time.perf_counter() - started, 4),
        "api_slot_wait_s": slot_wait_s,
        "api_concurrency": api_concurrency(),
        "model": model,
        "response_model": data.get("model"),
        "provider": api_provider(),
        "request_summary": summary,
        **(
            {"response_format": options["response_format"]}
            if "response_format" in options
            else {}
        ),
        "http_status": getattr(response, "status_code", 200),
        "request_id": _request_id(response),
    }
    data["_content"] = content
    data["_finish_reason"] = data["choices"][0].get("finish_reason")
    return data


def chat(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float | None = None,
    timeout: tuple[int, int] | None = None,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if timeout is None:
        timeout = (15, read_timeout())
    from eviground.grounding.recovery import (
        sample_recovery,
        retryable,
        persist_api_recovery,
    )
    from eviground.grounding.settings import paper_ablation_enabled

    budget = sample_recovery.get()
    if budget is None:
        budget = {"used": False, "attempts": []}
    import hashlib

    request_hash = hashlib.sha256(
        json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "json_mode": json_mode,
                "model": _settings()[1],
                **({"base_url": _HUAWEI_TEXT_ENDPOINT} if _text_parser_provider.get() == "huawei" else {}),
                "request_options": request_options(
                    max_tokens, temperature, json_mode, response_schema
                ),
                **(
                    {"response_schema": response_schema}
                    if response_schema is not None
                    else {}
                ),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if budget.get("resuming") and request_hash in budget.get("completed_requests", {}):
        from copy import deepcopy

        cached = deepcopy(budget["completed_requests"][request_hash])
        cached["usage"] = None
        cached["_request"].update(
            cache_hit=True, api_attempts=[], extra_attempts=0, latency_s=0
        )
        return cached
    if budget.pop("manual_resume_pending", False):
        failure = budget.get("failed_request", {})
        if failure.get("hash") != request_hash or not retryable(
            failure.get("diagnostic", {})
        ):
            raise APIError("Saved failed request is not eligible for stage recovery")
        budget["used"] = True
        budget["attempts"].append(
            {"reason": "stage_resume", "context_compressed": False}
        )
        persist_api_recovery(budget)
    attempts = []
    started = time.perf_counter()
    schema_name = (response_schema or {}).get("name")
    single_attempt = schema_name == "terminal_selection" or (
        schema_name == "react_action" and paper_ablation_enabled())
    while True:
        try:
            data = _chat_schema_retry(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                json_mode=json_mode,
                response_schema=response_schema,
                allow_schema_retry=not single_attempt,
            )
            attempts.extend(data["_request"]["api_attempts"])
            data["_request"].update(
                api_attempts=attempts,
                extra_attempts=len(attempts) - 1,
                latency_s=round(time.perf_counter() - started, 4),
            )
            if budget.get("api_checkpoint"):
                budget.setdefault("completed_requests", {})[request_hash] = data
                persist_api_recovery(budget)
            return data
        except APIError as exc:
            diagnostic = exc.diagnostic
            attempts.extend(diagnostic.pop("api_attempts"))
            if not single_attempt and not budget["used"] and retryable(diagnostic):
                budget["used"] = True
                budget["attempts"].append(
                    {
                        "reason": diagnostic.get("failure_kind"),
                        "context_compressed": False,
                    }
                )
                persist_api_recovery(budget)
                continue
            diagnostic.update(
                api_attempts=attempts,
                extra_attempts=len(attempts) - 1,
                latency_s=round(time.perf_counter() - started, 4),
            )
            budget["failed_request"] = {
                "hash": request_hash,
                "diagnostic": dict(diagnostic),
            }
            persist_api_recovery(budget)
            raise


def parse_json_object(content: str) -> dict[str, Any]:
    match = re.search("\\{.*\\}", content, re.DOTALL)
    if not match:
        raise APIError("模型未返回 JSON 对象")
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise APIError("模型返回的 JSON 无法解析") from exc
    if not isinstance(value, dict):
        raise APIError("模型返回的解析结果不是对象")
    return value
