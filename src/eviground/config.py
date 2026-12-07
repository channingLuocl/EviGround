"""Load an OpenAI-compatible model configuration for the CLI and its workers."""

import json
import os
from pathlib import Path


def load_model_config(path: Path) -> None:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"Cannot read model configuration as JSON: {path}") from None

    fields = {
        "base_url": ("EVIGROUND_BASE_URL", None),
        "model": ("EVIGROUND_MODEL", None),
        "api_key": ("EVIGROUND_API_KEY", ""),
        "token_parameter": ("EVIGROUND_OPENAI_TOKEN_PARAMETER", "max_completion_tokens"),
        "response_format": ("EVIGROUND_OPENAI_RESPONSE_FORMAT", "text"),
        "temperature": ("EVIGROUND_OPENAI_TEMPERATURE", None),
        "read_timeout": ("EVIGROUND_API_READ_TIMEOUT", 120),
    }
    if not isinstance(config, dict) or config.keys() - fields.keys():
        raise ValueError("The model configuration contains unsupported fields")
    for key in ("base_url", "model"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"Set {key} in the model configuration")
    if not isinstance(config.get("api_key", ""), str):
        raise ValueError("api_key must be a string")
    if config.get("token_parameter", "max_completion_tokens") not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("token_parameter must be max_tokens or max_completion_tokens")
    if config.get("response_format", "text") not in ("text", "json_object", "json_schema"):
        raise ValueError("response_format must be text, json_object or json_schema")
    temperature = config.get("temperature")
    if temperature is not None and (type(temperature) not in (int, float) or not 0 <= temperature <= 2):
        raise ValueError("temperature must be a number between 0 and 2")
    timeout = config.get("read_timeout", 120)
    if type(timeout) is not int or timeout < 1:
        raise ValueError("read_timeout must be a positive integer in seconds")

    for key, (variable, default) in fields.items():
        value = config.get(key, default)
        os.environ[variable] = "" if value is None else str(value)
    os.environ["EVIGROUND_API_PROVIDER"] = "openai"
    os.environ["EVIGROUND_ENABLE_THINKING"] = "0"
    os.environ["EVIGROUND_GUIDED_DECODING_BACKEND"] = ""
    os.environ["EVIGROUND_ALLOW_HTTP"] = "0"
