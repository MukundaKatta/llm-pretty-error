# llm-pretty-error

[![PyPI](https://img.shields.io/pypi/v/llm-pretty-error.svg)](https://pypi.org/project/llm-pretty-error/)
[![Python](https://img.shields.io/pypi/pyversions/llm-pretty-error.svg)](https://pypi.org/project/llm-pretty-error/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Normalize LLM provider error JSON into a single `ProviderError` type.**

Every provider returns errors in a different JSON shape. Anthropic wraps
the body in `{"type": "error", "error": {"type": ..., "message": ...}}`.
OpenAI uses `{"error": {"message": ..., "type": ..., "code": ...}}`.
Gemini returns `{"error": {"code": ..., "message": ..., "status": ...}}`.
Bedrock varies by underlying model.

This library normalizes them to one shape with an explicit error kind and
a retryable flag, so retry, circuit-breaker, and logging code can branch
on a consistent type instead of provider-specific JSON.

## Install

```bash
pip install llm-pretty-error
```

## Use

```python
from llm_pretty_error import parse_error, Provider

err = parse_error(
    provider=Provider.ANTHROPIC,
    status_code=429,
    body={
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "Too many requests"},
    },
)

err.provider      # Provider.ANTHROPIC
err.code          # "rate_limit_error"
err.kind          # ErrorKind.RATE_LIMIT
err.status_code   # 429
err.retryable     # True
str(err)          # "Anthropic rate_limit_error (429): Too many requests"
```

OpenAI:

```python
err = parse_error(
    provider=Provider.OPENAI,
    status_code=400,
    body={
        "error": {
            "message": "This model's maximum context length is 8192 tokens.",
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
        }
    },
)
err.kind        # ErrorKind.CONTEXT_LENGTH
err.retryable   # False
```

Gemini:

```python
err = parse_error(
    provider=Provider.GEMINI,
    status_code=429,
    body={
        "error": {
            "code": 429,
            "message": "Quota exceeded",
            "status": "RESOURCE_EXHAUSTED",
        }
    },
)
err.kind        # ErrorKind.RATE_LIMIT
err.retryable   # True
```

Bedrock:

```python
err = parse_error(
    provider=Provider.BEDROCK,
    status_code=400,
    body={"message": "input is too long", "__type": "ValidationException"},
)
err.kind        # ErrorKind.BAD_REQUEST
err.retryable   # False
```

## Raising

`ProviderError` is a real `Exception`, so call `raise_()` to throw it:

```python
import httpx
from llm_pretty_error import parse_error, Provider, ProviderError

resp = httpx.post(url, json=payload)
if resp.status_code >= 400:
    parse_error(Provider.OPENAI, resp.status_code, resp.json()).raise_()
```

Or chain it onto whatever the SDK threw:

```python
try:
    resp = openai_client.chat.completions.create(...)
except Exception as e:
    body = getattr(e, "response", None) and e.response.json() or {}
    status = getattr(e, "status_code", 0)
    parse_error(Provider.OPENAI, status, body).raise_from(e)
```

`ProviderError` carries every attribute on the exception itself:

```python
try:
    parse_error(Provider.ANTHROPIC, 503, body).raise_()
except ProviderError as e:
    if e.retryable:
        retry_with_backoff()
    else:
        give_up(e)
```

## Convenience: is_retryable

If you only need the boolean and not the full object:

```python
from llm_pretty_error import is_retryable, Provider

if is_retryable(Provider.OPENAI, resp.status_code, resp.json()):
    schedule_retry()
```

## Serialization

`to_dict()` returns a JSON-safe dict for logging:

```python
err.to_dict()
# {
#   "provider": "anthropic",
#   "code": "rate_limit_error",
#   "message": "Too many requests",
#   "status_code": 429,
#   "kind": "rate_limit",
#   "retryable": True,
# }
```

## Siblings

- [`llm-retry-py`](https://github.com/MukundaKatta/llm-retry-py): drives
  retry decisions. Feed it `err.retryable` rather than guessing from raw
  status codes.
- [`llm-circuit-breaker-py`](https://github.com/MukundaKatta/llm-circuit-breaker-py):
  count non-retryable errors toward the breaker open threshold so the
  caller stops hammering a dead provider.

## What it does NOT do

- No HTTP. Caller passes the parsed status code and body.
- No SDK lock-in. Works with any provider client that exposes the response.
- No retry loop. See `llm-retry-py` for that.
- No cost or latency tracking. See the other agent-stack libs.

## License

MIT
