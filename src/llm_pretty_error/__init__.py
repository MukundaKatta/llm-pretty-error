"""llm-pretty-error - normalize provider error JSON into one ProviderError.

Each LLM provider returns errors in a different JSON shape. This library
maps Anthropic, OpenAI, Gemini, and Bedrock error bodies onto a single
`ProviderError` exception with an explicit `ErrorKind` and a `retryable`
boolean, so retry, circuit-breaker, and logging code can branch on one
consistent type.

    from llm_pretty_error import parse_error, Provider

    err = parse_error(
        provider=Provider.ANTHROPIC,
        status_code=429,
        body={"type": "error", "error": {"type": "rate_limit_error", "message": "..."}},
    )
    if err.retryable:
        ...

Sibling to `llm-retry-py` (drives retry decisions) and
`llm-circuit-breaker-py` (counts failures toward an open breaker).
"""

from llm_pretty_error.error import (
    ErrorKind,
    Provider,
    ProviderError,
    is_retryable,
    parse_error,
)

__version__ = "0.1.0"

__all__ = [
    "ErrorKind",
    "Provider",
    "ProviderError",
    "__version__",
    "is_retryable",
    "parse_error",
]
