"""Core normalization: parse provider error bodies into ProviderError.

Each provider has its own error JSON shape and its own vocabulary of error
codes. The parser functions below pull (code, message, kind) out of a
provider-specific body, and `parse_error` glues that together with the
HTTP status code into a single `ProviderError` exception. If the body
shape is unrecognized, the parser falls back to deriving the kind from
the status code alone, so the caller still gets a useful object.

Retryability is a property of the kind, not the provider: a transient
class of failure stays transient regardless of which vendor returned it.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class Provider(str, Enum):
    """LLM provider whose error JSON we are normalizing."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    BEDROCK = "bedrock"


class ErrorKind(str, Enum):
    """Normalized error category.

    The set is intentionally small and stable so downstream retry / breaker
    / alerting code can branch on a closed enum instead of provider-
    specific strings.
    """

    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    OVERLOADED = "overloaded"
    BAD_REQUEST = "bad_request"
    NOT_FOUND = "not_found"
    SERVER_ERROR = "server_error"
    TIMEOUT = "timeout"
    CONTEXT_LENGTH = "context_length"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"


# Transient failure kinds - safe to retry with backoff.
_RETRYABLE_KINDS: frozenset[ErrorKind] = frozenset(
    {
        ErrorKind.RATE_LIMIT,
        ErrorKind.OVERLOADED,
        ErrorKind.SERVER_ERROR,
        ErrorKind.TIMEOUT,
    }
)


def _is_retryable_kind(kind: ErrorKind) -> bool:
    return kind in _RETRYABLE_KINDS


# ---------- per-provider code -> kind tables ----------

_ANTHROPIC_TYPE_TO_KIND: dict[str, ErrorKind] = {
    "authentication_error": ErrorKind.AUTH,
    "permission_error": ErrorKind.AUTH,
    "not_found_error": ErrorKind.NOT_FOUND,
    "request_too_large": ErrorKind.BAD_REQUEST,
    "invalid_request_error": ErrorKind.BAD_REQUEST,
    "rate_limit_error": ErrorKind.RATE_LIMIT,
    "overloaded_error": ErrorKind.OVERLOADED,
    "api_error": ErrorKind.SERVER_ERROR,
    "timeout_error": ErrorKind.TIMEOUT,
}

_OPENAI_CODE_TO_KIND: dict[str, ErrorKind] = {
    "rate_limit_exceeded": ErrorKind.RATE_LIMIT,
    "insufficient_quota": ErrorKind.RATE_LIMIT,
    "context_length_exceeded": ErrorKind.CONTEXT_LENGTH,
    "invalid_api_key": ErrorKind.AUTH,
    "model_not_found": ErrorKind.NOT_FOUND,
    "server_error": ErrorKind.SERVER_ERROR,
    "content_filter": ErrorKind.CONTENT_FILTER,
    "content_policy_violation": ErrorKind.CONTENT_FILTER,
}

# OpenAI's `type` field is broader; only used if the more specific `code` did
# not resolve.
_OPENAI_TYPE_TO_KIND: dict[str, ErrorKind] = {
    "invalid_request_error": ErrorKind.BAD_REQUEST,
    "authentication_error": ErrorKind.AUTH,
    "permission_error": ErrorKind.AUTH,
    "not_found_error": ErrorKind.NOT_FOUND,
    "rate_limit_error": ErrorKind.RATE_LIMIT,
    "server_error": ErrorKind.SERVER_ERROR,
    "api_error": ErrorKind.SERVER_ERROR,
}

_GEMINI_STATUS_TO_KIND: dict[str, ErrorKind] = {
    "RESOURCE_EXHAUSTED": ErrorKind.RATE_LIMIT,
    "UNAUTHENTICATED": ErrorKind.AUTH,
    "PERMISSION_DENIED": ErrorKind.AUTH,
    "INTERNAL": ErrorKind.SERVER_ERROR,
    "UNAVAILABLE": ErrorKind.SERVER_ERROR,
    "DEADLINE_EXCEEDED": ErrorKind.TIMEOUT,
    "INVALID_ARGUMENT": ErrorKind.BAD_REQUEST,
    "FAILED_PRECONDITION": ErrorKind.BAD_REQUEST,
    "NOT_FOUND": ErrorKind.NOT_FOUND,
}

_BEDROCK_CODE_TO_KIND: dict[str, ErrorKind] = {
    "ThrottlingException": ErrorKind.RATE_LIMIT,
    "ServiceQuotaExceededException": ErrorKind.RATE_LIMIT,
    "ValidationException": ErrorKind.BAD_REQUEST,
    "ResourceNotFoundException": ErrorKind.NOT_FOUND,
    "AccessDeniedException": ErrorKind.AUTH,
    "UnauthorizedException": ErrorKind.AUTH,
    "ExpiredTokenException": ErrorKind.AUTH,
    "ModelTimeoutException": ErrorKind.TIMEOUT,
    "ModelStreamErrorException": ErrorKind.SERVER_ERROR,
    "ModelErrorException": ErrorKind.SERVER_ERROR,
    "InternalServerException": ErrorKind.SERVER_ERROR,
    "ServiceUnavailableException": ErrorKind.SERVER_ERROR,
}


def _kind_from_status(status_code: int) -> ErrorKind:
    """Fallback when the body shape did not resolve a code."""
    if status_code == 408:
        return ErrorKind.TIMEOUT
    if status_code == 401 or status_code == 403:
        return ErrorKind.AUTH
    if status_code == 404:
        return ErrorKind.NOT_FOUND
    if status_code == 429:
        return ErrorKind.RATE_LIMIT
    if status_code == 503:
        return ErrorKind.OVERLOADED
    if 500 <= status_code < 600:
        return ErrorKind.SERVER_ERROR
    if 400 <= status_code < 500:
        return ErrorKind.BAD_REQUEST
    return ErrorKind.UNKNOWN


def _str_or_empty(v: Any) -> str:
    return v if isinstance(v, str) else ""


# ---------- per-provider parsers ----------


def _parse_anthropic(body: dict[str, Any]) -> tuple[str, str, ErrorKind | None]:
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return "", "", None
    code = _str_or_empty(err.get("type"))
    message = _str_or_empty(err.get("message"))
    kind = _ANTHROPIC_TYPE_TO_KIND.get(code) if code else None
    return code, message, kind


def _parse_openai(body: dict[str, Any]) -> tuple[str, str, ErrorKind | None]:
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return "", "", None
    # `code` is the more specific signal; `type` is broader.
    code_raw = err.get("code")
    type_raw = err.get("type")
    code = _str_or_empty(code_raw) or _str_or_empty(type_raw)
    message = _str_or_empty(err.get("message"))
    kind: ErrorKind | None = None
    if isinstance(code_raw, str) and code_raw in _OPENAI_CODE_TO_KIND:
        kind = _OPENAI_CODE_TO_KIND[code_raw]
    elif isinstance(type_raw, str) and type_raw in _OPENAI_TYPE_TO_KIND:
        kind = _OPENAI_TYPE_TO_KIND[type_raw]
    return code, message, kind


def _parse_gemini(body: dict[str, Any]) -> tuple[str, str, ErrorKind | None]:
    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        return "", "", None
    status = _str_or_empty(err.get("status"))
    message = _str_or_empty(err.get("message"))
    kind = _GEMINI_STATUS_TO_KIND.get(status) if status else None
    return status, message, kind


def _parse_bedrock(body: dict[str, Any]) -> tuple[str, str, ErrorKind | None]:
    if not isinstance(body, dict):
        return "", "", None
    # Bedrock error bodies surface the code under either `__type` (raw) or
    # `code` (some SDK wrappers normalize it). Take whichever is present.
    raw_type = body.get("__type") or body.get("code") or ""
    code = _str_or_empty(raw_type)
    # `__type` can come back as "com.amazon.coral.service#ValidationException";
    # strip the namespace prefix before the lookup.
    if "#" in code:
        code = code.rsplit("#", 1)[-1]
    message = _str_or_empty(body.get("message") or body.get("Message"))
    kind = _BEDROCK_CODE_TO_KIND.get(code) if code else None
    return code, message, kind


_PARSERS = {
    Provider.ANTHROPIC: _parse_anthropic,
    Provider.OPENAI: _parse_openai,
    Provider.GEMINI: _parse_gemini,
    Provider.BEDROCK: _parse_bedrock,
}


# ---------- public API ----------


class ProviderError(Exception):
    """Normalized LLM provider error.

    A real `Exception` so callers can `raise` it directly. The interesting
    attributes are also exposed on the instance for handlers that want to
    branch on `kind` / `retryable` without re-parsing.
    """

    __slots__ = (
        "code",
        "kind",
        "message",
        "provider",
        "raw_body",
        "retryable",
        "status_code",
    )

    def __init__(
        self,
        *,
        provider: Provider,
        code: str,
        message: str,
        status_code: int,
        kind: ErrorKind,
        retryable: bool,
        raw_body: dict[str, Any],
    ) -> None:
        self.provider = provider
        self.code = code
        self.message = message
        self.status_code = status_code
        self.kind = kind
        self.retryable = retryable
        self.raw_body = raw_body
        super().__init__(self.__str__())

    def __str__(self) -> str:
        # Capitalize provider for human-readable output ("Anthropic", not "anthropic").
        provider_label = self.provider.value.capitalize()
        code = self.code or self.kind.value
        message = self.message or "(no message)"
        return f"{provider_label} {code} ({self.status_code}): {message}"

    def __repr__(self) -> str:
        return (
            f"ProviderError(provider={self.provider.value!r}, code={self.code!r}, "
            f"status_code={self.status_code}, kind={self.kind.value!r}, "
            f"retryable={self.retryable!r})"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict for logging or wire serialization."""
        return {
            "provider": self.provider.value,
            "code": self.code,
            "message": self.message,
            "status_code": self.status_code,
            "kind": self.kind.value,
            "retryable": self.retryable,
        }

    def raise_(self) -> None:
        """Raise self. Helps with `parse_error(...).raise_()` chains."""
        raise self

    def raise_from(self, cause: BaseException) -> None:
        """Raise self with `cause` as the underlying exception."""
        raise self from cause


def parse_error(
    provider: Provider | str,
    status_code: int,
    body: dict[str, Any] | None,
) -> ProviderError:
    """Normalize a provider error body + HTTP status into a ProviderError.

    Args:
        provider: which vendor returned the error. Accepts a `Provider` or its
            string value (e.g. `"openai"`).
        status_code: HTTP status code from the response.
        body: parsed JSON body. May be `None` or an unrecognized shape; the
            parser falls back to the status code in that case.

    Returns:
        A `ProviderError`. Never raises on a malformed `body` - the caller
        decides whether to `raise_()` it.

    Raises:
        ValueError: if `provider` is a string that is not a known provider.
    """
    if not isinstance(provider, Provider):
        try:
            provider = Provider(provider)
        except ValueError as exc:
            raise ValueError(f"unknown provider: {provider!r}") from exc
    safe_body: dict[str, Any] = body if isinstance(body, dict) else {}
    parser = _PARSERS.get(provider)
    if parser is None:
        # Should be unreachable given the enum, but stay defensive.
        code, message, kind = "", "", None
    else:
        code, message, kind = parser(safe_body)
    if kind is None:
        kind = _kind_from_status(status_code)
    retryable = _is_retryable_kind(kind)
    return ProviderError(
        provider=provider,
        code=code,
        message=message,
        status_code=status_code,
        kind=kind,
        retryable=retryable,
        raw_body=safe_body,
    )


def is_retryable(
    provider: Provider | str,
    status_code: int,
    body: dict[str, Any] | None,
) -> bool:
    """Convenience: parse, return only the retryable flag.

    Accepts a `Provider` or its string value, mirroring `parse_error`.
    """
    return parse_error(provider, status_code, body).retryable
