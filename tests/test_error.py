"""Per-provider parse tests + retryability + fallback + serialization."""

import pytest

from llm_pretty_error import (
    ErrorKind,
    Provider,
    ProviderError,
    is_retryable,
    parse_error,
)

# ---------- Anthropic ----------


def test_anthropic_rate_limit():
    body = {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "Too many requests"},
    }
    err = parse_error(Provider.ANTHROPIC, 429, body)
    assert err.provider is Provider.ANTHROPIC
    assert err.code == "rate_limit_error"
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.status_code == 429
    assert err.retryable is True
    assert err.message == "Too many requests"


def test_anthropic_overloaded():
    body = {
        "type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"},
    }
    err = parse_error(Provider.ANTHROPIC, 529, body)
    assert err.kind is ErrorKind.OVERLOADED
    assert err.retryable is True


def test_anthropic_auth():
    body = {
        "type": "error",
        "error": {"type": "authentication_error", "message": "bad key"},
    }
    err = parse_error(Provider.ANTHROPIC, 401, body)
    assert err.kind is ErrorKind.AUTH
    assert err.retryable is False


def test_anthropic_not_found():
    body = {
        "type": "error",
        "error": {"type": "not_found_error", "message": "no such model"},
    }
    err = parse_error(Provider.ANTHROPIC, 404, body)
    assert err.kind is ErrorKind.NOT_FOUND
    assert err.retryable is False


def test_anthropic_request_too_large_is_bad_request():
    body = {
        "type": "error",
        "error": {"type": "request_too_large", "message": "body too big"},
    }
    err = parse_error(Provider.ANTHROPIC, 413, body)
    assert err.kind is ErrorKind.BAD_REQUEST
    assert err.retryable is False


def test_anthropic_api_error_is_server_error():
    body = {
        "type": "error",
        "error": {"type": "api_error", "message": "internal"},
    }
    err = parse_error(Provider.ANTHROPIC, 500, body)
    assert err.kind is ErrorKind.SERVER_ERROR
    assert err.retryable is True


# ---------- OpenAI ----------


def test_openai_rate_limit_by_code():
    body = {
        "error": {
            "message": "Rate limit reached",
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded",
        }
    }
    err = parse_error(Provider.OPENAI, 429, body)
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.code == "rate_limit_exceeded"
    assert err.retryable is True


def test_openai_context_length():
    body = {
        "error": {
            "message": "This model's maximum context length is 8192 tokens.",
            "type": "invalid_request_error",
            "param": "messages",
            "code": "context_length_exceeded",
        }
    }
    err = parse_error(Provider.OPENAI, 400, body)
    assert err.kind is ErrorKind.CONTEXT_LENGTH
    assert err.retryable is False


def test_openai_invalid_api_key():
    body = {
        "error": {
            "message": "Invalid API key",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }
    err = parse_error(Provider.OPENAI, 401, body)
    assert err.kind is ErrorKind.AUTH
    assert err.retryable is False


def test_openai_falls_back_to_type_when_code_unknown():
    # `code` is null, fall back to `type`.
    body = {
        "error": {
            "message": "Bad request",
            "type": "invalid_request_error",
            "code": None,
        }
    }
    err = parse_error(Provider.OPENAI, 400, body)
    assert err.kind is ErrorKind.BAD_REQUEST
    # code field on the ProviderError should still pick something usable
    assert err.code == "invalid_request_error"


def test_openai_server_error():
    body = {
        "error": {
            "message": "The server had an error",
            "type": "server_error",
            "code": "server_error",
        }
    }
    err = parse_error(Provider.OPENAI, 500, body)
    assert err.kind is ErrorKind.SERVER_ERROR
    assert err.retryable is True


# ---------- Gemini ----------


def test_gemini_rate_limit():
    body = {
        "error": {
            "code": 429,
            "message": "Quota exceeded",
            "status": "RESOURCE_EXHAUSTED",
        }
    }
    err = parse_error(Provider.GEMINI, 429, body)
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.code == "RESOURCE_EXHAUSTED"
    assert err.retryable is True


def test_gemini_unauthenticated():
    body = {
        "error": {
            "code": 401,
            "message": "API key not valid",
            "status": "UNAUTHENTICATED",
        }
    }
    err = parse_error(Provider.GEMINI, 401, body)
    assert err.kind is ErrorKind.AUTH
    assert err.retryable is False


def test_gemini_invalid_argument():
    body = {
        "error": {
            "code": 400,
            "message": "Invalid value",
            "status": "INVALID_ARGUMENT",
        }
    }
    err = parse_error(Provider.GEMINI, 400, body)
    assert err.kind is ErrorKind.BAD_REQUEST
    assert err.retryable is False


def test_gemini_internal_server_error():
    body = {
        "error": {
            "code": 500,
            "message": "Internal",
            "status": "INTERNAL",
        }
    }
    err = parse_error(Provider.GEMINI, 500, body)
    assert err.kind is ErrorKind.SERVER_ERROR
    assert err.retryable is True


# ---------- Bedrock ----------


def test_bedrock_throttling():
    body = {"message": "Too many requests", "__type": "ThrottlingException"}
    err = parse_error(Provider.BEDROCK, 429, body)
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.code == "ThrottlingException"
    assert err.retryable is True


def test_bedrock_validation():
    body = {"message": "input too long", "__type": "ValidationException"}
    err = parse_error(Provider.BEDROCK, 400, body)
    assert err.kind is ErrorKind.BAD_REQUEST
    assert err.retryable is False


def test_bedrock_strips_coral_namespace():
    body = {
        "message": "not authorized",
        "__type": "com.amazon.coral.service#AccessDeniedException",
    }
    err = parse_error(Provider.BEDROCK, 403, body)
    assert err.code == "AccessDeniedException"
    assert err.kind is ErrorKind.AUTH


def test_bedrock_model_stream_error():
    body = {"message": "downstream", "__type": "ModelStreamErrorException"}
    err = parse_error(Provider.BEDROCK, 500, body)
    assert err.kind is ErrorKind.SERVER_ERROR
    assert err.retryable is True


# ---------- Fallback by status code ----------


def test_unknown_body_falls_back_to_status_429():
    err = parse_error(Provider.ANTHROPIC, 429, {})
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.retryable is True
    assert err.code == ""


def test_unknown_body_falls_back_to_status_500():
    err = parse_error(Provider.OPENAI, 502, body=None)
    assert err.kind is ErrorKind.SERVER_ERROR
    assert err.retryable is True


def test_unknown_body_falls_back_to_status_503():
    err = parse_error(Provider.GEMINI, 503, {})
    assert err.kind is ErrorKind.OVERLOADED
    assert err.retryable is True


def test_unknown_body_falls_back_to_status_400():
    err = parse_error(Provider.BEDROCK, 400, {"weird": "body"})
    assert err.kind is ErrorKind.BAD_REQUEST
    assert err.retryable is False


def test_unknown_body_falls_back_to_status_408_timeout():
    err = parse_error(Provider.OPENAI, 408, {})
    assert err.kind is ErrorKind.TIMEOUT
    assert err.retryable is True


def test_unknown_body_and_unknown_status_is_unknown():
    err = parse_error(Provider.ANTHROPIC, 0, {})
    assert err.kind is ErrorKind.UNKNOWN
    assert err.retryable is False


def test_status_404_falls_back_to_not_found():
    err = parse_error(Provider.OPENAI, 404, {})
    assert err.kind is ErrorKind.NOT_FOUND
    assert err.retryable is False


def test_status_403_falls_back_to_auth():
    err = parse_error(Provider.GEMINI, 403, {})
    assert err.kind is ErrorKind.AUTH
    assert err.retryable is False


# ---------- str / to_dict / raise_ ----------


def test_str_format():
    body = {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "Too many requests"},
    }
    err = parse_error(Provider.ANTHROPIC, 429, body)
    assert str(err) == "Anthropic rate_limit_error (429): Too many requests"


def test_str_format_missing_message():
    body = {"type": "error", "error": {"type": "api_error"}}
    err = parse_error(Provider.ANTHROPIC, 500, body)
    assert str(err) == "Anthropic api_error (500): (no message)"


def test_str_format_unknown_code_falls_back_to_kind():
    err = parse_error(Provider.OPENAI, 500, {})
    # No body code -> str uses the kind value instead.
    assert "server_error" in str(err)
    assert "(500)" in str(err)


def test_to_dict_round_trips():
    body = {
        "error": {
            "message": "Rate limit reached",
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded",
        }
    }
    err = parse_error(Provider.OPENAI, 429, body)
    d = err.to_dict()
    assert d == {
        "provider": "openai",
        "code": "rate_limit_exceeded",
        "message": "Rate limit reached",
        "status_code": 429,
        "kind": "rate_limit",
        "retryable": True,
    }


def test_raise_raises_self():
    err = parse_error(Provider.ANTHROPIC, 401, {})
    with pytest.raises(ProviderError) as exc:
        err.raise_()
    assert exc.value is err
    assert exc.value.kind is ErrorKind.AUTH


def test_raise_from_chains_cause():
    original = RuntimeError("network blew up")
    err = parse_error(Provider.ANTHROPIC, 500, {})
    with pytest.raises(ProviderError) as exc:
        try:
            raise original
        except RuntimeError as src:
            err.raise_from(src)
    assert exc.value.__cause__ is original


# ---------- is_retryable convenience ----------


def test_is_retryable_true_for_rate_limit():
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": "x"}}
    assert is_retryable(Provider.ANTHROPIC, 429, body) is True


def test_is_retryable_false_for_auth():
    body = {"type": "error", "error": {"type": "authentication_error", "message": "x"}}
    assert is_retryable(Provider.ANTHROPIC, 401, body) is False


def test_is_retryable_handles_unknown_body():
    # falls back to status 503 -> OVERLOADED -> retryable
    assert is_retryable(Provider.BEDROCK, 503, None) is True


# ---------- raw_body preserved + provider attr ----------


def test_raw_body_preserved():
    body = {"error": {"message": "x", "code": "rate_limit_exceeded"}}
    err = parse_error(Provider.OPENAI, 429, body)
    assert err.raw_body == body


def test_raw_body_normalized_when_none():
    err = parse_error(Provider.OPENAI, 429, None)
    assert err.raw_body == {}


def test_provider_enum_attr():
    err = parse_error(Provider.GEMINI, 500, {})
    assert isinstance(err.provider, Provider)
    assert err.provider.value == "gemini"


# ---------- additional mapped-behavior coverage ----------


def test_anthropic_timeout_error():
    body = {"type": "error", "error": {"type": "timeout_error", "message": "slow"}}
    err = parse_error(Provider.ANTHROPIC, 408, body)
    assert err.kind is ErrorKind.TIMEOUT
    assert err.retryable is True


def test_anthropic_permission_error_is_auth():
    body = {"type": "error", "error": {"type": "permission_error", "message": "nope"}}
    err = parse_error(Provider.ANTHROPIC, 403, body)
    assert err.kind is ErrorKind.AUTH
    assert err.retryable is False


def test_openai_content_filter():
    body = {
        "error": {
            "message": "flagged",
            "type": "invalid_request_error",
            "code": "content_filter",
        }
    }
    err = parse_error(Provider.OPENAI, 400, body)
    assert err.kind is ErrorKind.CONTENT_FILTER
    assert err.retryable is False


def test_openai_insufficient_quota_is_rate_limit():
    body = {
        "error": {
            "message": "You exceeded your current quota",
            "type": "insufficient_quota",
            "code": "insufficient_quota",
        }
    }
    err = parse_error(Provider.OPENAI, 429, body)
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.retryable is True


def test_openai_code_takes_precedence_over_type():
    # `code` resolves to RATE_LIMIT even though `type` would map to BAD_REQUEST.
    body = {
        "error": {
            "message": "x",
            "type": "invalid_request_error",
            "code": "rate_limit_exceeded",
        }
    }
    err = parse_error(Provider.OPENAI, 400, body)
    assert err.kind is ErrorKind.RATE_LIMIT
    assert err.code == "rate_limit_exceeded"


def test_gemini_unavailable_is_server_error():
    body = {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}}
    err = parse_error(Provider.GEMINI, 503, body)
    assert err.kind is ErrorKind.SERVER_ERROR
    assert err.retryable is True


def test_gemini_deadline_exceeded_is_timeout():
    body = {"error": {"code": 504, "message": "x", "status": "DEADLINE_EXCEEDED"}}
    err = parse_error(Provider.GEMINI, 504, body)
    assert err.kind is ErrorKind.TIMEOUT
    assert err.retryable is True


def test_bedrock_reads_capitalized_message_field():
    body = {"__type": "ValidationException", "Message": "bad input"}
    err = parse_error(Provider.BEDROCK, 400, body)
    assert err.message == "bad input"
    assert err.kind is ErrorKind.BAD_REQUEST


def test_bedrock_falls_back_to_code_field_when_type_empty():
    body = {"__type": "", "code": "ThrottlingException", "message": "x"}
    err = parse_error(Provider.BEDROCK, 429, body)
    assert err.code == "ThrottlingException"
    assert err.kind is ErrorKind.RATE_LIMIT


# ---------- provider passed as a plain string ----------


def test_parse_error_accepts_string_provider():
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": "x"}}
    err = parse_error("anthropic", 429, body)
    assert err.provider is Provider.ANTHROPIC
    assert err.kind is ErrorKind.RATE_LIMIT


def test_is_retryable_accepts_string_provider():
    assert is_retryable("openai", 503, None) is True


def test_parse_error_rejects_unknown_string_provider():
    with pytest.raises(ValueError):
        parse_error("not_a_provider", 429, {})
