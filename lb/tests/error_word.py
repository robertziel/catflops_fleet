"""The gateway's own word for a refusal, read from either API's error shape (vllm_lb/api_errors.py): Anthropic's
`error.details.error_code`, OpenAI's `error.code`, the gateway's own `error.type` off the inference API."""


def code_of(body: dict) -> str | None:
    err = body.get("error") or {}
    if body.get("type") == "error":
        return (err.get("details") or {}).get("error_code") or err.get("type")
    return err.get("code") or err.get("type")


def said(body: dict) -> dict:
    """The fields a refusal carried beyond its word and message: Anthropic's `error.details`, else `error` itself."""
    err = body.get("error") or {}
    return (err.get("details") or {}) if body.get("type") == "error" else err
