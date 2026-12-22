"""Exceptions for shared LLM client system."""


class LLMError(Exception):
    """Base exception for LLM client errors."""
    pass


class LLMConnectionError(LLMError):
    """Raised when unable to connect to LLM backend."""
    pass


class LLMResponseError(LLMError):
    """Raised when LLM returns invalid or unexpected response."""
    def __init__(self, message: str, *, raw_response: str | None = None):
        super().__init__(message)
        self.raw_response = raw_response


class LLMRequestRefused(LLMResponseError):
    """The server refused this request because its text is too long for the model.

    Sending the same request again gets the same answer, which is not so for a
    crashed model, a rate limit or a wrong model name. ``detail`` is what the
    server said, when it said something.
    """
    def __init__(self, message: str, *, status_code: int, detail: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


def request_refused(error: BaseException) -> LLMRequestRefused | None:
    """The refusal behind an error, however often it was wrapped on the way up."""
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, LLMRequestRefused):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


class LLMConfigError(LLMError):
    """Raised when LLM client configuration is invalid."""
    pass
