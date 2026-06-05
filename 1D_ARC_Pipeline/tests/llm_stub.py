class StubLLMClient:
    """Simple stub that returns queued JSON responses for LLM prompts."""

    def __init__(self, responses):
        self._responses = list(responses)

    def complete(self, model: str, prompt: str) -> str:  # pragma: no cover - helper
        if not self._responses:
            raise RuntimeError("StubLLMClient has no responses left.")
        return self._responses.pop(0)
