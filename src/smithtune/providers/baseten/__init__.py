"""Baseten training, sampling, and deployment integration."""

import os

from smithtune import get_version
from smithtune.providers.base import PipelineError


# Smithtune sends no Loops scope, so Baseten chooses where trainers and samplers
# run, which can be serverless capacity.
CAPACITY = "baseten_default"


def client_info() -> str:
    """Name smithtune and its version in the User-Agent of every Baseten request.

    The Loops SDK appends its own product token, so requests smithtune sends
    directly carry this value alone and stay distinguishable from SDK requests.
    """
    return f"smithtune/{get_version()}"


def require_api_key(*, message: str = "BASETEN_API_KEY is not set") -> str:
    """Require a nonblank credential without loading an optional provider SDK."""
    key = os.environ.get("BASETEN_API_KEY", "")
    if not key.strip():
        raise PipelineError(message)
    return key
