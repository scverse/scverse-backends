"""Pluggable backend dispatch for scverse host libraries."""

from __future__ import annotations

from scverse_backends._dispatcher import BackendDispatcher
from scverse_backends._known_backends import (
    SCVERSE_RESERVED_BACKENDS,
    SCVERSE_TRUSTED_BACKENDS,
)
from scverse_backends._settings import Settings

__all__ = [
    "SCVERSE_RESERVED_BACKENDS",
    "SCVERSE_TRUSTED_BACKENDS",
    "BackendDispatcher",
    "Settings",
]
