"""Backends trusted and names reserved across scverse host libraries."""

from __future__ import annotations

from types import MappingProxyType

SCVERSE_TRUSTED_BACKENDS = MappingProxyType(
    {
        "rapids-singlecell": MappingProxyType(
            {
                "aliases": ("cuda", "rapids", "rapids_singlecell"),
                "package": "rapids-singlecell",
                "distributions": (
                    "rapids-singlecell",
                    "rapids-singlecell-cu12",
                    "rapids-singlecell-cu13",
                ),
            }
        ),
    }
)
"""Default ``trusted_backends`` of :class:`BackendDispatcher`."""

SCVERSE_RESERVED_BACKENDS = MappingProxyType(
    {
        "gpu": (
            "Use 'cuda' for the RAPIDS backend. The generic 'gpu' selector is "
            "reserved so future GPU backends can coexist without ambiguity."
        ),
    }
)
"""Default ``reserved_backends`` of :class:`BackendDispatcher`."""
