"""Resource bounds on tool calls, for shared deployments.

The model -- steered by whatever a user types -- chooses compute-scaling
arguments (n_x, n_iters, sweep sizes). On a shared machine one absurd value
holds the CPU for everyone, so the orchestrator can be given a ResourceLimits
and will REFUSE to execute a call that exceeds it (recorded as an error, so
the model sees why and can retry smaller). Off by default (None): local
research use legitimately runs paper-scale grids (HoloForge's own mesh study
uses n_x up to 2048).

This is a coarse guard, not a scheduler: it bounds argument values and an
estimated work product, and does NOT bound wall-clock time. A call that
passes can still be slow (a default get_fit_quality is ~1,000-1,500 s on a
laptop CPU); real isolation (a job queue / subprocess with a timeout) is a
deployment-phase concern.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

DEFAULT_SCALAR_CAPS: dict[str, float] = {
    "n_x": 1024,
    "n_iters": 1000,
    "n_steps": 1000,
    "n_starts": 10,
    "n_restarts": 50,
    "n_iterations": 5000,
    "n_iterations_hio": 5000,
    "n_iterations_er": 5000,
    "n_points": 1_048_576,
}
DEFAULT_LIST_CAPS: dict[str, int] = {"sweep_values": 16, "seeds": 16}
# n_x * n_iters * (number of sweep runs). One paper-scale run (1024 x 800) is ~0.8M.
DEFAULT_MAX_WORK = 2_000_000


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class ResourceLimits:
    scalar_caps: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SCALAR_CAPS))
    list_caps: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_LIST_CAPS))
    max_work: float = DEFAULT_MAX_WORK

    @classmethod
    def from_env(cls, var: str = "HOLOAGENT_RESOURCE_LIMITS") -> "ResourceLimits":
        """Defaults, overridden by a JSON object in $HOLOAGENT_RESOURCE_LIMITS, e.g.
        {"scalar_caps": {"n_x": 512}, "list_caps": {"sweep_values": 8}, "max_work": 1000000}.
        A malformed value raises: a typo must not silently mean "no limits"."""
        raw = os.environ.get(var)
        limits = cls()
        if not raw:
            return limits
        override = json.loads(raw)
        return cls(
            scalar_caps={**limits.scalar_caps, **override.get("scalar_caps", {})},
            list_caps={**limits.list_caps, **override.get("list_caps", {})},
            max_work=override.get("max_work", limits.max_work),
        )

    def violations(self, arguments: dict[str, Any], schema: dict[str, Any] | None = None) -> list[str]:
        """Human-readable reasons this call is too big; empty if it is fine.
        `schema` (the tool's JSON schema) supplies defaults for omitted arguments,
        so leaving out n_iters cannot dodge the work estimate."""
        props = (schema or {}).get("properties", {})

        def value(name: str):
            if name in arguments:
                return arguments[name]
            return props.get(name, {}).get("default")

        out: list[str] = []
        for name, cap in self.scalar_caps.items():
            v = value(name)
            if _is_number(v) and v > cap:
                out.append(f"{name}={v} is above the limit of {cap}")
        for name, cap in self.list_caps.items():
            v = arguments.get(name)
            if isinstance(v, (list, tuple)) and len(v) > cap:
                out.append(f"{name} has {len(v)} entries, above the limit of {cap}")

        n_x, n_iters = value("n_x"), value("n_iters")
        if _is_number(n_x) and _is_number(n_iters) and n_x > 0 and n_iters > 0:
            sweep = arguments.get("sweep_values")
            runs = len(sweep) if isinstance(sweep, (list, tuple)) and sweep else 1
            work = n_x * n_iters * runs
            if work > self.max_work:
                out.append(f"estimated work n_x*n_iters*runs = {work:g} is above the limit of {self.max_work:g}")
        return out
