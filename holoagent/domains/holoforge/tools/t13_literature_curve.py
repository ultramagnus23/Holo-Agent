"""T13 get_literature_curve -- real digitized (x, y) data points for a
named literature curve, plus its citation.

Closes a real gap found live this session (docs/NEXT_STEPS.md, "Bigger
finding: the model fabricates tool INPUTS, not just outputs"): T3
(get_fit_quality) requires real xs/ys, but no tool existed to look them
up, so the orchestrator model invented placeholder arrays instead of
asking. Set C's provenance audit had no way to catch this, since the
resulting NRMSE was a genuine number from a genuine fit_curve call --
only the input was fabricated. This tool gives the model somewhere real
to go instead: reads the actual digitized CSVs under HoloForge's
data/literature/ directory (see literature_curves.py for the precision
caveats on each one), never generates or approximates a data point.

Like T12 (retrieve_literature), this is a small, explicit, auditable
registry, not a general lookup -- adding a new curve means digitizing a
new real CSV first, not asking this tool to invent one.
"""

from __future__ import annotations

from holoagent.domains.holoforge.literature_curves import known_source_ids, load_curve
from holoagent.tools._util import compute_input_hash, new_run_id
from holoagent.tools.contract import ToolError, ToolResult
from holoagent.tools.registry import register

SCHEMA = {
    "type": "object",
    "properties": {
        "source_id": {
            "type": "string",
            "enum": known_source_ids(),
            "description": (
                "Which digitized literature curve to retrieve. Call this BEFORE get_fit_quality "
                "whenever a question references a named literature curve/source -- never invent "
                "xs/ys yourself."
            ),
        },
    },
    "required": ["source_id"],
}


@register(
    name="get_literature_curve",
    json_schema=SCHEMA,
    description=(
        "Real digitized (x, y) data points for a named literature curve, plus its citation "
        "(DOI, figure, K_rad_per_um). Call this BEFORE get_fit_quality whenever a question "
        "references a specific literature source -- never invent xs/ys."
    ),
    source_module="data/literature/*.csv (real digitized points, not generated)",
)
def get_literature_curve(source_id: str) -> ToolResult:
    inputs = dict(source_id=source_id)
    input_hash = compute_input_hash(inputs)

    try:
        curve = load_curve(source_id)
    except KeyError:
        raise ToolError(
            f"no digitized curve registered for source_id={source_id!r}. "
            f"Known source_ids: {known_source_ids()}"
        )
    except FileNotFoundError as exc:
        raise ToolError(f"digitized curve file missing on disk for source_id={source_id!r}: {exc}")

    return ToolResult(
        value=curve,
        units=(
            "x/y: as digitized in the source figure -- see 'description' and "
            "data/literature/README.md for axis units and precision caveats"
        ),
        in_validated_region=True,
        distance_from_bounds=None,
        run_id=new_run_id(),
        input_hash=input_hash,
        diagnostic=None,
    )
