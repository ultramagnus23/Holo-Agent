"""Real digitized literature curves backing T13 (get_literature_curve).

Deliberately a small, explicit registry, not a directory scan -- same
discipline as literature_corpus.py's corpus list: an auditable, hand-
checked set of real sources, not implicit discovery. Backing data lives
under HoloForge's own checkout (HOLOFORGE_CODE_PATH) at
data/literature/*.csv -- real digitized points read directly from
published figures, never invented. See data/literature/README.md for the
precision caveats on each curve (visual reads, not WebPlotDigitizer-
calibrated -- roughly +/-10% on x, +/-3-5% on y).

Found live this session (docs/NEXT_STEPS.md, "Bigger finding: the model
fabricates tool INPUTS, not just outputs"): before this existed, the
orchestrator model would invent placeholder xs/ys arrays
(e.g. [0.1, 0.2, 0.3, 0.4, 0.5], repeatedly) to call get_fit_quality on
questions referencing these exact curves, since nothing let it look the
real data up. Set C's provenance audit couldn't catch this, because the
resulting NRMSE was a genuine number from a genuine fit_curve call --
only the input was fabricated. This module exists to remove the
incentive by giving the model somewhere real to go instead.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CORPUS_ROOT = Path(
    os.environ.get("HOLOFORGE_CODE_PATH", r"C:\Users\chait\Downloads\HoloForge\HoloForge\part2\code")
)


@dataclass(frozen=True)
class CurveInfo:
    filename: str
    K_rad_per_um: float
    description: str


# Every entry here has been checked to exist as a real file with a real
# citation (data/literature/README.md). Adding a new curve means
# digitizing a new real CSV first, never the reverse -- this dict is not
# meant to grow ahead of real data.
_KNOWN_CURVES: dict[str, CurveInfo] = {
    "bruder2017_K8.98_exp": CurveInfo(
        filename="bruder2017_growth_dn_K8.98_exp.csv",
        K_rad_per_um=8.98,
        description=(
            "Bruder, Faecke & Roelle 2017 (Bayfol HX, MDPI Polymers, DOI 10.3390/polym9100472), "
            "Fig 3 experimental series, grating period 700nm (K=8.98 rad/um)."
        ),
    ),
    "bruder2017_K8.98_sim": CurveInfo(
        filename="bruder2017_growth_dn_K8.98_sim.csv",
        K_rad_per_um=8.98,
        description=(
            "Bruder, Faecke & Roelle 2017 (Bayfol HX, MDPI Polymers, DOI 10.3390/polym9100472), "
            "Fig 3 SIMULATED series -- the source paper's own model output, not raw measured data, "
            "grating period 700nm (K=8.98 rad/um)."
        ),
    ),
    "hsieh2022_K24.94": CurveInfo(
        filename="hsieh2022_growth_dn_K24.94.csv",
        K_rad_per_um=24.94,
        description=(
            "Hsieh, Cheng & Chung 2022 (PQ/PMMA, ACS Omega, DOI 10.1021/acsomega.1c06887), "
            "Fig 2b -- the source paper's own SIMULATED dn1(t) from their photochemical kinetic "
            "model, not raw measured data. Grating period 251.96nm (K=24.94 rad/um) is outside "
            "the source paper's own tested K range (1.96-15.71 rad/um) -- an out-of-range check, "
            "not a same-regime validation point."
        ),
    ),
}


def known_source_ids() -> list[str]:
    return sorted(_KNOWN_CURVES)


def load_curve(source_id: str, root: Path | None = None) -> dict:
    """Returns the real digitized (xs, ys) plus citation metadata for a
    known curve. Raises KeyError for an unknown source_id, FileNotFoundError
    if the registered CSV is missing on disk -- the tool wrapper (T13)
    converts both to a ToolError naming the valid IDs, never a silent
    empty or guessed result.
    """
    info = _KNOWN_CURVES[source_id]  # KeyError on unknown id, intentional
    use_root = root or DEFAULT_CORPUS_ROOT
    path = use_root / "data" / "literature" / info.filename

    xs: list[float] = []
    ys: list[float] = []
    source_doi = None
    figure_id = None
    digitized_by = None
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            source_doi = row.get("source_doi", source_doi)
            figure_id = row.get("figure_id", figure_id)
            digitized_by = row.get("digitized_by", digitized_by)

    return {
        "xs": xs,
        "ys": ys,
        "K_rad_per_um": info.K_rad_per_um,
        "description": info.description,
        "source_doi": source_doi,
        "figure_id": figure_id,
        "digitized_by": digitized_by,
        "file": str(path.relative_to(use_root)).replace("\\", "/"),
        "n_points": len(xs),
    }
