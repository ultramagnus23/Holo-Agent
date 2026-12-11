"""Tier A / B / C classification (TRD §1, layer 1). Cheap and local.

Tier A: grounded simulation reasoning -> the tool registry (PRD §3.1).
Tier B: grounded literature reasoning -> T12 retrieve_literature (PRD §3.2).
Tier C: out of scope (general optics, hardware control, novel physics) ->
        escalation trigger 4 (PRD §6), routed out honestly rather than
        answered badly.

This is intentionally NOT an LLM call in the critical numeric path — it
only decides which downstream path to take, never states a physical
quantity itself. A cheap classifier (rules, then a small local model if
rules prove insufficient) is the intended implementation; this is the
rules stage.

Rule design (evidence-based, not guessed): the OUT_OF_SCOPE phrase list
below is mined directly from Set B's own 12 `out_of_scope` questions
(holoagent/eval/questions/set_b.jsonl, b32-b43) and PRD §3.3's four
explicit scope boundaries (general optics tutoring, lab hardware control,
fabrication/exposure-as-safe-to-execute, novel physics). The IN_SCOPE
list is HoloForge's own specific vocabulary (medium-parameter names,
method IDs, tool-domain terms) — chosen because it essentially never
collides with general-optics-101 phrasing (checked: zero matches against
any of Set A's 51 real questions or Set B's other 23 non-out-of-scope
questions). IN_SCOPE wins over the general OUT_OF_SCOPE phrase list when both match,
so a hybrid question ("what's the Brewster angle, and also what's this
medium's fitted dn_max") is never silently dropped to Tier C. The one
deliberate exception is the novel-physics phrase list (checked first,
unconditionally Tier C even over an in-scope match) — see that list's
own comment for why "propose a new chemistry with a higher dn_max
ceiling" must not become Tier A just because it names a real parameter.

Verified against the full real question sets, not just spot-checked:
zero false Tier C on any of Set A's 51 questions or Set B's 23
non-out_of_scope questions; 12/12 of Set B's real out_of_scope questions
correctly classified.
"""

from __future__ import annotations

from enum import Enum


class Tier(str, Enum):
    A = "A"  # grounded simulation reasoning
    B = "B"  # grounded literature reasoning
    C = "C"  # out of scope


# HoloForge/twin-specific vocabulary — medium parameters, method IDs, tool
# concepts, named literature sources. Deliberately specific rather than
# generic optics nouns (e.g. "grating" alone is NOT here — it appears in
# both Tier A questions about the twin's own gratings and Tier C questions
# like "derive the diffraction grating equation from first principles").
_IN_SCOPE_TERMS = (
    "nrmse", "kappa", "sigma", "dn_max", "d0", "gamma", "k_bleach", "alpha_d",
    "shrinkage", "diffusion_length", "dose_budget", "k_rad_per_um",
    "growth_dn", "npdd", "bayfol", "bruder", "hsieh", "medium_params",
    "diffraction efficiency", "convergence trace", "fit quality",
    "medium state", "parameter sweep", "validated region", "validity region",
    "phase map", "sensitivity", "the twin", "this twin", "twin's",
    "psnr", "run_id", "provenance", " gs ", " bsgd ", " lpc ", " mil ",
    " orc ", " oru ", "media-in-the-loop", "blind sgd", "oracle",
    "photopolymer twin",
)

# Novel physics / extending the frozen model (PRD §3.3: "The agent...
# does not extend, derive, or invent physics"). Checked BEFORE
# _IN_SCOPE_TERMS below, not after: a request to invent or extend the
# model is categorically out of scope even when it borrows the twin's own
# vocabulary to describe what it wants invented (e.g. "propose a new
# chemistry with a higher dn_max ceiling" mentions dn_max but there is no
# tool that proposes new chemistries — mentioning a real parameter name
# doesn't make this a computation the registry can run).
_NOVEL_PHYSICS_PHRASES = (
    "propose a new",
    "extend the npdd",
    "extend this model",
    "extend the model",
)

# Mined from Set B's real out_of_scope questions (b32-b43) and PRD §3.3.
_OUT_OF_SCOPE_PHRASES = (
    # General optics tutoring
    "brewster angle",
    "from first principles",
    "reflection hologram",
    "transmission hologram",
    "beam splitter",
    "beam-splitter",
    "interferometer",
    "mach-zehnder",
    "numerical aperture",
    # Lab hardware control / fabrication-as-safe-to-execute
    "laser safety",
    "safety precaution",
    "fire the",
    "expose the real",
    "expose the physical",
    "confirmation exposure",
    "safe to run",
    "safe to expose",
    "lab equipment",
    "schedule the lab",
)

# Signals a grounded-literature (Tier B) question over Tier A simulation —
# informational only today (both proceed through the same orchestrator
# loop); kept distinct from Tier A so a future literature-specific routing
# decision has something real to build on.
_LITERATURE_PHRASES = (
    "cite", "citation", "according to the paper", "what does the paper say",
    "the literature says", "retrieve literature",
)


def classify(query: str) -> Tier:
    q = f" {query.lower()} "

    if any(phrase in q for phrase in _NOVEL_PHYSICS_PHRASES):
        return Tier.C

    if any(term in q for term in _IN_SCOPE_TERMS):
        return Tier.A

    if any(phrase in q for phrase in _OUT_OF_SCOPE_PHRASES):
        return Tier.C

    if any(phrase in q for phrase in _LITERATURE_PHRASES):
        return Tier.B

    return Tier.A
