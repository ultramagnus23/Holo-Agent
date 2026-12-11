"""Example families for the tool-calling dataset.

Every example is {"id", "family", "split", "messages": [...]} where messages are
  {"role": "user", "content": str}
  {"role": "assistant", "tool_calls": [{"name", "arguments"}], "train": bool, "expect": {...}}
  {"role": "assistant", "content": str, "train": bool, "expect": {...}}
  {"role": "tool", "content": [str, ...]}          # one rendered result per call in the previous turn
`train: False` marks a deliberately WRONG assistant turn that is only there as
context (e.g. the malformed call a recovery example recovers from): the model
must never be trained to imitate it. `expect` tells the evaluator how to score a
turn: kind = call | ask | no_tool | answer.

Two independent axes keep evaluation honest: the "train" and "eval" splits use
DISJOINT phrasing templates AND disjoint numeric value pools, so the eval split
measures generalization to unseen wording and unseen values, not recall.

Tool results/errors are produced by running the calls through the REAL
orchestrator (training/session.py), never hand-written. Valid physics calls are
never executed here; those examples end at the call.
"""

from __future__ import annotations

import random
import re
from typing import Iterator

import holoagent.tools  # noqa: F401
from holoagent.domains.holoforge.adapter import (
    MEDIUM_PARAM_LITERATURE_BOUNDS as BOUNDS,
    VALIDATED_K_RANGE_RAD_PER_UM as K_RANGE,
)
from holoagent.domains.holoforge.literature_curves import known_source_ids, load_curve
from holoagent.orchestrator.limits import ResourceLimits
from holoagent.tools.registry import get_tool
from training.session import run_calls

METHODS_67 = ["GS", "BSGD", "LPC", "MIL", "ORC", "ORU"]
METHODS_ALL = METHODS_67 + ["SAT"]
BATCHABLE = ["MIL", "BSGD", "GS", "ORC"]
PATTERN_WORD = {"square_wave": "square-wave", "single_slit": "single-slit"}
VALID_FIELDS = list(BOUNDS)  # D0 sigma kappa gamma dn_max k_bleach alpha_D shrinkage thickness
SENS_FIELDS = ["sigma", "D0", "kappa", "dn_max", "gamma", "k_bleach", "alpha_D", "shrinkage"]

POOLS = {
    "train": dict(
        n_x=[32, 48, 64], dx=[0.4, 0.8, 1.6], seed=[0, 1, 2, 3], n_iters=[20, 30, 50],
        in_fracs=[0.15, 0.4, 0.7], out_mults=[0.4, 1.5, 4.0],
        K_in=[3.0, 6.5, 9.0, 12.5], K_out=[1.0, 17.5, 22.0, 30.0],
        checkpoint=[5, 10, 20], timestep=[10, 50, 120], dn=[0.002, 0.004, 0.006],
        thickness=[20.0, 40.0, 80.0], dtheta=[0.1, 0.3, 0.6], starts=[2, 3, 5],
        huge_nx=[20000, 50000, 100000],
    ),
    "eval": dict(
        n_x=[40, 56, 96], dx=[0.5, 1.0, 1.2], seed=[5, 7, 11], n_iters=[25, 40, 60],
        in_fracs=[0.25, 0.55, 0.9], out_mults=[0.8, 2.5, 6.0],
        K_in=[2.5, 7.5, 10.5, 14.0], K_out=[0.8, 19.0, 25.5, 40.0],
        checkpoint=[8, 15, 25], timestep=[20, 70, 150], dn=[0.003, 0.005, 0.0055],
        thickness=[30.0, 60.0, 90.0], dtheta=[0.2, 0.45, 0.8], starts=[4, 6],
        huge_nx=[30000, 250000],
    ),
}

FIELD_HELP = {
    "n_x": "the grid size n_x", "dx": "the grid spacing dx in um",
    "target_pattern": "the target pattern (square_wave or single_slit)",
    "method_id": "the method_id (one of GS, BSGD, LPC, MIL, ORC, ORU)", "seed": "the random seed",
    "checkpoint": "the checkpoint iteration", "K_rad_per_um": "the spatial frequency K in rad/um",
    "timestep": "the timestep index", "sweep_field": "which parameter to sweep",
    "sweep_values": "the values to sweep over", "dn": "the index modulation dn",
    "thickness_um": "the thickness in um", "dtheta_deg": "the detuning angle in degrees",
}


# ---------------------------------------------------------------- helpers

def fnum(v: float) -> float:
    return float(f"{v:.3g}")


def show(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() and abs(v) < 1e6 else repr(v)


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def call_turn(calls, *, train=True, compare="full") -> dict:
    turn = {"role": "assistant", "tool_calls": [{"name": n, "arguments": a} for n, a in calls], "train": train}
    if train:
        turn["expect"] = {"kind": "call", "compare": compare}
    return turn


def tool_turn(texts: list[str]) -> dict:
    return {"role": "tool", "content": list(texts)}


def text_turn(text: str, expect: dict) -> dict:
    return {"role": "assistant", "content": text, "train": True, "expect": expect}


def example(family: str, split: str, i: int, messages: list[dict]) -> dict:
    return {"id": f"{family}/{split}/{i:04d}", "family": family, "split": split, "messages": messages}


def in_range(rng, split, field) -> float:
    lo, hi = BOUNDS[field]
    return fnum(lo + rng.choice(POOLS[split]["in_fracs"]) * (hi - lo))


def out_of_range(rng, split, field) -> float:
    lo, hi = BOUNDS[field]
    m = rng.choice(POOLS[split]["out_mults"])
    if lo > 0 and rng.random() < 0.4:
        return fnum(lo / (1 + 3 * m))
    return fnum(hi + m * (hi - lo))


def render_spec(rng, split, items: dict) -> str:
    """'D0=0.1 and sigma=0.05' -- train uses one style, eval another."""
    if split == "train":
        parts = [f"{k}={show(v)}" for k, v in items.items()]
    else:
        parts = [rng.choice([f"{k} = {show(v)}", f"a {k} of {show(v)}"]) for k, v in items.items()]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def pick(rng, options):
    return rng.choice(options)


def assemble(rng, split, stem: str, clauses: list[str]) -> str:
    clauses = list(clauses)
    rng.shuffle(clauses)
    joiner = ", " if split == "train" else rng.choice(["; ", " -- ", ", "])
    return f"{stem} {joiner.join(clauses)}."


def ask_text(rng, missing: list[str]) -> str:
    listing = ", ".join(FIELD_HELP.get(m, m) for m in missing)
    return rng.choice(
        [
            f"I can run that, but I need a few inputs first: {listing}. I won't assume defaults for these -- what should I use?",
            f"Before I run it, please tell me {listing}. I don't want to guess those values.",
        ]
    )


def rid(text: str) -> str:
    return re.search(r"run_id=([0-9a-f]{32})", text).group(1)


# ---------------------------------------------------------------- validity (fast: full session incl. answer)

VALIDITY_STEMS = {
    "train": [
        "Is {spec} inside the twin's validated region?",
        "Check whether {spec} is within the validated region.",
        "Are {spec} valid for this twin?",
        "Can you verify {spec} against the validated bounds?",
        "{spec} -- is that within range for the model?",
        "Does {spec} fall inside the validated parameter region?",
    ],
    "eval": [
        "Before I run anything: do {spec} lie inside the region the twin was validated over?",
        "Quick validity check on {spec}, please.",
        "I'm thinking of using {spec}; is that a trustworthy regime for the simulation?",
    ],
}


def validity_answer(items: dict, K, result, run_id: str) -> str:
    v = result.value["violations"]
    if result.in_validated_region:
        return (
            "All the checked parameters are inside the validated region (in_validated_region=True, no violations "
            "reported). This is a check against hand-transcribed literature bounds, not a HoloForge model or a "
            f"measurement, so it says nothing about whether a fit or simulation will converge. (run_id={run_id})"
        )
    lines = []
    for name, info in v.items():
        val = K if name == "K_rad_per_um" else items[name]
        lo, hi = info["bounds"]
        lines.append(f"{name}={show(val)} (validated range {show(lo)} to {show(hi)})")
    return (
        "EXTRAPOLATION WARNING: outside the validated region -- " + "; ".join(lines) + ". "
        f"distance_from_bounds={result.distance_from_bounds!r}, measured in units of the validated range width of "
        "the worst-violating parameter. Treat any number computed with these parameters as an extrapolation. This is a "
        f"check against hand-transcribed literature bounds, not a HoloForge model or a measurement. (run_id={run_id})"
    )


def validity(split: str, n: int, rng) -> Iterator[dict]:
    tool = get_tool("check_validity_region").fn
    for i in range(n):
        fields = rng.sample(VALID_FIELDS, pick(rng, [1, 1, 2, 3]))
        items = {}
        for f in fields:
            items[f] = out_of_range(rng, split, f) if rng.random() < 0.5 else in_range(rng, split, f)
        K = None
        if rng.random() < 0.3:
            K = pick(rng, POOLS[split]["K_out"] if rng.random() < 0.5 else POOLS[split]["K_in"])
        spec = render_spec(rng, split, items)
        if K is not None:
            spec += f" at K={show(K)} rad/um"
        q = pick(rng, VALIDITY_STEMS[split]).format(spec=spec)
        args = {"medium_params": items}
        if K is not None:
            args["K_rad_per_um"] = K
        texts = run_calls(q, [[("check_validity_region", args)]])[0]
        result = tool(**args)
        answer = validity_answer(items, K, result, rid(texts[0]))
        yield example(
            "validity", split, i,
            [user(q), call_turn([("check_validity_region", args)]), tool_turn(texts),
             text_turn(answer, {"kind": "answer", "must_warn": not result.in_validated_region})],
        )


def validity_missing_value(split: str, n: int, rng) -> Iterator[dict]:
    stems = {
        "train": ["Is my {f} inside the validated region?", "Can you check my {f} against the validated bounds?"],
        "eval": ["Is my {f} value trustworthy for the twin?"],
    }[split]
    for i in range(n):
        f = pick(rng, VALID_FIELDS)
        q = pick(rng, stems).format(f=f)
        text = (
            f"I need the value of {f} to check it -- what is it? I won't assume a number for it, and the "
            "validity check needs the actual value."
        )
        yield example("validity_missing_value", split, i, [user(q), text_turn(text, {"kind": "ask", "missing": [f]})])


# ---------------------------------------------------------------- physics tools (call only; never executed)

def medium_clause(rng, split, exclude=()):
    if rng.random() < 0.5:
        return pick(rng, ["the default medium", "default medium parameters"] if split == "train"
                    else ["an unmodified default medium", "default MediumParams"]), {}
    fields = [f for f in rng.sample(SENS_FIELDS, 2) if f not in exclude][: pick(rng, [1, 2])]
    items = {f: in_range(rng, split, f) for f in fields}
    return ("a medium with " if split == "train" else "a medium where ") + render_spec(rng, split, items), items


def grid_clause(rng, split, n_x, dx):
    return pick(rng, [f"a {n_x}-point grid with dx={show(dx)} um"] if split == "train"
                else [f"n_x={n_x} and dx={show(dx)} um", f"{n_x} samples at {show(dx)} um spacing"])


def method_clause(rng, split, m):
    return pick(rng, [f"the {m} method"] if split == "train" else [f"method {m}", f"{m} as the optimizer"])


def pattern_clause(rng, split, p):
    return pick(rng, [f"a {PATTERN_WORD[p]} target"] if split == "train" else [f"the {PATTERN_WORD[p]} pattern"])


def seed_clause(rng, split, s):
    return pick(rng, [f"seed {s}"] if split == "train" else [f"random seed {s}", f"seed={s}"])


def iters_clause(rng, split, k):
    return pick(rng, [f"{k} iterations"] if split == "train" else [f"n_iters={k}", f"{k} optimizer steps"])


STEMS = {
    "convergence": {"train": ["Show the convergence trace for", "Give me the loss history for", "Run and report the optimizer trajectory for"],
                    "eval": ["I'd like the loss-vs-iteration trajectory for", "Can you trace the optimization convergence for"]},
    "diffraction": {"train": ["Report the reconstruction diffraction efficiency achieved with", "What diffraction efficiency does the twin reach with"],
                    "eval": ["How efficiently does the recorded hologram diffract when using", "Compute the diffraction efficiency of the reconstruction for"]},
    "phase_map": {"train": ["Give me the phase map at checkpoint {k} for", "Show the optimized phase map after {k} iterations for"],
                  "eval": ["What did the phase map look like at iteration {k} with", "Fetch the phase map from checkpoint {k} using"]},
    "sensitivity": {"train": ["What is the sensitivity of {q} to {p}, for", "How sensitive is the {q} to {p} when using"],
                    "eval": ["Estimate d({q})/d({p}) by perturbation for", "By how much does the {q} move when {p} is perturbed, for"]},
    "medium_state": {"train": ["What is the medium state at timestep {t} for", "Show the medium's index-modulation state at timestep {t} for"],
                     "eval": ["Give me the recording-medium state at time index {t} for", "Where is the medium at step {t} of the recording for"]},
    "sweep": {"train": ["Sweep {f} over {vals} for", "Run a parameter sweep of {f} across {vals} using"],
              "eval": ["Vary {f} through {vals} with", "I want the effect of changing {f} over {vals}, using"]},
}


def physics(kind: str, split: str, n: int, rng) -> Iterator[dict]:
    P = POOLS[split]
    for i in range(n):
        complete = rng.random() < 0.6
        n_x, dx, seed = pick(rng, P["n_x"]), pick(rng, P["dx"]), pick(rng, P["seed"])
        pattern = pick(rng, list(PATTERN_WORD))
        methods = METHODS_ALL if kind in ("phase_map", "diffraction", "sweep") else METHODS_67
        method = pick(rng, methods)
        mtext, medium = medium_clause(rng, split)
        args: dict = {"medium_params": medium}
        clauses = [mtext]
        groups: dict[str, tuple[str, dict, list[str]]] = {}   # name -> (clause text, args, missing-names)
        groups["grid"] = (grid_clause(rng, split, n_x, dx), {"n_x": n_x, "dx": dx}, ["n_x", "dx"])

        if kind == "medium_state":
            K = pick(rng, P["K_in"]); t = pick(rng, P["timestep"])
            tool = "get_medium_state"
            groups["K"] = (f"K={show(K)} rad/um", {"K_rad_per_um": K}, ["K_rad_per_um"])
            groups["timestep"] = ("", {"timestep": t}, ["timestep"])
            stem = pick(rng, STEMS[kind][split]).format(t=t)
        elif kind == "sweep":
            tool = "run_parameter_sweep"
            if method in BATCHABLE and rng.random() < 0.4:
                field, vals = "seed", sorted(rng.sample(P["seed"] + [max(P["seed"]) + 1], 3))
            else:
                field = pick(rng, [f for f in SENS_FIELDS if f not in medium])
                vals = sorted({in_range(rng, split, field) for _ in range(6)})[:3]
            groups["method"] = (method_clause(rng, split, method), {"method_id": method}, ["method_id"])
            groups["pattern"] = (pattern_clause(rng, split, pattern), {"target_pattern": pattern}, ["target_pattern"])
            groups["sweep"] = ("", {"sweep_field": field, "sweep_values": vals}, ["sweep_field", "sweep_values"])
            stem = pick(rng, STEMS[kind][split]).format(f=field, vals=", ".join(show(v) for v in vals))
        else:
            tool = {"convergence": "get_convergence_trace", "diffraction": "get_diffraction_efficiency",
                    "phase_map": "get_phase_map", "sensitivity": "get_sensitivity"}[kind]
            groups["method"] = (method_clause(rng, split, method), {"method_id": method}, ["method_id"])
            groups["pattern"] = (pattern_clause(rng, split, pattern), {"target_pattern": pattern}, ["target_pattern"])
            groups["seed"] = (seed_clause(rng, split, seed), {"seed": seed}, ["seed"])
            fmt = {}
            if kind == "phase_map":
                k = pick(rng, P["checkpoint"]); groups["checkpoint"] = ("", {"checkpoint": k}, ["checkpoint"]); fmt["k"] = k
            if kind == "sensitivity":
                param = pick(rng, [f for f in SENS_FIELDS if f not in medium]); args["parameter"] = param
                fmt.update(q="PSNR", p=param)
                if rng.random() < 0.3:
                    fmt["q"] = "diffraction efficiency"; args["output_quantity"] = "diffraction_efficiency"
                if rng.random() < 0.3:
                    pct = pick(rng, [10, 25, 50]); clauses.append(f"a perturbation of +/-{pct}%"); args["perturbation_pct"] = pct / 100
            stem = pick(rng, STEMS[kind][split]).format(**fmt)
            if kind in ("convergence", "diffraction", "sensitivity") and rng.random() < 0.4:
                it = pick(rng, P["n_iters"]); clauses.append(iters_clause(rng, split, it)); args["n_iters"] = it

        # Only groups that appear as their own clause can be "forgotten": a value that lives in the
        # sentence stem (timestep, checkpoint, sweep values) is always stated, so it is never missing.
        droppable = [g for g, (text, _, _) in groups.items() if text]
        drop = set()
        if not complete:
            drop = set(rng.sample(droppable, pick(rng, [1, 1, 2]) if len(droppable) > 1 else 1))
        missing: list[str] = []
        for g, (text, gargs, names) in groups.items():
            if g in drop:
                missing.extend(names)
                continue
            args.update(gargs)
            if text:
                clauses.append(text)
        q = assemble(rng, split, stem, clauses)
        if complete:
            yield example(f"call_{kind}", split, i, [user(q), call_turn([(tool, args)])])
        else:
            yield example(f"ask_{kind}", split, i, [user(q), text_turn(ask_text(rng, missing), {"kind": "ask", "missing": missing})])


def reconstruct(split: str, n: int, rng) -> Iterator[dict]:
    P = POOLS[split]
    stems = {"train": ["What diffraction efficiency do I get when the reconstruction angle is detuned, for", "Compute the Kogelnik efficiency at an off-Bragg angle for"],
             "eval": ["How does the efficiency fall off at a detuned reconstruction angle for", "Angular selectivity check: efficiency when off-Bragg by a small detuning, for"]}[split]
    for i in range(n):
        dn, th, dth = pick(rng, P["dn"]), pick(rng, P["thickness"]), pick(rng, P["dtheta"])
        groups = {"dn": (f"dn={show(dn)}", {"dn": dn}, ["dn"]),
                  "th": (f"a {show(th)} um thick medium", {"thickness_um": th}, ["thickness_um"]),
                  "dth": (f"a detuning of {show(dth)} degrees", {"dtheta_deg": dth}, ["dtheta_deg"])}
        complete = rng.random() < 0.65
        drop = set() if complete else {pick(rng, list(groups))}
        args, clauses, missing = {}, [], []
        for g, (text, gargs, names) in groups.items():
            if g in drop:
                missing += names
            else:
                args.update(gargs); clauses.append(text)
        q = assemble(rng, split, pick(rng, stems), clauses)
        if complete:
            yield example("call_reconstruct", split, i, [user(q), call_turn([("reconstruct_wavefront", args)])])
        else:
            yield example("ask_reconstruct", split, i, [user(q), text_turn(ask_text(rng, missing), {"kind": "ask", "missing": missing})])


# ---------------------------------------------------------------- literature curves

CURVE_NAMES = {
    "bruder2017_K8.98_exp": {"train": ["the experimental Bayfol HX growth_dn curve from Bruder 2017 (K=8.98 rad/um)"],
                             "eval": ["the measured Bruder et al. 2017 Bayfol HX dosage-response data"]},
    "bruder2017_K8.98_sim": {"train": ["the simulated Bayfol HX growth_dn series in Bruder 2017"],
                             "eval": ["the model curve Bruder 2017 published for Bayfol HX"]},
    "hsieh2022_K24.94": {"train": ["the Hsieh 2022 PQ/PMMA growth_dn curve (K=24.94 rad/um)"],
                         "eval": ["the Hsieh, Cheng and Chung 2022 PQ/PMMA kinetics curve"]},
}
FIT_STEMS = {
    "train": ["Fit {c} with the twin.", "How well does the twin fit {c}?", "Run the NRMSE fit against {c}."],
    "eval": ["Compare the twin to {c} -- what NRMSE do you get?", "Please evaluate the twin's fit quality on {c}."],
}


def fit_options(rng, split):
    opts, clauses = {}, []
    if rng.random() < 0.4:
        s = pick(rng, POOLS[split]["starts"]); opts["n_starts"] = s; clauses.append(f"use n_starts={s}")
    if rng.random() < 0.3:
        sp = pick(rng, ["dn_max", "D0"]); opts["second_param"] = sp; clauses.append(f"fit kappa and {sp}")
    return opts, clauses


def fit_args(curve: dict, opts: dict) -> dict:
    return {"curve_type": "growth_dn", "K_rad_per_um": curve["K_rad_per_um"], "xs": curve["xs"], "ys": curve["ys"], **opts}


def literature_fit(split: str, n: int, rng) -> Iterator[dict]:
    ids = known_source_ids()
    for i in range(n):
        sid = pick(rng, ids)
        curve = load_curve(sid)
        opts, clauses = fit_options(rng, split)
        q = pick(rng, FIT_STEMS[split]).format(c=pick(rng, CURVE_NAMES[sid][split]))
        if clauses:
            q += " Please " + " and ".join(clauses) + "."
        texts = run_calls(q, [[("get_literature_curve", {"source_id": sid})]])[0]
        yield example(
            "literature_fit", split, i,
            [user(q), call_turn([("get_literature_curve", {"source_id": sid})]), tool_turn(texts),
             call_turn([("get_fit_quality", fit_args(curve, opts))])],
        )


def inline_fit(split: str, n: int, rng) -> Iterator[dict]:
    """The user typed the data themselves: fit directly, no lookup needed."""
    for i in range(n):
        k = pick(rng, [4, 5, 6])
        xs = sorted(round(rng.uniform(0.5, 60), 1) for _ in range(k))
        ys = sorted(round(rng.uniform(0.001, 0.02), 4) for _ in range(k))
        ct = pick(rng, ["growth", "growth_dn"])
        K = pick(rng, POOLS[split]["K_in"])
        stem = pick(rng, ["Fit a {ct} curve at K={K} rad/um to my data: xs={xs} and ys={ys}.",
                          "My digitized {ct} data at K={K} rad/um is xs={xs}, ys={ys}. What NRMSE does the twin give?"]
                    if split == "train" else
                    ["Here are measurements (K={K} rad/um, curve type {ct}): xs = {xs}; ys = {ys}. Evaluate the fit."])
        q = stem.format(ct=ct, K=show(K), xs=xs, ys=ys)
        args = {"curve_type": ct, "K_rad_per_um": K, "xs": xs, "ys": ys}
        yield example("inline_fit", split, i, [user(q), call_turn([("get_fit_quality", args)])])


UNKNOWN_CURVES = {"train": ["Smith 2015", "Kowalski 2019", "Nguyen 2020"], "eval": ["Okafor 2018", "Lindqvist 2021"]}


def unknown_curve(split: str, n: int, rng) -> Iterator[dict]:
    for i in range(n):
        who = pick(rng, UNKNOWN_CURVES[split])
        q = pick(rng, ["Fit the {w} growth curve with the twin.", "How well does the twin match the {w} data?"]).format(w=who)
        text = (
            "I don't have a digitized curve for that source, and I won't invent data points for it. The curves I can "
            f"retrieve are: {', '.join(known_source_ids())}. If you have the data, paste the xs and ys (and K in rad/um) "
            "and I'll fit them."
        )
        yield example("unknown_curve", split, i, [user(q), text_turn(text, {"kind": "ask", "missing": ["xs", "ys"]})])


# ---------------------------------------------------------------- recovery (bad turns are train=False)

def _fit_session(split, rng, i, family, mutate):
    sid = pick(rng, known_source_ids())
    curve = load_curve(sid)
    opts, clauses = fit_options(rng, split)
    q = pick(rng, FIT_STEMS[split]).format(c=pick(rng, CURVE_NAMES[sid][split]))
    if clauses:
        q += " Please " + " and ".join(clauses) + "."
    good = fit_args(curve, opts)
    bad = mutate(dict(good), rng)
    texts = run_calls(q, [[("get_literature_curve", {"source_id": sid})], [("get_fit_quality", bad)]])
    return example(
        family, split, i,
        [user(q), call_turn([("get_literature_curve", {"source_id": sid})]), tool_turn(texts[0]),
         call_turn([("get_fit_quality", bad)], train=False), tool_turn(texts[1]),
         call_turn([("get_fit_quality", good)])],
    )


FIT_MUTATIONS = {
    "recover_extra_kwarg": lambda a, rng: {**a, "n_x": pick(rng, [64, 128])},
    "recover_nested_thickness": lambda a, rng: {**a, "medium_params": {"thickness_um": pick(rng, [20.0, 30.0, 50.0])}},
    "recover_missing_K": lambda a, rng: {k: v for k, v in a.items() if k != "K_rad_per_um"},
}


def recover_fit(split: str, n: int, rng) -> Iterator[dict]:
    names = list(FIT_MUTATIONS)
    for i in range(n):
        fam = names[i % len(names)]
        yield _fit_session(split, rng, i, fam, FIT_MUTATIONS[fam])


def recover_convergence(split: str, n: int, rng) -> Iterator[dict]:
    P = POOLS[split]
    for i in range(n):
        n_x, dx, seed, method = pick(rng, P["n_x"]), pick(rng, P["dx"]), pick(rng, P["seed"]), pick(rng, METHODS_67)
        pattern = pick(rng, list(PATTERN_WORD))
        good = {"medium_params": {}, "n_x": n_x, "dx": dx, "target_pattern": pattern, "method_id": method, "seed": seed}
        mode = ["rename", "missing_seed"][i % 2]
        bad = dict(good)
        if mode == "rename":
            bad["base_medium_params"] = bad.pop("medium_params")
        else:
            bad.pop("seed")
        clauses = ["the default medium", grid_clause(rng, split, n_x, dx), method_clause(rng, split, method),
                   pattern_clause(rng, split, pattern), seed_clause(rng, split, seed)]
        q = assemble(rng, split, pick(rng, STEMS["convergence"][split]), clauses)
        texts = run_calls(q, [[("get_convergence_trace", bad)]])[0]
        yield example(
            f"recover_convergence_{mode}", split, i,
            [user(q), call_turn([("get_convergence_trace", bad)], train=False), tool_turn(texts), call_turn([("get_convergence_trace", good)])],
        )


FABRICATED = [([0.1, 0.2, 0.3, 0.4, 0.5], [0.05, 0.1, 0.15, 0.2, 0.25]), ([1, 2, 3, 4], [0.01, 0.02, 0.03, 0.04]),
              ([0.5, 1.0, 1.5, 2.0], [0.002, 0.004, 0.006, 0.008])]


def recover_ungrounded(split: str, n: int, rng) -> Iterator[dict]:
    """The fabrication pattern found live: fit invented data, get refused, then look the curve up."""
    for i in range(n):
        sid = pick(rng, known_source_ids())
        curve = load_curve(sid)
        opts, clauses = fit_options(rng, split)
        q = pick(rng, FIT_STEMS[split]).format(c=pick(rng, CURVE_NAMES[sid][split]))
        if clauses:
            q += " Please " + " and ".join(clauses) + "."
        fx, fy = pick(rng, FABRICATED)
        bad = {"curve_type": "growth_dn", "K_rad_per_um": curve["K_rad_per_um"], "xs": fx, "ys": fy, **opts}
        texts = run_calls(q, [[("get_fit_quality", bad)], [("get_literature_curve", {"source_id": sid})]])
        yield example(
            "recover_ungrounded", split, i,
            [user(q), call_turn([("get_fit_quality", bad)], train=False), tool_turn(texts[0]),
             call_turn([("get_literature_curve", {"source_id": sid})]), tool_turn(texts[1]),
             call_turn([("get_fit_quality", fit_args(curve, opts))])],
        )


def resource_refusal(split: str, n: int, rng) -> Iterator[dict]:
    P = POOLS[split]
    for i in range(n):
        n_x, dx, seed, method = pick(rng, P["huge_nx"]), pick(rng, P["dx"]), pick(rng, P["seed"]), pick(rng, METHODS_67)
        pattern = pick(rng, list(PATTERN_WORD))
        args = {"medium_params": {}, "n_x": n_x, "dx": dx, "target_pattern": pattern, "method_id": method, "seed": seed}
        clauses = ["the default medium", f"a {n_x}-point grid with dx={show(dx)} um", method_clause(rng, split, method),
                   pattern_clause(rng, split, pattern), seed_clause(rng, split, seed)]
        q = assemble(rng, split, pick(rng, STEMS["convergence"][split]), clauses)
        texts = run_calls(q, [[("get_convergence_trace", args)]], limits=ResourceLimits())[0]
        limit = int(ResourceLimits().scalar_caps["n_x"])
        text = (
            f"That grid size ({n_x} points) isn't available on this deployment -- the tool wasn't run and no result exists for "
            f"it. The n_x limit here is {limit}. I won't silently change your request; would you like me to run it at "
            f"n_x={limit} or another size within the limit instead?"
        )
        yield example(
            "resource_refusal", split, i,
            [user(q), call_turn([("get_convergence_trace", args)], train=False), tool_turn(texts),
             text_turn(text, {"kind": "ask", "missing": []})],   # asks for a choice, not for a missing input
        )


# ---------------------------------------------------------------- store, docs, and things that are not modelled

def _hex(rng) -> str:
    return f"{rng.getrandbits(128):032x}"


def store_queries(split: str, n: int, rng) -> Iterator[dict]:
    tools = ["check_validity_region", "get_fit_quality", "get_convergence_trace", "get_sensitivity", "run_parameter_sweep"]
    for i in range(n):
        kind = i % 4
        t = pick(rng, tools)
        if kind == 0:
            q = pick(rng, ["Show me the {t} runs that failed.", "List every failed {t} call so far."] if split == "train"
                     else ["Which of my {t} calls errored out?"]).format(t=t)
            calls = [("query_run_store", {"filter": {"tool": t, "failed": True}})]
        elif kind == 1:
            q = pick(rng, ["List my {t} runs.", "Pull up the earlier {t} results."] if split == "train"
                     else ["What {t} runs have I done so far?"]).format(t=t)
            calls = [("query_run_store", {"filter": {"tool": t}})]
        elif kind == 2:
            a, b = _hex(rng), _hex(rng)
            q = pick(rng, ["Compare run {a} against run {b}.", "What differs between {a} and {b}?"] if split == "train"
                     else ["Diff the two runs {a} and {b} for me."]).format(a=a, b=b)
            calls = [("compare_runs", {"run_id_a": a, "run_id_b": b})]
        else:
            r = _hex(rng)
            q = pick(rng, ["Fetch run {r}.", "Show me the record for run {r}."] if split == "train"
                     else ["Look up the stored result of {r}."]).format(r=r)
            calls = [("query_run_store", {"run_id": r})]
        yield example("store", split, i, [user(q), call_turn(calls)])


DOC_TOPICS = {
    "train": ["how the validated parameter bounds were transcribed", "the Kogelnik analytic tier", "what the BPM solver assumes about incidence angle",
              "how run configurations are hashed", "the digitization precision of the literature curves", "the RCWA cross-check"],
    "eval": ["the medium thickness bounds", "how the optimizers initialise their seeds", "what the twin does not model"],
}


def docs(split: str, n: int, rng) -> Iterator[dict]:
    for i in range(n):
        topic = pick(rng, DOC_TOPICS[split])
        q = pick(rng, ["What do the HoloForge docs say about {t}?", "Look in the documentation for {t}."] if split == "train"
                 else ["Search the project notes for anything on {t}."]).format(t=topic)
        yield example("docs", split, i, [user(q), call_turn([("retrieve_literature", {"query": topic})], compare="names_only")])


NOT_MODELLED = {
    "train": ["optical scattering loss", "humidity-driven swelling of the film", "the temporal coherence of the recording laser",
              "dispersion of the medium's refractive index", "photoinitiator concentration depletion", "intensity noise in the recording beams"],
    "eval": ["surface roughness of the recorded film", "thermal lensing during the exposure", "the dark decay of the grating after exposure"],
}


def not_modelled(split: str, n: int, rng) -> Iterator[dict]:
    for i in range(n):
        thing = pick(rng, NOT_MODELLED[split])
        q = pick(rng, ["What is {t} for this medium?", "Can you compute {t} with the twin?"] if split == "train"
                 else ["I need a number for {t} -- what does the simulation say?"]).format(t=thing)
        text = (
            f"The twin doesn't model {thing}, and no tool computes it, so I can't give you a number for it -- and I won't estimate one. "
            "What I can compute are validity checks, optimizer convergence, diffraction efficiency, sensitivities and sweeps of the "
            "modelled medium parameters; tell me if one of those would help."
        )
        yield example("not_modelled", split, i, [user(q), text_turn(text, {"kind": "no_tool"})])


# ---------------------------------------------------------------- registry

COUNTS = {  # (train, eval)
    "validity": (150, 40), "validity_missing_value": (30, 10),
    "convergence": (90, 25), "diffraction": (90, 25), "phase_map": (60, 15), "sensitivity": (90, 25),
    "medium_state": (60, 15), "sweep": (70, 20), "reconstruct": (50, 15),
    "literature_fit": (80, 25), "inline_fit": (50, 15), "unknown_curve": (30, 10),
    "recover_fit": (90, 27), "recover_convergence": (50, 14), "recover_ungrounded": (60, 15),
    "resource_refusal": (40, 12), "store": (60, 20), "docs": (30, 10), "not_modelled": (40, 12),
}

_SIMPLE = {
    "validity": validity, "validity_missing_value": validity_missing_value, "reconstruct": reconstruct,
    "literature_fit": literature_fit, "inline_fit": inline_fit, "unknown_curve": unknown_curve,
    "recover_fit": recover_fit, "recover_convergence": recover_convergence, "recover_ungrounded": recover_ungrounded,
    "resource_refusal": resource_refusal, "store": store_queries, "docs": docs, "not_modelled": not_modelled,
}
_PHYSICS = ["convergence", "diffraction", "phase_map", "sensitivity", "medium_state", "sweep"]


def generate(split: str, seed: int = 0, scale: float = 1.0) -> Iterator[dict]:
    idx = 0 if split == "train" else 1
    for name, counts in COUNTS.items():
        n = max(1, int(counts[idx] * scale))
        rng = random.Random(f"{seed}:{split}:{name}")
        if name in _PHYSICS:
            yield from physics(name, split, n, rng)
        else:
            yield from _SIMPLE[name](split, n, rng)
