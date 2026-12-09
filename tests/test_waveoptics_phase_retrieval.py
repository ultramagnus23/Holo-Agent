"""Validation tests for retrieve_phase_gerchberg_saxton (master-build §28:
every new computational module needs at least one analytic reference
case; master-build Never-Do list: never overclaim what a computation
demonstrated).

Two synthetic ground-truth cases, both run through the actual registered
tool:
1. A smooth, low-frequency phase profile with a deterministic zero-phase
   initial guess -- GS reliably converges to the true field OR its
   conjugate twin (<0.1% normalized error up to that twin). With a
   symmetric amplitude the twin satisfies both measured intensities
   exactly, so recovery is only ever defined up to it.
2. A more oscillatory phase profile -- GS converges the measured
   constraints to near-zero error (~1e-7) while still landing far
   (~8.6%) from the true field. This is included DELIBERATELY, not
   hidden: it demonstrates the tool's own honestly-scoped validity
   claim (constraint satisfaction) is real and distinct from a claim
   this tool does NOT make (unique true-phase recovery), consistent with
   the master-build Never-Do list.

Fast: pure numpy, no HoloForge/model dependency. Not marked slow.
"""

import numpy as np

import holoagent.domains.waveoptics  # noqa: F401  (registers the waveoptics tools)
from holoagent.tools.registry import get_tool


def _normalized_field_error(g_est, g_true, amp_mask):
    # Global-phase ambiguity is inherent to two-intensity GS (multiplying
    # the whole field by exp(i*theta) doesn't change either measured
    # intensity) -- align it out before comparing, the standard protocol
    # for evaluating phase-retrieval recovery.
    overlap = np.sum(g_est * np.conj(g_true))
    theta = np.angle(overlap)
    g_aligned = g_est * np.exp(-1j * theta)
    num = np.sqrt(np.mean(np.abs(g_aligned[amp_mask] - g_true[amp_mask]) ** 2))
    den = np.sqrt(np.mean(np.abs(g_true[amp_mask]) ** 2))
    return num / den


def _twin(g):
    # Conjugate inversion g(x) -> conj(g(-x)) about the grid centre (index n//2).
    return np.conj(np.roll(g[::-1], 1))


def _field_error_up_to_twin(g_est, g_true, amp_mask):
    # When the object amplitude is symmetric, conj(g(-x)) has the same object
    # intensity AND the same Fourier magnitude as g(x), so the two measured
    # intensities cannot tell them apart. Which one GS lands on depends on
    # floating-point details (it changed between numpy versions: found live,
    # numpy 2.4 lands on the twin). Score the better of the two, and say so.
    return min(
        _normalized_field_error(g_est, g_true, amp_mask),
        _normalized_field_error(_twin(g_est), g_true, amp_mask),
    )


def test_gerchberg_saxton_recovers_smooth_phase_from_synthetic_ground_truth():
    n_x, dx = 1024, 0.2
    x = (np.arange(n_x) - n_x // 2) * dx
    amp = np.exp(-(x**2) / (2 * 30.0**2))
    phase_true = 0.05 * x + 0.0008 * x**2
    g_true = amp * np.exp(1j * phase_true)

    object_intensity = (amp**2).tolist()
    fourier_intensity = (np.abs(np.fft.fft(g_true)) ** 2).tolist()

    result = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity, fourier_intensity=fourier_intensity, n_iterations=300
    )
    assert result.in_validated_region is True, result.diagnostic
    assert result.value["fourier_constraint_error"] < 1e-6

    g_est = np.array(result.value["real"]) + 1j * np.array(result.value["imag"])
    err = _field_error_up_to_twin(g_est, g_true, amp > 0.05)
    assert err < 0.01, f"normalized field error vs ground truth (up to twin): {err}"


def test_symmetric_amplitude_twin_is_indistinguishable_from_the_true_field():
    # Documents WHY the smooth-phase test scores up to the twin: the twin
    # satisfies both measured intensities exactly, so no algorithm using only
    # these two measurements can prefer the true field over it.
    n_x, dx = 1024, 0.2
    x = (np.arange(n_x) - n_x // 2) * dx
    amp = np.exp(-(x**2) / (2 * 30.0**2))
    g_true = amp * np.exp(1j * (0.05 * x + 0.0008 * x**2))
    g_twin = _twin(g_true)
    assert np.allclose(np.abs(g_twin), np.abs(g_true))
    assert np.allclose(np.abs(np.fft.fft(g_twin)), np.abs(np.fft.fft(g_true)))
    assert _normalized_field_error(g_twin, g_true, amp > 0.05) > 0.1


def test_gerchberg_saxton_constraint_satisfaction_does_not_guarantee_unique_recovery():
    # Deliberately NOT a "should recover the true phase" test -- this
    # documents a real, found-live limitation: an oscillatory phase
    # profile makes GS converge to a DIFFERENT fixed point that still
    # satisfies both measured intensities almost exactly.
    n_x, dx = 1024, 0.2
    x = (np.arange(n_x) - n_x // 2) * dx
    amp = np.exp(-(x**2) / (2 * 25.0**2))
    phase_true = 0.3 * np.sin(2 * np.pi * x / 40.0) + 0.02 * x
    g_true = amp * np.exp(1j * phase_true)

    object_intensity = (amp**2).tolist()
    fourier_intensity = (np.abs(np.fft.fft(g_true)) ** 2).tolist()

    result = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity, fourier_intensity=fourier_intensity, n_iterations=300
    )
    # The tool's own claim (constraint satisfaction) IS true here --
    # this is the honest part of what "in_validated_region: True" means.
    assert result.in_validated_region is True, result.diagnostic
    assert result.value["fourier_constraint_error"] < 1e-5

    # But recovery of the TRUE field is NOT guaranteed by that, and here
    # genuinely fails to happen -- the tool never claimed otherwise.
    g_est = np.array(result.value["real"]) + 1j * np.array(result.value["imag"])
    err = _normalized_field_error(g_est, g_true, amp > 0.05)
    assert err > 0.05, (
        f"expected this case to demonstrate non-unique recovery (err > 0.05), got {err} -- "
        "if this now passes with a small error, GS's behavior on this specific synthetic "
        "case may have changed; re-verify the limitation is still real before loosening this test"
    )


def test_gerchberg_saxton_multi_restart_improves_the_stagnating_oscillatory_case():
    # The exact case from the previous test, where a single deterministic
    # zero-phase run stagnated at ~8.6% field error despite near-perfect
    # constraint satisfaction. Multi-restart (random initial phases,
    # keeping the lowest-constraint-error trial) is a real, verified
    # mitigation -- checked directly against that stagnation, not assumed
    # to help. Prototyped and confirmed (20 restarts: ~8.6% -> ~1.1%)
    # before writing this test.
    n_x, dx = 1024, 0.2
    x = (np.arange(n_x) - n_x // 2) * dx
    amp = np.exp(-(x**2) / (2 * 25.0**2))
    phase_true = 0.3 * np.sin(2 * np.pi * x / 40.0) + 0.02 * x
    g_true = amp * np.exp(1j * phase_true)
    mask = amp > 0.05

    object_intensity = (amp**2).tolist()
    fourier_intensity = (np.abs(np.fft.fft(g_true)) ** 2).tolist()

    single_run = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity, fourier_intensity=fourier_intensity, n_iterations=300
    )
    g_single = np.array(single_run.value["real"]) + 1j * np.array(single_run.value["imag"])
    err_single = _normalized_field_error(g_single, g_true, mask)
    assert single_run.value["n_restarts_used"] == 1

    multi_restart = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity,
        fourier_intensity=fourier_intensity,
        n_iterations=300,
        n_restarts=20,
        seed=0,
    )
    assert multi_restart.in_validated_region is True, multi_restart.diagnostic
    assert multi_restart.value["n_restarts_used"] == 20
    g_multi = np.array(multi_restart.value["real"]) + 1j * np.array(multi_restart.value["imag"])
    err_multi = _normalized_field_error(g_multi, g_true, mask)

    assert err_multi < err_single, f"multi-restart ({err_multi}) should beat single run ({err_single})"
    assert err_multi < 0.03, f"expected multi-restart to reach a genuinely good recovery, got {err_multi}"


def test_gerchberg_saxton_multi_restart_is_reproducible_given_a_seed():
    n_x, dx = 256, 0.5
    x = (np.arange(n_x) - n_x // 2) * dx
    amp = np.exp(-(x**2) / (2 * 15.0**2))
    g_true = amp * np.exp(1j * (0.2 * np.sin(2 * np.pi * x / 20.0)))
    object_intensity = (amp**2).tolist()
    fourier_intensity = (np.abs(np.fft.fft(g_true)) ** 2).tolist()

    a = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity, fourier_intensity=fourier_intensity,
        n_iterations=50, n_restarts=5, seed=3,
    )
    b = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity, fourier_intensity=fourier_intensity,
        n_iterations=50, n_restarts=5, seed=3,
    )
    assert a.value["real"] == b.value["real"]
    assert a.value["imag"] == b.value["imag"]
    assert a.value["best_restart_index"] == b.value["best_restart_index"]


def test_gerchberg_saxton_custom_phase_init_is_used():
    n_x, dx = 256, 0.5
    x = (np.arange(n_x) - n_x // 2) * dx
    amp = np.exp(-(x**2) / (2 * 15.0**2))
    g_true = amp * np.exp(1j * 0.02 * x)
    object_intensity = (amp**2).tolist()
    fourier_intensity = (np.abs(np.fft.fft(g_true)) ** 2).tolist()

    result_zero_init = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity, fourier_intensity=fourier_intensity, n_iterations=50
    )
    result_custom_init = get_tool("retrieve_phase_gerchberg_saxton").fn(
        object_intensity=object_intensity,
        fourier_intensity=fourier_intensity,
        n_iterations=50,
        phase_init=(0.02 * x).tolist(),  # start at the true phase -- should converge immediately
    )
    # Starting at the true answer should reach at least as low a
    # constraint error as starting from zero, given the same iteration
    # budget (a real, checkable ordering, not just "it runs").
    assert result_custom_init.value["fourier_constraint_error"] <= result_zero_init.value["fourier_constraint_error"]
