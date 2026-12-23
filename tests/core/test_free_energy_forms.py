"""Property tests for the categorical and scalar free-energy forms.

These pin mathematical invariants — bounds, exact reductions, and rejection of
malformed probability laws — rather than particular floating-point
decompositions, so ordinary refactoring of the term bookkeeping leaves them
valid.
"""

from __future__ import annotations

import numpy as np
import pytest

from active_inference.core.free_energy_forms import (
    FreeEnergyForm,
    finite_expected_free_energy,
    finite_generalized_future,
    finite_observed_vfe,
    free_energy_variant_table,
    observed_predicted_free_energy,
    renyi_bound,
    renyi_limit_energy,
)

# Outcomes in rows, states in columns.
A = np.array([[0.9, 0.2], [0.1, 0.8]])
PRIOR = np.array([0.6, 0.4])
PERMUTATION = np.array([[0.0, 1.0], [1.0, 0.0]])


def surprisal(observation: int) -> float:
    """-log p(observation) under the prior."""
    return -float(np.log(A[observation] @ PRIOR))


def test_observed_vfe_bounds_the_surprisal() -> None:
    """Variational free energy is an upper bound on -log evidence."""
    for observation in (0, 1):
        for belief in (PRIOR, np.array([0.95, 0.05]), np.array([0.05, 0.95])):
            form = finite_observed_vfe(A, PRIOR, observation, belief)
            assert form.total >= surprisal(observation) - 1e-12


def test_observed_vfe_is_exact_at_the_posterior() -> None:
    """The bound is tight only when the belief is the Bayesian posterior."""
    posterior = PRIOR * A[0]
    posterior = posterior / posterior.sum()
    form = finite_observed_vfe(A, PRIOR, 0, posterior)
    assert form.total == pytest.approx(surprisal(0))


def test_observed_vfe_terms_reconstruct_the_total() -> None:
    form = finite_observed_vfe(A, PRIOR, 1, np.array([0.2, 0.8]))
    assert sum(form.terms.values()) == pytest.approx(form.total)
    assert form.terms["complexity"] >= 0.0


def test_observed_vfe_rejects_a_non_channel_likelihood() -> None:
    with pytest.raises(ValueError):
        finite_observed_vfe(np.array([[0.9, 0.2], [0.2, 0.8]]), PRIOR, 0, PRIOR)


def test_observed_vfe_rejects_an_out_of_range_or_boolean_observation() -> None:
    for observation in (2, -1, True):
        with pytest.raises(ValueError):
            finite_observed_vfe(A, PRIOR, observation, PRIOR)


def test_observed_vfe_rejects_unnormalized_or_negative_laws() -> None:
    with pytest.raises(ValueError):
        finite_observed_vfe(A, np.array([0.6, 0.5]), 0, PRIOR)
    with pytest.raises(ValueError):
        finite_observed_vfe(A, PRIOR, 0, np.array([-0.1, 1.1]))


def test_observed_vfe_rejects_mass_outside_the_likelihood_support() -> None:
    with pytest.raises(ValueError):
        finite_observed_vfe(PERMUTATION, np.array([0.5, 0.5]), 0, np.array([0.1, 0.9]))


def test_observed_vfe_rejects_an_impossible_observation() -> None:
    # Outcome 0 needs state 1, but the prior puts no mass there.
    with pytest.raises(ValueError):
        finite_observed_vfe(PERMUTATION, np.array([1.0, 0.0]), 0, np.array([1.0, 0.0]))


def test_expected_free_energy_is_non_negative_and_covers_risk() -> None:
    preference = np.array([0.7, 0.3])
    for prediction in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5])):
        form = finite_expected_free_energy(A, prediction, preference)
        assert form.total >= -1e-12
        assert form.total >= form.terms["risk"] - 1e-12
        assert form.terms["ambiguity"] >= -1e-12


def test_expected_free_energy_reduces_to_risk_for_a_deterministic_likelihood() -> None:
    prediction = np.array([0.75, 0.25])
    preference = np.array([0.5, 0.5])
    form = finite_expected_free_energy(PERMUTATION, prediction, preference)
    outcomes = np.array([0.25, 0.75])
    assert form.terms["ambiguity"] == pytest.approx(0.0, abs=1e-12)
    assert form.total == pytest.approx(float(outcomes @ np.log(outcomes / preference)))


def test_expected_free_energy_rejects_preferences_without_the_outcome_support() -> None:
    with pytest.raises(ValueError):
        finite_expected_free_energy(A, np.array([0.0, 1.0]), np.array([1.0, 0.0]))


def test_generalized_future_adds_state_complexity_to_the_candidate_efe() -> None:
    preference = np.array([0.6, 0.4])
    prediction = np.array([0.7, 0.3])
    form = finite_generalized_future(A, prediction, preference, prediction)
    assert form.terms["state_complexity"] == pytest.approx(0.0, abs=1e-12)
    assert form.total == pytest.approx(
        finite_expected_free_energy(A, prediction, preference).total
    )


def test_generalized_future_rejects_a_candidate_outside_the_prediction_support() -> None:
    with pytest.raises(ValueError):
        finite_generalized_future(
            A, np.array([1.0, 0.0]), np.array([0.5, 0.5]), np.array([0.5, 0.5])
        )


def test_renyi_bound_matches_the_alpha_to_one_limit() -> None:
    probabilities = np.array([0.5, 0.5])
    energies = np.array([0.0, 2.0])
    limit = renyi_limit_energy(probabilities, energies)
    for alpha in (0.9999, 1.0001):
        assert renyi_bound(probabilities, energies, alpha) == pytest.approx(limit, abs=1e-3)


def test_renyi_bound_is_invariant_to_positive_rescaling_of_weights() -> None:
    probabilities = np.array([0.5, 0.5])
    energies = np.array([0.3, -1.2])
    assert renyi_bound(probabilities * 7.0, energies, 0.5) == pytest.approx(
        renyi_bound(probabilities, energies, 0.5)
    )


def test_renyi_bound_returns_constant_energies_unchanged() -> None:
    assert renyi_bound([0.2, 0.3, 0.5], [1.5, 1.5, 1.5], 0.25) == pytest.approx(1.5)


def test_renyi_bound_rejects_alpha_one_and_malformed_inputs() -> None:
    with pytest.raises(ValueError):
        renyi_bound([0.5, 0.5], [0.0, 1.0], 1.0)
    with pytest.raises(ValueError):
        renyi_bound([0.5, -0.5], [0.0, 1.0], 0.5)
    with pytest.raises(ValueError):
        renyi_bound([0.0, 0.0], [0.0, 1.0], 0.5)
    with pytest.raises(ValueError):
        renyi_bound([0.5, 0.5], [0.0, 1.0, 2.0], 0.5)


def test_observed_predicted_weight_endpoints_select_a_single_term() -> None:
    assert observed_predicted_free_energy(2.0, 5.0, 1.0).total == pytest.approx(2.0)
    assert observed_predicted_free_energy(2.0, 5.0, 0.0).total == pytest.approx(5.0)
    blend = observed_predicted_free_energy(2.0, 5.0, 0.25)
    assert blend.total == pytest.approx(0.25 * 2.0 + 0.75 * 5.0)
    assert sum(blend.terms.values()) == pytest.approx(blend.total)


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf")])
def test_observed_predicted_rejects_weights_outside_the_unit_interval(weight: float) -> None:
    with pytest.raises(ValueError):
        observed_predicted_free_energy(1.0, 2.0, weight)


def test_variant_table_keeps_the_documented_sign_relations() -> None:
    table = free_energy_variant_table([1.0, 2.0], [0.5, 0.25], [0.1, 2.0])
    efe = np.array([1.0, 2.0]) + np.array([0.5, 0.25]) - np.array([0.1, 2.0])
    np.testing.assert_allclose(table["expected_free_energy"], efe)
    np.testing.assert_allclose(table["free_energy_of_future"], efe + 0.5 * np.array([1.0, 2.0]))
    np.testing.assert_allclose(table["generalized_free_energy"], efe - 0.25 * np.array([0.1, 2.0]))


def test_variant_table_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        free_energy_variant_table([1.0], [0.5, 0.25], [0.1])


def test_form_rejects_empty_or_non_finite_decompositions() -> None:
    with pytest.raises(ValueError):
        FreeEnergyForm("x", 1.0, {})
    with pytest.raises(ValueError):
        FreeEnergyForm("x", float("nan"), {"a": 1.0})
    with pytest.raises(ValueError):
        FreeEnergyForm("x", 1.0, {"a": float("inf")})


def test_term_vector_defaults_to_a_stable_sorted_order() -> None:
    form = FreeEnergyForm("x", 3.0, {"beta": 2.0, "alpha": 1.0})
    np.testing.assert_allclose(form.term_vector(), [1.0, 2.0])
    np.testing.assert_allclose(form.term_vector(order=("beta", "alpha")), [2.0, 1.0])
