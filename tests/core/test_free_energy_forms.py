"""Tests for Part III free-energy form helper functions."""

from __future__ import annotations

from math import log

import numpy as np
import pytest

from active_inference import (
    FreeEnergyForm,
    bethe_free_energy_form,
    expected_free_energy_form,
    finite_expected_free_energy,
    finite_generalized_future,
    finite_observed_vfe,
    free_energy_of_future,
    free_energy_variant_table,
    generalized_free_energy_form,
    observed_predicted_free_energy,
    renyi_bound,
    renyi_limit_energy,
    static_vfe_decomposition,
)


def test_expected_free_energy_form_adds_risk_ambiguity_and_information() -> None:
    """EFE helper exposes the signed risk/ambiguity/epistemic decomposition."""
    form = expected_free_energy_form(risk=2.0, ambiguity=0.5, epistemic_value=0.25)
    assert isinstance(form, FreeEnergyForm)
    assert form.total == pytest.approx(2.25)
    assert form.term_vector(("risk", "ambiguity", "epistemic_value")).tolist() == pytest.approx(
        [2.0, 0.5, -0.25]
    )


def test_future_and_generalized_forms_are_transparent_sums() -> None:
    """Future-facing teaching forms keep their additive terms explicit."""
    fef = free_energy_of_future(1.0, 2.5)
    gfe = generalized_free_energy_form(1.0, 2.5, information_gain=0.5)
    assert fef.total == pytest.approx(3.5)
    assert gfe.total == pytest.approx(3.0)


def test_observed_predicted_form_validates_weight() -> None:
    """Observed/predicted blends reject invalid interpolation weights."""
    form = observed_predicted_free_energy(1.0, 3.0, observation_weight=0.25)
    assert form.total == pytest.approx(2.5)
    with pytest.raises(ValueError):
        observed_predicted_free_energy(1.0, 3.0, observation_weight=1.5)


def test_bethe_form_is_energy_minus_entropy_plus_penalty() -> None:
    """Bethe helper preserves the energy, entropy, and consistency penalty identity."""
    form = bethe_free_energy_form(4.0, 1.25, consistency_penalty=0.5)
    assert form.total == pytest.approx(3.25)


def test_renyi_bound_limit_matches_expected_energy() -> None:
    """Renyi certainty-equivalent approaches expected energy near alpha one."""
    probs = np.array([0.2, 0.3, 0.5])
    energies = np.array([1.0, 2.0, 4.0])
    assert renyi_limit_energy(probs, energies) == pytest.approx(2.8)
    assert renyi_bound(probs, energies, alpha=0.999) == pytest.approx(2.8, rel=2e-3)
    with pytest.raises(ValueError):
        renyi_bound(probs, energies, alpha=1.0)


def test_variant_table_shapes_and_identity() -> None:
    """Expand the weights independently for the synthetic sensitivity curves."""
    table = free_energy_variant_table([1.0, 2.0], [0.5, 0.25], [0.2, 0.1])
    assert set(table) >= {"risk", "ambiguity", "epistemic_value", "expected_free_energy"}
    assert table["expected_free_energy"].shape == (2,)
    assert table["expected_free_energy"].tolist() == pytest.approx([1.3, 2.15])
    # 1.5 * risk + ambiguity - epistemic_value
    np.testing.assert_allclose(table["risk_weighted_score"], [1.8, 3.15])
    # risk + ambiguity - 1.25 * epistemic_value
    np.testing.assert_allclose(table["epistemic_weighted_score"], [1.25, 2.125])
    np.testing.assert_array_equal(table["free_energy_of_future"], table["risk_weighted_score"])
    np.testing.assert_array_equal(
        table["generalized_free_energy"], table["epistemic_weighted_score"]
    )
    with pytest.raises(ValueError, match="share a shape"):
        free_energy_variant_table([1.0], [0.5, 0.25], [0.2, 0.1])


class TestFiniteFunctionals:
    """Check support, signs, and the conditions behind the reduction."""

    def test_three_observed_vfe_forms_on_binary_worked_example(self) -> None:
        # Appendix D.1 worked example: outcomes are rows and states are columns.
        A = np.array([[1 / 4, 1 / 2], [3 / 4, 1 / 2]])
        prior = np.array([1 / 4, 3 / 4])
        trial = np.array([3 / 4, 1 / 4])
        observation = 1
        joint = A * prior
        np.testing.assert_array_equal(joint, np.array([[1, 6], [3, 6]]) / 16)
        assert joint.sum() == 1
        observed_joint = joint[observation]
        evidence = float(observed_joint.sum())
        assert evidence == 9 / 16
        posterior = observed_joint / evidence
        np.testing.assert_allclose(posterior, [1 / 3, 2 / 3])

        direct = float(trial @ np.log(trial / observed_joint))
        assert direct == pytest.approx(3 / 4 * log(4) + 1 / 4 * log(2 / 3))

        observed = finite_observed_vfe(A, prior, observation, trial)
        assert observed.terms["complexity"] == pytest.approx(log(3) / 2)
        assert observed.terms["negative_accuracy"] == pytest.approx(
            3 / 4 * log(4 / 3) + 1 / 4 * log(2)
        )
        assert observed.total == pytest.approx(direct)

        negative_log_evidence = -log(evidence)
        posterior_kl = float(trial @ np.log(trial / posterior))
        assert posterior_kl == pytest.approx(3 / 4 * log(9 / 4) + 1 / 4 * log(3 / 8))
        assert posterior_kl + negative_log_evidence == pytest.approx(direct)

        static = static_vfe_decomposition(
            energy=-float(trial @ np.log(observed_joint)),
            entropy=-float(trial @ np.log(trial)),
        )
        assert static.total == pytest.approx(direct)

        minimum = finite_observed_vfe(A, prior, observation, posterior)
        assert minimum.total == pytest.approx(negative_log_evidence)
        assert observed.total - minimum.total == pytest.approx(posterior_kl)
        assert observed.total > minimum.total

        wrong_reference = observed.terms["complexity"] + negative_log_evidence
        assert wrong_reference != pytest.approx(direct)

    def test_expected_information_is_not_subtracted_twice(self) -> None:
        d = np.array([0.5, 0.5])
        assert finite_expected_free_energy(np.eye(2), d, d).total == pytest.approx(0)
        blind = finite_expected_free_energy(np.full((2, 2), 0.5), d, d)
        assert blind.total == pytest.approx(np.log(2))
        assert blind.terms["risk"] == pytest.approx(0)

    def test_future_term_recomputes_outcome_risk_under_candidate(self) -> None:
        d = np.array([0.5, 0.5])
        q = np.array([1.0, 0.0])
        A = np.eye(2)
        assert finite_generalized_future(A, d, d, d).total == pytest.approx(
            finite_expected_free_energy(A, d, d).total
        )
        result = finite_generalized_future(A, d, d, q)
        np.testing.assert_allclose(result.term_vector(("state_complexity", "risk", "ambiguity")),
                                   [np.log(2), np.log(2), 0])
        assert result.total == pytest.approx(np.log(4))

    def test_subnormal_and_exact_zero_support(self) -> None:
        tiny = np.nextafter(0.0, 1.0)
        A = np.array([[tiny, 0.0], [1.0, 1.0]])
        d = np.array([tiny, 1.0])
        q = np.array([1.0, 0.0])
        assert finite_observed_vfe(A, d, 0, q).total == pytest.approx(-2 * np.log(tiny))
        assert finite_generalized_future(A, d, d, q).terms["state_complexity"] == pytest.approx(
            -np.log(tiny)
        )
        with pytest.raises(ValueError, match="preference support"):
            finite_expected_free_energy(A, d, np.array([0, 1]))
        with pytest.raises(ValueError, match="impossible observation"):
            finite_observed_vfe(A, np.array([0, 1]), 0, q)
        with pytest.raises(ValueError, match="likelihood support"):
            finite_observed_vfe(np.eye(2), np.array([0.5, 0.5]), 0, np.array([0, 1]))
        with pytest.raises(ValueError, match="reference support"):
            finite_generalized_future(A, np.array([0, 1]), d, q)

    def test_dimensions_and_normalization_are_required(self) -> None:
        A = np.eye(2)
        q = np.array([0.5, 0.5])
        with pytest.raises(ValueError, match="column-stochastic"):
            finite_observed_vfe(A * 0.5, q, 0, q)
        with pytest.raises(ValueError, match="index"):
            finite_observed_vfe(A, q, -1, q)
        with pytest.raises(ValueError, match="preference"):
            finite_expected_free_energy(A, q, np.ones(2))
        with pytest.raises(ValueError, match="candidate"):
            finite_generalized_future(A, q, q, np.ones(1))
