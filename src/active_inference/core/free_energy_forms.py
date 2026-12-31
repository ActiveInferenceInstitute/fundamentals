"""Pedagogical free-energy form decompositions for extras topics.

The book's Part III and Appendix D collect several free-energy variants. This
module keeps the companion implementation deliberately conservative: each
function returns a transparent numeric decomposition rather than claiming a
single universal convention for every literature variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def _finite_scalar(name: str, value: float) -> float:
    """Validate and return a finite scalar used in a free-energy decomposition."""
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _finite_vector(name: str, value: np.ndarray | list[float]) -> np.ndarray:
    """Validate and return a finite one-dimensional vector."""
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _probabilities(value: np.ndarray | list[float]) -> np.ndarray:
    """Validate and normalize non-negative categorical weights."""
    probs = _finite_vector("probabilities", value)
    if np.any(probs < 0.0):
        raise ValueError("probabilities must be non-negative")
    total = float(np.sum(probs))
    if total <= 0.0:
        raise ValueError("probabilities must have positive mass")
    return probs / total


@dataclass(frozen=True)
class FreeEnergyForm:
    """A named free-energy total with its additive terms.

    Parameters
    ----------
    name : str
        Human-readable name of the form.
    total : float
        Scalar free-energy value.
    terms : Mapping[str, float]
        Additive or signed terms used to construct ``total``.
    """

    name: str
    total: float
    terms: Mapping[str, float]

    def __post_init__(self) -> None:
        """Validate decomposition fields after dataclass initialization."""
        object.__setattr__(self, "total", _finite_scalar("total", self.total))
        cleaned = {str(k): _finite_scalar(str(k), v) for k, v in self.terms.items()}
        if not cleaned:
            raise ValueError("terms must not be empty")
        object.__setattr__(self, "terms", cleaned)

    def term_vector(self, order: tuple[str, ...] | None = None) -> np.ndarray:
        """Return decomposition terms as a numeric vector in a stable order."""
        names = order if order is not None else tuple(sorted(self.terms))
        return np.array([self.terms[name] for name in names], dtype=float)


def _channel(value: np.ndarray) -> np.ndarray:
    """Admit a categorical likelihood, with outcomes in rows."""
    channel = np.asarray(value, dtype=float)
    if (channel.ndim != 2 or not channel.size or not np.isfinite(channel).all()
            or np.any((channel < 0) | (channel > 1))
            or not np.allclose(channel.sum(axis=0), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("A must be an outcome-by-state column-stochastic matrix")
    return channel


def _law(value: np.ndarray, size: int, name: str) -> np.ndarray:
    """Require a probability law, as opposed to utilities or log weights."""
    p = _finite_vector(name, value)
    if (p.size != size or np.any((p < 0) | (p > 1))
            or not np.isclose(p.sum(), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError(f"{name} must be a normalized probability vector of length {size}")
    return p


def _finite_kl(p: np.ndarray, q: np.ndarray) -> float:
    """Compute D(p||q) without taking ratios or evaluating log zero."""
    positive = p > 0
    if np.any(q[positive] == 0):
        raise ValueError("infinite KL divergence outside the reference support")
    return float(p[positive] @ (np.log(p[positive]) - np.log(q[positive])))


def finite_observed_vfe(
    A: np.ndarray, prior: np.ndarray, observation: int, belief: np.ndarray
) -> FreeEnergyForm:
    """Score a belief against a fixed observation in a categorical model.

    Parameters
    ----------
    A : ndarray
        Likelihood with one probability column per state.
    prior, belief : ndarray
        Normalized prior and candidate state distributions.
    observation : int
        Row index of the observed outcome.

    Returns
    -------
    FreeEnergyForm
        Complexity plus negative accuracy, in nats. An impossible observation
        or a belief outside the joint support raises ValueError. The finite
        result type cannot represent an infinite objective.
    """
    channel = _channel(A)
    if (not isinstance(observation, (int, np.integer)) or isinstance(observation, bool)
            or not 0 <= observation < channel.shape[0]):
        raise ValueError("observation must index a likelihood row")
    d = _law(prior, channel.shape[1], "prior")
    q = _law(belief, channel.shape[1], "belief")
    likelihood = channel[observation]
    if not np.any((likelihood > 0) & (d > 0)):
        raise ValueError("impossible observation under this model")
    active = q > 0
    if np.any(likelihood[active] == 0):
        raise ValueError("infinite VFE outside the likelihood support")
    complexity = _finite_kl(q, d)
    inaccuracy = -float(q[active] @ np.log(likelihood[active]))
    return FreeEnergyForm("observed_vfe", complexity + inaccuracy,
                          {"complexity": complexity, "negative_accuracy": inaccuracy})


def finite_expected_free_energy(
    A: np.ndarray, prediction: np.ndarray, preference: np.ndarray
) -> FreeEnergyForm:
    """Compute predictive risk plus ambiguity at one future epoch.

    Parameters
    ----------
    A : ndarray
        Column-stochastic outcome likelihood.
    prediction : ndarray
        Forecast state law for the chosen policy.
    preference : ndarray
        Normalized outcome preferences, with support covering the forecast.

    Returns
    -------
    FreeEnergyForm
        KL of forecast outcomes to preferences plus expected conditional
        entropy, in nats. Information gain is implicit in this identity.
    """
    channel = _channel(A)
    forecast = _law(prediction, channel.shape[1], "prediction")
    target = _law(preference, channel.shape[0], "preference")
    # A strictly positive product can round to zero. Test support before multiplying.
    if np.any(channel[target == 0][:, forecast > 0] > 0):
        raise ValueError("infinite risk outside the preference support")
    risk = _finite_kl(channel @ forecast, target)
    logs = np.log(channel, out=np.zeros_like(channel), where=channel > 0)
    ambiguity = -float(np.sum(channel * logs, axis=0) @ forecast)
    return FreeEnergyForm("predictive_efe", risk + ambiguity,
                          {"risk": risk, "ambiguity": ambiguity})


def finite_generalized_future(
    A: np.ndarray, prediction: np.ndarray, preference: np.ndarray, candidate: np.ndarray
) -> FreeEnergyForm:
    """Evaluate one conditional future term in generalized free energy.

    Parameters
    ----------
    A : ndarray
        Column-stochastic outcome likelihood.
    prediction : ndarray
        Predicted state law under a fixed policy.
    preference : ndarray
        Normalized outcome preferences covering the candidate's outcomes.
    candidate : ndarray
        Variational state law supported by the prediction.

    Returns
    -------
    FreeEnergyForm
        State KL plus risk and ambiguity under the candidate, in nats.
        The full functional also needs observed terms and a policy KL.
        See Parr and Friston (2019), equations 19–20.
    """
    channel = _channel(A)
    forecast = _law(prediction, channel.shape[1], "prediction")
    belief = _law(candidate, channel.shape[1], "candidate")
    complexity = _finite_kl(belief, forecast)
    outcomes = finite_expected_free_energy(channel, belief, preference)
    return FreeEnergyForm("generalized_future", complexity + outcomes.total,
                          {"state_complexity": complexity, **outcomes.terms})


def expected_free_energy_form(
    risk: float,
    ambiguity: float,
    epistemic_value: float = 0.0,
) -> FreeEnergyForm:
    """Combine supplied scalar terms for a teaching exercise.

    If risk means outcome KL and ambiguity is expected likelihood entropy,
    information gain is already included. Leave epistemic_value at zero
    for that convention or call finite_expected_free_energy directly."""
    risk_v = _finite_scalar("risk", risk)
    ambiguity_v = _finite_scalar("ambiguity", ambiguity)
    epistemic_v = _finite_scalar("epistemic_value", epistemic_value)
    total = risk_v + ambiguity_v - epistemic_v
    return FreeEnergyForm(
        "expected_free_energy",
        total,
        {"risk": risk_v, "ambiguity": ambiguity_v, "epistemic_value": -epistemic_v},
    )


def free_energy_of_future(
    present_free_energy: float,
    expected_future_free_energy: float,
) -> FreeEnergyForm:
    """Return a simple FEF bridge as present plus expected future free energy."""
    present = _finite_scalar("present_free_energy", present_free_energy)
    future = _finite_scalar("expected_future_free_energy", expected_future_free_energy)
    return FreeEnergyForm(
        "free_energy_of_future",
        present + future,
        {"present_free_energy": present, "expected_future_free_energy": future},
    )


def observed_predicted_free_energy(
    observed_free_energy: float,
    predicted_free_energy: float,
    observation_weight: float = 0.5,
) -> FreeEnergyForm:
    """Blend observed and predicted free-energy terms with a validated weight."""
    weight = _finite_scalar("observation_weight", observation_weight)
    if weight < 0.0 or weight > 1.0:
        raise ValueError("observation_weight must lie in [0, 1]")
    observed = _finite_scalar("observed_free_energy", observed_free_energy)
    predicted = _finite_scalar("predicted_free_energy", predicted_free_energy)
    total = weight * observed + (1.0 - weight) * predicted
    return FreeEnergyForm(
        "observed_predicted_free_energy",
        total,
        {
            "observed_component": weight * observed,
            "predicted_component": (1.0 - weight) * predicted,
        },
    )


def generalized_free_energy_form(
    present_free_energy: float,
    future_free_energy: float,
    information_gain: float = 0.0,
) -> FreeEnergyForm:
    """Combine supplied scalars as an illustrative teaching score.

    This sum does not construct the joint generalized objective. For an
    explicit categorical future term, use finite_generalized_future."""
    present = _finite_scalar("present_free_energy", present_free_energy)
    future = _finite_scalar("future_free_energy", future_free_energy)
    information = _finite_scalar("information_gain", information_gain)
    return FreeEnergyForm(
        "generalized_free_energy",
        present + future - information,
        {
            "present_free_energy": present,
            "future_free_energy": future,
            "information_gain": -information,
        },
    )


def bethe_free_energy_form(
    factor_energy: float,
    variable_entropy: float,
    consistency_penalty: float = 0.0,
) -> FreeEnergyForm:
    """Return a Bethe-style factor energy minus variable entropy decomposition.

    The optional consistency penalty is caller supplied, making this a
    transparent teaching form rather than a full loopy-belief-propagation
    implementation.
    """
    energy = _finite_scalar("factor_energy", factor_energy)
    entropy = _finite_scalar("variable_entropy", variable_entropy)
    penalty = _finite_scalar("consistency_penalty", consistency_penalty)
    return FreeEnergyForm(
        "bethe_free_energy",
        energy - entropy + penalty,
        {
            "factor_energy": energy,
            "negative_variable_entropy": -entropy,
            "consistency_penalty": penalty,
        },
    )


def constrained_bethe_free_energy_form(
    factor_energy: float,
    variable_entropy: float,
    constraint_residual: float,
    penalty_weight: float = 1.0,
) -> FreeEnergyForm:
    """Return a constrained Bethe teaching form with a squared consistency penalty."""
    energy = _finite_scalar("factor_energy", factor_energy)
    entropy = _finite_scalar("variable_entropy", variable_entropy)
    residual = _finite_scalar("constraint_residual", constraint_residual)
    weight = _finite_scalar("penalty_weight", penalty_weight)
    if weight < 0.0:
        raise ValueError("penalty_weight must be non-negative")
    penalty = weight * residual**2
    return FreeEnergyForm(
        "constrained_bethe_free_energy",
        energy - entropy + penalty,
        {
            "factor_energy": energy,
            "negative_variable_entropy": -entropy,
            "constraint_penalty": penalty,
        },
    )


def action_perception_divergence_form(
    perceptual_divergence: float,
    action_divergence: float,
    coupling: float = 0.0,
) -> FreeEnergyForm:
    """Return an additive action-perception divergence decomposition with coupling."""
    perception = _finite_scalar("perceptual_divergence", perceptual_divergence)
    action = _finite_scalar("action_divergence", action_divergence)
    coupling_value = _finite_scalar("coupling", coupling)
    return FreeEnergyForm(
        "action_perception_divergence",
        perception + action + coupling_value,
        {
            "perceptual_divergence": perception,
            "action_divergence": action,
            "coupling": coupling_value,
        },
    )


def free_energy_of_expected_future(
    expected_risk: float,
    expected_ambiguity: float,
    expected_information_gain: float,
) -> FreeEnergyForm:
    """Return the FEEF teaching form ``risk + ambiguity - information_gain``."""
    risk = _finite_scalar("expected_risk", expected_risk)
    ambiguity = _finite_scalar("expected_ambiguity", expected_ambiguity)
    information = _finite_scalar("expected_information_gain", expected_information_gain)
    return FreeEnergyForm(
        "free_energy_of_expected_future",
        risk + ambiguity - information,
        {
            "expected_risk": risk,
            "expected_ambiguity": ambiguity,
            "expected_information_gain": -information,
        },
    )


def static_vfe_decomposition(
    energy: float,
    entropy: float,
    *,
    log_evidence: float | None = None,
    kl_divergence: float | None = None,
) -> FreeEnergyForm:
    """Return Appendix D.1's static VFE as energy minus entropy.

    Optional evidence/KL terms are included as diagnostics; the total remains
    the energy-entropy value so sign errors are easy to test.
    """
    energy_v = _finite_scalar("energy", energy)
    entropy_v = _finite_scalar("entropy", entropy)
    terms = {"energy": energy_v, "negative_entropy": -entropy_v}
    if log_evidence is not None:
        terms["negative_log_evidence"] = -_finite_scalar("log_evidence", log_evidence)
    if kl_divergence is not None:
        terms["kl_divergence"] = _finite_scalar("kl_divergence", kl_divergence)
    return FreeEnergyForm("static_variational_free_energy", energy_v - entropy_v, terms)


def dynamic_vfe_decomposition(
    sensory_error: float,
    state_error: float,
    flow_complexity: float = 0.0,
) -> FreeEnergyForm:
    """Return Appendix D.2's dynamic VFE decomposition from validated scalar terms."""
    sensory = _finite_scalar("sensory_error", sensory_error)
    state = _finite_scalar("state_error", state_error)
    complexity = _finite_scalar("flow_complexity", flow_complexity)
    return FreeEnergyForm(
        "dynamic_variational_free_energy",
        sensory + state + complexity,
        {
            "sensory_error": sensory,
            "state_error": state,
            "flow_complexity": complexity,
        },
    )


def expected_free_energy_decomposition(
    risk: float,
    ambiguity: float,
    information_gain: float = 0.0,
    preference_value: float = 0.0,
) -> FreeEnergyForm:
    """Return Appendix D.3 EFE decomposition with explicit signed terms."""
    risk_v = _finite_scalar("risk", risk)
    ambiguity_v = _finite_scalar("ambiguity", ambiguity)
    information = _finite_scalar("information_gain", information_gain)
    preference = _finite_scalar("preference_value", preference_value)
    return FreeEnergyForm(
        "appendix_expected_free_energy",
        risk_v + ambiguity_v - information - preference,
        {
            "risk": risk_v,
            "ambiguity": ambiguity_v,
            "information_gain": -information,
            "preference_value": -preference,
        },
    )


def renyi_bound(
    probabilities: np.ndarray | list[float],
    energies: np.ndarray | list[float],
    alpha: float,
) -> float:
    """Return a Renyi-style exponential certainty-equivalent energy.

    The quantity is ``log E_p[exp((1-alpha) E)] / (1-alpha)``. As
    ``alpha`` approaches one this approaches ``E_p[E]``; callers should use
    :func:`renyi_limit_energy` for that exact limiting case.
    """
    probs = _probabilities(probabilities)
    energy = _finite_vector("energies", energies)
    if energy.shape != probs.shape:
        raise ValueError("probabilities and energies must have the same shape")
    a = _finite_scalar("alpha", alpha)
    if np.isclose(a, 1.0):
        raise ValueError("alpha must differ from 1; use renyi_limit_energy")
    scaled = (1.0 - a) * energy
    shift = float(np.max(scaled))
    moment = float(np.sum(probs * np.exp(scaled - shift)))
    return float((np.log(moment) + shift) / (1.0 - a))


def renyi_limit_energy(
    probabilities: np.ndarray | list[float],
    energies: np.ndarray | list[float],
) -> float:
    """Return the alpha-to-one limit of :func:`renyi_bound`.

    In that limit the Renyi certainty-equivalent collapses to ordinary
    probability-weighted expected energy.
    """
    probs = _probabilities(probabilities)
    energy = _finite_vector("energies", energies)
    if energy.shape != probs.shape:
        raise ValueError("probabilities and energies must have the same shape")
    return float(probs @ energy)


def free_energy_variant_table(
    risk: np.ndarray | list[float],
    ambiguity: np.ndarray | list[float],
    epistemic_value: np.ndarray | list[float],
) -> dict[str, np.ndarray]:
    """Compare synthetic policy scores under explicit changes in term weights.

    The baseline follows the scalar exercise in ``expected_free_energy_form``,
    B = risk + ambiguity - epistemic_value. The risk-weighted score adds
    0.5 * risk to B. The epistemic-weighted score subtracts another 0.25 *
    epistemic_value. These arbitrary weights illustrate sensitivity. Neither
    curve computes textbook FEF or GFE from these three input vectors.

    The keys ``free_energy_of_future`` and ``generalized_free_energy`` are
    deprecated aliases for ``risk_weighted_score`` and
    ``epistemic_weighted_score``, respectively. Each pair shares an array.

    For outcome-KL risk plus likelihood entropy, omit the extra information
    bonus by passing zeros for epistemic_value. See ``finite_expected_free_energy``
    and ``finite_generalized_future`` for explicit categorical functionals.
    """
    r = _finite_vector("risk", risk)
    a = _finite_vector("ambiguity", ambiguity)
    e = _finite_vector("epistemic_value", epistemic_value)
    if r.shape != a.shape or r.shape != e.shape:
        raise ValueError("risk, ambiguity, and epistemic_value must share a shape")
    efe = r + a - e
    risk_weighted = efe + 0.5 * r
    epistemic_weighted = efe - 0.25 * e
    return {
        "risk": r,
        "ambiguity": a,
        "epistemic_value": e,
        "expected_free_energy": efe,
        "risk_weighted_score": risk_weighted,
        "epistemic_weighted_score": epistemic_weighted,
        "free_energy_of_future": risk_weighted,
        "generalized_free_energy": epistemic_weighted,
    }


__all__ = [
    "FreeEnergyForm",
    "expected_free_energy_form",
    "finite_expected_free_energy",
    "finite_generalized_future",
    "finite_observed_vfe",
    "free_energy_of_future",
    "observed_predicted_free_energy",
    "generalized_free_energy_form",
    "bethe_free_energy_form",
    "constrained_bethe_free_energy_form",
    "action_perception_divergence_form",
    "free_energy_of_expected_future",
    "static_vfe_decomposition",
    "dynamic_vfe_decomposition",
    "expected_free_energy_decomposition",
    "renyi_bound",
    "renyi_limit_energy",
    "free_energy_variant_table",
]
