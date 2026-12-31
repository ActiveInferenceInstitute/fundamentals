"""Direct tests for application-level Part III demo helpers."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from active_inference.estimators.applications import (
    robotics_theory_landscape,
    simulate_fault_tolerant_control,
    simulate_robot_navigation,
    simulate_social_inference,
)


class TestNavigationAndControl:
    def test_robot_navigation_reaches_goal_and_prefers_it(self) -> None:
        result = simulate_robot_navigation(n_steps=25, goal=(2.0, 1.0))
        np.testing.assert_allclose(result.path[-1], result.goal)
        assert result.distance[-1] == pytest.approx(0.0)
        assert result.preference[-1] > result.preference[0]

    def test_fault_tolerant_control_compensates_after_efficacy_drop(self) -> None:
        result = simulate_fault_tolerant_control(
            n_steps=9, fault_time=0.5, post_fault_efficacy=0.5
        )
        np.testing.assert_array_equal(result.efficacy, [1] * 4 + [0.5] * 5)
        np.testing.assert_array_equal(result.error[:4], np.zeros(4))
        # At the peak, the old gain is still one. The next gain is 1.5.
        assert result.actual[4] == pytest.approx(0.5)
        assert result.error[4] == pytest.approx(0.5)
        assert result.error[5] == pytest.approx(0.25 * np.sin(5 * np.pi / 8))
        np.testing.assert_allclose(result.error, result.desired - result.actual)
        assert np.all(np.diff(result.error[4:]) < 0)

    def test_unit_efficacy_has_no_error(self) -> None:
        result = simulate_fault_tolerant_control(fault_time=0.0, post_fault_efficacy=1.0)
        np.testing.assert_array_equal(result.actual, result.desired)

    @pytest.mark.parametrize("efficacy", [0.0, 1.1, np.nan])
    def test_invalid_efficacy(self, efficacy: float) -> None:
        with pytest.raises(ValueError, match="post_fault_efficacy"):
            simulate_fault_tolerant_control(post_fault_efficacy=efficacy)

    @pytest.mark.parametrize("time", [-0.1, 1.1, np.nan])
    def test_invalid_fault_time(self, time: float) -> None:
        with pytest.raises(ValueError, match="fault_time"):
            simulate_fault_tolerant_control(fault_time=time)


class TestSocialAndTheory:
    def test_social_inference_updates_binary_belief_trace(self) -> None:
        result = simulate_social_inference([1, 1, 0, 1], accuracy=0.8)
        np.testing.assert_allclose(result.beliefs.sum(axis=1), np.ones(result.beliefs.shape[0]))
        assert result.final_intention == int(np.argmax(result.beliefs[-1]))
        with pytest.raises(ValueError, match="binary"):
            simulate_social_inference([0, 2])

    def test_robotics_theory_landscape_shapes_align(self) -> None:
        result = robotics_theory_landscape()
        assert result.themes.shape == result.active_inference_weight.shape == result.control_weight.shape
        assert np.all(result.active_inference_weight > 0.0)
        np.testing.assert_array_equal(result.themes, [0, 1, 2, 3])


class TestApplicationReference:
    @pytest.mark.parametrize(
        "function", [simulate_fault_tolerant_control, robotics_theory_landscape]
    )
    def test_reference_matches_callable_signature(self, function) -> None:
        reference = Path(__file__).resolve().parents[2] / "docs/reference/estimators.md"
        signature = inspect.signature(function)
        bare = signature.replace(
            parameters=[
                p.replace(annotation=inspect.Parameter.empty)
                for p in signature.parameters.values()
            ],
            return_annotation=inspect.Signature.empty,
        )
        row = f"| `{function.__name__}{bare}` |"
        assert row in reference.read_text(encoding="utf-8")
