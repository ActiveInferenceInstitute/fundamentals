"""Print figures for the companion, drawn directly from the model quantities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..core.free_energy_forms import (
    finite_expected_free_energy,
    finite_generalized_future,
    finite_observed_vfe,
)
from ..core.generative_model import LinearGaussianModel
from ..core.inference import GridBayesianInference
from ..utils.grids import make_grid
from ..utils import save_chapter_data
from .plotting import save_or_show

_INK, _RED, _GRAY = "#101010", "#a50f0f", "#525252"
_STATES = ("Rainy", "Cloudy", "Sunny", "Snowy")


def _observation(A, prior):
    """Read the hot row of the committed weather likelihood."""
    channel, d = np.asarray(A, dtype=float), np.asarray(prior, dtype=float)
    if channel.shape != (3, 4) or d.shape != (4,):
        raise ValueError("weather requires three outcomes and four states")
    finite_expected_free_energy(channel, d, np.full(3, 1 / 3))
    joint = d * channel[1]
    if not joint.sum():
        raise ValueError("hot cue must have positive evidence")
    return joint, joint / joint.sum()


def _inversion(quadratic):
    """Run the same likelihoods and integration grids as the two Chapter 1 scripts."""
    if quadratic:
        model = LinearGaussianModel(
            beta0=3.0,
            beta1=2.0,
            sigma2_y=0.05,
            prior_kind="uniform",
            uniform_low=-2.5,
            uniform_high=2.5,
            psi=np.square,
        )
        grid, y = make_grid(-2.5, 2.5, 600), 5.0
    else:
        model = LinearGaussianModel(
            beta0=3.0,
            beta1=2.0,
            sigma2_y=0.25,
            m_x=4.0,
            s2_x=0.25,
            prior_kind="gaussian",
        )
        grid, y = make_grid(0.0, 5.0, 500), 7.0
    return GridBayesianInference(model, grid).infer(y)


def _sweep(A, prior, posterior):
    """Interpolate state beliefs while holding the forecasting model fixed."""
    t = np.linspace(0, 1, 101)
    preference = np.full(A.shape[0], 1.0 / A.shape[0])
    states = (1 - t[:, None]) * prior + t[:, None] * posterior
    observed = [finite_observed_vfe(A, prior, 1, q) for q in states]
    future = [finite_generalized_future(A, prior, preference, q) for q in states]
    return {
        "t": t,
        "states": states,
        "preference": preference,
        "observed": np.array([r.total for r in observed]),
        "future": np.array([r.total for r in future]),
        "risk": np.array([r.terms["risk"] for r in future]),
        "ambiguity": np.array([r.terms["ambiguity"] for r in future]),
        "state_kl": np.array([r.terms["state_complexity"] for r in future]),
    }


def _label(ax, x, y, text, *, size=12, color=_INK, bold=False, align="left"):
    """Place a text label in canvas coordinates."""
    ax.text(
        x,
        y,
        text,
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        fontsize=size,
        linespacing=1.45,
        transform=ax.transAxes,
    )


def _cover(ax, A, d, joint, posterior):
    """Align the four weather states with their posterior mass bars."""
    _label(ax, 0.02, 0.95, "WEATHER MODEL     /     CONDITIONING ON HOT", color=_RED, bold=True)
    _label(ax, 0.02, 0.82, "Which state best explains the cue?", size=22, bold=True)
    for x, label in zip(
        (0.02, 0.21, 0.35, 0.52, 0.68), ("State", "Prior", "Likelihood", "Joint", "Posterior")
    ):
        _label(ax, x, 0.68, label, bold=True, size=11)
    for i, state in enumerate(_STATES):
        y = 0.57 - i * 0.104
        for x, value in (
            (0.02, state),
            (0.21, f"{d[i]:.2f}"),
            (0.35, f"{A[1, i]:.2f}"),
            (0.52, f"{joint[i]:.4f}"),
        ):
            _label(ax, x, y, value)
        ax.barh(
            y,
            0.21 * posterior[i] / posterior.max(),
            left=0.68,
            height=0.044,
            color=_RED if posterior[i] == posterior.max() else _INK,
        )
        _label(ax, 0.984, y, f"{posterior[i]:.3f}", align="right", bold=True)
    ax.axhline(0.176, xmin=0.02, xmax=0.98, lw=0.8, color=_GRAY)
    _label(ax, 0.02, 0.090, f"Evidence   {joint.sum():.4f}", color=_RED, size=15, bold=True)
    _label(ax, 0.984, 0.090, "Divide each joint mass by the evidence.", align="right")


def _axes(ax, pos, title, xlabel, ylabel):
    """Add a chart at a fixed position without changing the parent scale."""
    plot = ax.inset_axes(pos)
    plot.set_title(title, loc="left", fontsize=13.5, color=_INK, weight="bold", pad=9)
    plot.set(xlabel=xlabel, ylabel=ylabel)
    plot.tick_params(labelsize=10, length=2, colors=_GRAY)
    plot.spines[["right", "top"]].set_visible(False)
    plot.spines[["left", "bottom"]].set_color("#bbbbbb")
    plot.grid(axis="y", lw=0.6, color="#dddddd")
    plot.set_axisbelow(True)
    return plot


def _densities(ax, quadratic):
    """Draw the three normalized or relative densities and return the grid arrays."""
    result = _inversion(quadratic)
    law = "3 + 2x²" if quadratic else "3 + 2x"
    _label(
        ax,
        0.02,
        0.97,
        f"OBSERVATION MEAN     {law}      /      MEASURED VALUE     {5 if quadratic else 7}",
        color=_RED,
        bold=True,
    )
    readings = (
        (
            ("Uniform prior", "The grid treats equal lengths\non either side of zero alike."),
            ("Two explanations", "Changing the sign of x leaves\nthe likelihood unchanged."),
            ("Two posterior modes", "Both signs remain plausible.\nThe mean falls between peaks."),
        )
        if quadratic
        else (
            ("Prior centered at four", "The state variance is 0.25.\nThe prior favors larger x."),
            ("Cue favors two", "The likelihood compares how\nwell each state fits the cue."),
            ("Posterior shifts left", "The slope doubles a state shift\nin the observation space."),
        )
    )
    for i, (title, values, ylabel) in enumerate(
        (
            ("Prior", result.prior, "Density"),
            ("Relative likelihood", result.likelihood, "Relative value"),
            ("Posterior", result.posterior, "Density"),
        )
    ):
        y = 0.70 - i * 0.29
        chart = _axes(ax, (0.115, y, 0.49, 0.166), title, "Hidden state x", ylabel)
        color = _RED if i == 2 else _INK
        chart.plot(result.x_grid, values, color=color, lw=2.3)
        chart.fill_between(result.x_grid, values, color=color, alpha=0.09)
        chart.set(xlim=(result.x_grid[0], result.x_grid[-1]), ylim=(0, values.max() * 1.13))
        _label(ax, 0.65, y + 0.129, readings[i][0], color=color, bold=True, size=11.5)
        _label(ax, 0.65, y + 0.064, readings[i][1], size=10.7)
    _label(
        ax,
        0.02,
        0.02,
        f"Posterior mean   {result.posterior_mean:z.3f}        Variance   {result.posterior_variance:.3f}",
        color=_RED,
        size=13,
        bold=True,
    )
    return {
        "x_grid": result.x_grid,
        "prior": result.prior,
        "relative_likelihood": result.likelihood,
        "posterior": result.posterior,
        "log_evidence": [result.log_evidence],
    }


def _scores(ax, values, future):
    """Plot the selected functional and its two endpoint decompositions."""
    t = values["t"]
    curve = values["future" if future else "observed"]
    reference = curve[0] if future else curve[-1]
    title = "Generalized future contribution" if future else "Variational free energy"
    _label(
        ax,
        0.025,
        0.964,
        "FUTURE OUTCOME     /     UNIFORM PREFERENCES"
        if future
        else "OBSERVED OUTCOME     /     HOT",
        color=_RED,
        bold=True,
    )
    chart = _axes(ax, (0.13, 0.58, 0.81, 0.27), title, "Interpolation weight t", "Nats")
    chart.plot(t, curve, lw=2.6, color=_RED)
    chart.axhline(reference, color=_INK, lw=1.3, ls="--")
    chart.scatter([0, 1], curve[[0, -1]], s=46, color=_RED, zorder=3)
    chart.set(xlim=(-0.04, 1.04))
    note = (
        "Dashed line    Expected free energy at the forecast"
        if future
        else ("Dashed line    Surprisal of the fixed observation")
    )
    _label(ax, 0.13, 0.465, note, bold=True, size=11)
    columns = (0.025, 0.51, 0.925)
    rows = [("Candidate", "Prior   ·   t = 0", "Posterior   ·   t = 1")]
    if future:
        rows += [
            ("State divergence", values["state_kl"]),
            ("Outcome risk", values["risk"]),
            ("Ambiguity", values["ambiguity"]),
            ("Future total", curve),
        ]
    else:
        rows += [
            ("Complexity", values["state_kl"]),
            ("Negative accuracy", curve - values["state_kl"]),
            ("Variational total", curve),
            ("Excess over minimum", curve - reference),
        ]
    for i, row in enumerate(rows):
        text = row if i == 0 else (row[0], f"{row[1][0]:.5f}", f"{row[1][-1]:.5f}")
        for j, (x, word) in enumerate(zip(columns, text)):
            _label(
                ax,
                x,
                0.365 - 0.075 * i,
                word,
                align="left" if j == 0 else "right",
                bold=i in (0, 4),
                color=_RED if i == 4 else _INK,
            )


def plot_companion_page(
    page: str,
    A: np.ndarray,
    prior: np.ndarray,
    *,
    ax: plt.Axes | None = None,
    save_path: Path | str | None = None,
    data_root: Path | str | None = None,
    show: bool = False,
) -> plt.Figure:
    """Render one print page on the provided axes or a new canvas.

    Parameters
    ----------
    page : str
        One of weather, linear, inverse, observed or future.
    A, prior : ndarray
        Weather likelihood and state prior in the published GNN order.
    ax : Axes, optional
        Parent canvas for the panels.
    save_path : path, optional
        File to write with the normal companion export helper.
    data_root : path, optional
        Store the plotted arrays with a matching chapter manifest beside the study.
    show : bool
        Display the figure in interactive sessions.

    Returns
    -------
    Figure
        Composed figure. The historical Chapter 1 image files are untouched.
    """
    if data_root is not None and save_path is None:
        raise ValueError("a data export requires save_path")
    if page not in ("weather", "linear", "inverse", "observed", "future"):
        raise ValueError(f"unknown companion page {page!r}")
    channel, d = np.asarray(A, dtype=float), np.asarray(prior, dtype=float)
    joint, posterior = _observation(channel, d)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5.4 if page == "weather" else 9), constrained_layout=True)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    if page == "weather":
        raw = {"likelihood": channel, "prior": d, "joint_hot": joint, "posterior": posterior}
        _cover(ax, channel, d, joint, posterior)
    elif page in ("linear", "inverse"):
        raw = _densities(ax, page == "inverse")
    else:
        raw = _sweep(channel, d, posterior)
        _scores(ax, raw, page == "future")
    save_or_show(ax.figure, save_path, show=show)
    if data_root is not None and save_path is not None:
        chapter = 1 if page in ("linear", "inverse") else 9
        save_chapter_data(
            chapter,
            page,
            raw,
            {"kind": "manuscript"},
            figures=[save_path],
            root=data_root,
        )
    return ax.figure
