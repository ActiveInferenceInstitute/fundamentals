"""Publication figures must expose the numerical arrays they display."""

from __future__ import annotations

import json
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from active_inference.gnn_spec import declared_arrays  # noqa: E402
from active_inference.visualizations import plot_companion_page  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestCompanionPage:
    @pytest.mark.parametrize("page", ["weather", "linear", "inverse", "observed", "future"])
    def test_registered_data_and_palette(self, tmp_path, page):
        spec = declared_arrays()
        destination = tmp_path / f"{page}.png"
        fig = plot_companion_page(
            page, spec["A"], spec["D"], save_path=destination, data_root=tmp_path
        )
        assert isinstance(fig, plt.Figure)
        assert destination.stat().st_size > 0
        with Image.open(destination) as image:
            red, green, blue = np.asarray(image.convert("RGB"), dtype=int).transpose(2, 0, 1)
            assert np.all(red >= green) and np.array_equal(blue, green) and np.any(red > green)
        data = next(tmp_path.glob("chapter_*/*.npz"))
        metadata = json.loads(data.with_suffix(".json").read_text())
        with np.load(data) as arrays:
            assert set(metadata["arrays"]) == set(arrays.files)
            if page == "weather":
                assert arrays["joint_hot"].sum() == pytest.approx(0.2075)
                np.testing.assert_allclose(arrays["posterior"], np.array([15, 33, 30, 5]) / 83)
            elif page in ("linear", "inverse"):
                x, posterior = arrays["x_grid"], arrays["posterior"]
                assert np.trapezoid(posterior, x) == pytest.approx(1)
                assert arrays["relative_likelihood"].max() == pytest.approx(1)
                mean = np.trapezoid(x * posterior, x)
                if page == "linear":
                    assert mean == pytest.approx(2.4)
                    assert np.trapezoid((x - mean) ** 2 * posterior, x) == pytest.approx(0.05)
                else:
                    np.testing.assert_allclose(posterior, posterior[::-1], atol=1e-14)
                    assert mean == pytest.approx(0)
            else:
                np.testing.assert_allclose(
                    arrays["future"], arrays["state_kl"] + arrays["risk"] + arrays["ambiguity"]
                )
                assert arrays["observed"][-1] == pytest.approx(-np.log(0.2075))
                assert np.all(np.diff(arrays["observed"]) < 0)
                np.testing.assert_allclose(
                    fig.axes[0].child_axes[0].lines[0].get_ydata(), arrays[page]
                )

    def test_shape_and_unknown_page(self):
        with pytest.raises(ValueError, match="three outcomes"):
            plot_companion_page("weather", np.eye(2), np.full(2, 0.5))
        with pytest.raises(ValueError, match="unknown"):
            plot_companion_page("missing", np.eye(2), np.full(2, 0.5))
