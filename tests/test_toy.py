import json

import numpy as np
import pytest

from futures_exp.measurement import measure
from futures_exp.toy import calibrate, simulate


@pytest.mark.parametrize("scene", ["fall", "pin", "collision"])
def test_direction_is_absent_from_the_condition(scene):
    left, minus = simulate(1.3, -1, scene=scene)
    right, plus = simulate(1.3, 1, scene=scene)
    np.testing.assert_array_equal(left[0], right[0])
    assert left.shape == right.shape
    assert not np.array_equal(left[-1], right[-1])
    assert plus["landing_dx"] == -minus["landing_dx"]
    if scene == "pin":
        assert plus["vx"] == 0
        np.testing.assert_array_equal(left[1], right[1])
    elif scene == "collision":
        assert plus["rebound_vy"] == pytest.approx(-0.6 * plus["impact_vy"])


@pytest.mark.parametrize("height", [0.5, 1.0, 2.0])
def test_analytic_conditional_distribution_and_pixel_recovery(height):
    speed, g, fps, scale = 1.5, 9.81, 32, 24
    displacements = []
    for sign in (-1, 1):
        frames, truth = simulate(height, sign)
        displacements.append(truth["landing_dx"])
        assert truth["fall_time"] == pytest.approx(np.sqrt(2 * height / g))
        assert truth["landing_dx"] == pytest.approx(sign * speed * truth["fall_time"])
        rows, diag = measure(
            frames,
            fps,
            "TOY",
            settings={"known_static_camera": True, "floor_y_px": 118, "contact_px": 0.5},
        )
        values = {r["factor"]: r["value"] for r in rows}
        assert values["fall_time"] == pytest.approx(truth["fall_time"], abs=1 / fps)
        assert values["right"] == float(sign == 1)
        assert values["dx"] * 128 / scale == pytest.approx(truth["landing_dx"], abs=1 / scale)
        assert values["contact"] == 1
        assert all(p is not None for p in diag["trajectory"])
    assert np.var(displacements) == pytest.approx(2 * speed**2 * height / g)


def test_condition_filenames_independent_of_rng_and_direction(tmp_path):
    for i in (0, 1):
        output = tmp_path / str(i)
        summary = calibrate(
            output, heights=(0.5, 2.0), samples=2, seed=i, right_probability=float(i)
        )
        assert summary["slope_t2"] == pytest.approx(2 / 9.81, abs=0.03)
        assert all(
            r["variance_x"] == 0 and r["right_probability"] == i for r in summary["by_height"]
        )
        for key in ("truth", "tracked", "errors"):
            data = json.loads((output / f"{key}.json").read_text())
            assert len(data) == 4
            if key == "errors":
                assert all(abs(r["fall_time"]) <= 1 / 32 for r in data)
                assert all(abs(r["landing_dx"]) <= 1 / 24 for r in data)
    left, right = [
        {p.name: p.read_bytes() for p in (tmp_path / str(i) / "inputs").iterdir()} for i in (0, 1)
    ]
    assert left == right and len(left) == 2


def test_invalid_scenes_do_not_silently_crop_or_bias_labels():
    for height, sign in ((1, 0), (-1, 1), (100, 1)):
        with pytest.raises(ValueError):
            simulate(height, sign)
