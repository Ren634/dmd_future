import json

import cv2
import numpy as np
import pytest

from futures_exp.measurement import measure, overlay


def _clip(*, pan=0, vx=2, frames=12, two=False):
    """Object moves relative to a horizontally translating textured wall."""
    rng = np.random.default_rng(37)
    background = rng.integers(26, 53, (80, 160, 1), dtype=np.uint8)
    wall = np.repeat(background, 3, axis=-1)
    result = []
    for i in range(frames):
        frame = wall[:, 32 - i * pan : 160 - i * pan].copy()
        cv2.circle(frame, (30 + (vx + pan) * i, 40), 6, (240, 70, 20), -1)
        if two:
            cv2.circle(frame, (90 + (pan - 1) * i, 40), 6, (35, 200, 250), -1)
        result.append(frame)
    return np.stack(result)


@pytest.mark.parametrize("pan", [0, 1, 2])
def test_normalized_motion_compensates_for_camera_pan(pan):
    frames = _clip(pan=pan)
    rows, diagnostics = measure(frames, 10, "R01")
    json.dumps([rows, diagnostics], allow_nan=False)
    assert not diagnostics["broken"]
    assert min(diagnostics["bg_points"]) >= 6
    assert len(rows) == len({r["factor"] for r in rows})
    values = {r["factor"]: r["value"] for r in rows}
    assert values["x0"] == pytest.approx(30 / 128, abs=0.005)
    assert values["y0"] == pytest.approx(0.5, abs=0.01)
    assert values["camera_dx"] == pytest.approx(pan * 11 / 128, abs=0.008)
    assert values["zoom"] == pytest.approx(1.0, abs=0.01)
    assert values["vx"] == pytest.approx(20 / 128, abs=0.015)
    assert values["dx"] == pytest.approx(22 / 128, abs=0.01)
    assert values["vy"] == pytest.approx(0, abs=0.02)
    assert values["direction_cos"] == pytest.approx(1, abs=0.01)
    assert values["right"] == 1
    assert values["red"] > values["green"] > values["blue"]
    assert values["brightness"] > values["bg_brightness"]
    assert 0 < values["hf_ratio"] < 1
    assert next(r for r in rows if r["factor"] == "contact")["applicable"] is False
    annotated = overlay(frames, diagnostics)
    assert not np.shares_memory(annotated, frames)
    assert np.any(annotated != frames)


def test_negative_contact_is_distinct_from_unobserved_or_missing():
    frames = _clip(two=True)
    rows, _ = measure(frames, 10, "C01")
    contact = next(r for r in rows if r["factor"] == "contact")
    assert contact["valid"] and contact["value"] == 0
    assert next(r for r in rows if r["factor"] == "contact_time")["reason"] == "no_contact"
    frames[5] = 30
    rows, diag = measure(frames, 10, "C01")
    contact = next(r for r in rows if r["factor"] == "contact")
    assert contact["applicable"] and not contact["valid"] and contact["value"] is None
    assert "track_lost_or_occluded" in diag["flags"]
    assert diag["trajectory"][5] is None


def test_observed_contact_uses_the_predeclared_pixel_tolerance():
    frames = _clip(two=True, frames=16)
    rows, diag = measure(frames, 10, "C01", settings={"contact_px": 3})
    values = {r["factor"]: r["value"] for r in rows}
    assert values["contact"] == 1 and values["contact_time"] == 1.5
    assert len(diag["second_trajectory"]) == len(frames)
    assert not np.array_equal(overlay(frames, diag), frames)


def test_failure_modes_are_explicit_and_do_not_hide_appearance():
    constant = np.full((7, 64, 64, 3), 35, np.uint8)
    rows, diag = measure(constant, 16, "F01")
    by_name = {r["factor"]: r for r in rows}
    assert diag["broken"] and "frozen" in diag["flags"]
    assert by_name["dx"]["value"] is None
    assert by_name["hf_ratio"]["reason"] == "undefined"
    assert by_name["brightness"]["value"] == pytest.approx(35 / 255)
    assert by_name["bg_brightness"]["reason"] == "no_foreground_mask"
    assert by_name["contact"]["value"] is None
    constant[3:] = 235
    _, diag = measure(constant, 16, "K01")
    assert "cut" in diag["flags"]


def test_screen_motion_cannot_replace_unknown_camera():
    frames = _clip()
    frames[frames[:, :, :, 0] < 100] = 30
    rows, diag = measure(frames, 16, "F01")
    assert "insufficient_background" in diag["flags"]
    assert next(r for r in rows if r["factor"] == "dx")["value"] is None
    rows, diag = measure(frames, 16, "F01", settings={"known_static_camera": True})
    assert next(r for r in rows if r["factor"] == "dx")["valid"]
    assert next(r for r in rows if r["factor"] == "contact")["reason"] == "contact_unconfirmed"


def test_wall_rebound_with_visible_support():
    frames = np.full((15, 80, 120, 3), 30, dtype=np.uint8)
    frames[:, :, 90:] = 165
    for i, frame in enumerate(frames):
        cv2.circle(frame, (84 - 4 * abs(i - 7), 40), 6, (230, 80, 20), -1)
    rows, _ = measure(frames, 10, "B03", settings={"known_static_camera": True})
    values = {r["factor"]: r["value"] for r in rows}
    assert values["contact"] == 1.0
    assert values["contact_time"] == pytest.approx(0.7)
    assert values["v_before"] == pytest.approx(40 / 120, abs=0.02)
    assert values["v_after"] == pytest.approx(-40 / 120, abs=0.02)


def test_input_shape_and_settings_are_checked():
    with pytest.raises(ValueError):
        measure(_clip(), 0, "F01")
    with pytest.raises(ValueError):
        measure(_clip().astype(float), 16, "K02")
    with pytest.raises(ValueError):
        measure(_clip(), 16, "F01", settings={"min_confidence": 0})


@pytest.mark.parametrize("pan", [0, 1, 2])
def test_red_ball_visible_interval_excludes_late_loss_and_uses_background(pan):
    frames = _clip(pan=pan)
    frames[8:] = _clip(pan=pan, vx=0)[8:]
    frames[8:, :, :, 0] = frames[8:, :, :, 1]
    rows, diag = measure(frames, 10, "R01", settings={"red_ball": True})
    r = {x["factor"]: x["value"] for x in rows}
    assert diag["track_window"] == [0, 8]
    assert r["dx"] is None
    assert r["vx"] == pytest.approx(20 / 128, abs=0.015)
    assert r["track_vx"] == pytest.approx(20 / 128, abs=0.015)
    assert r["track_vy"] == pytest.approx(0, abs=0.015)
    assert r["camera_vx"] == pytest.approx(pan * 10 / 128, abs=0.015)
    assert r["screen_vx"] == pytest.approx((pan + 2) * 10 / 128, abs=0.015)


def test_visible_intervals_do_not_bridge_occlusion_or_use_future_for_initial_speed():
    frames = _clip(frames=14)
    for frame in frames[[0, 7]]:
        assert frame.max() == 240
    frames[[0, 7], :, :, 0] = frames[[0, 7], :, :, 1]
    rows, diag = measure(frames, 10, "R01", settings={"red_ball": True})
    r = {x["factor"]: x["value"] for x in rows}
    assert diag["track_window"] == [1, 7]  # Two equal 6-frame runs.
    assert r["track_speed"] == pytest.approx(20 / 128, abs=0.015)
    assert r["vx"] is None and r["x0"] is None and r["dx"] is None
    frames[[3, 10], :, :, 0] = frames[[3, 10], :, :, 1]
    rows, diag = measure(frames, 10, "R01", settings={"red_ball": True})
    assert diag["track_window"] is None
    assert not next(r for r in rows if r["factor"] == "track_vx")["valid"]


def test_large_red_ball_clipping_distractors_and_textureless_background():
    frames = np.random.default_rng(42).integers(60, 85, (1, 80, 128, 1), dtype=np.uint8)
    frames = np.tile(frames, (8, 1, 1, 3))
    for i, frame in enumerate(frames):
        cv2.circle(frame, (40 + 2 * i, 40), 23, (190, 28, 18), -1)
    rows, _ = measure(frames, 10, "R01", settings={"red_ball": True})
    assert next(r for r in rows if r["factor"] == "track_vx")["value"] == pytest.approx(
        20 / 128, abs=0.015
    )
    flat = frames.copy()
    flat[flat[:, :, :, 0] < 100] = 72
    for invalid in [flat, frames[:, :, 35:], frames.copy()]:
        if invalid.shape == frames.shape and invalid is not flat:
            for frame in invalid:
                cv2.circle(frame, (102, 40), 22, (235, 22, 28), -1)
        rows, diag = measure(invalid, 10, "R01", settings={"red_ball": True})
        assert diag["track_window"] is None
        assert next(r for r in rows if r["factor"] == "track_vx")["value"] is None
    with pytest.raises(ValueError, match="single object"):
        measure(frames, 10, "C01", settings={"red_ball": True})
