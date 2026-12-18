import hashlib
import json

import numpy as np
import pytest
import torch

from futures_exp.design import checksum
from futures_exp.runner import save_video
from scripts.fastwan import dmd_sigmas, sample_student
from scripts.fastwan_analysis import central_velocity, continuity, paired_statistics, read_pair


def test_central_second_requires_complete_lossless_interval(tmp_path, monkeypatch):
    frames = np.broadcast_to(np.arange(9, dtype=np.uint8)[:, None, None, None], (9, 32, 32, 3))
    path = tmp_path / "clip.mp4"
    save_video(path, frames, 4)
    config = {
        "frames": 9,
        "height": 32,
        "width": 32,
        "fps": 4,
        "condition": "R22",
        "measurement": {"min_frames": 7},
    }

    def inspect_window(rgb, fps, condition, *, settings):
        np.testing.assert_array_equal(rgb, frames[2:7])
        assert settings["min_frames"] == 5
        return [{"factor": "track_vx", "value": 0.5}], {}

    monkeypatch.setattr("scripts.fastwan_analysis.measure", inspect_window)
    assert central_velocity(path, hashlib.sha256(frames.tobytes()).hexdigest(), config) == 0.5
    assert config["measurement"]["min_frames"] == 7
    with pytest.raises(ValueError, match="RGB"):
        central_velocity(path, "wrong", config)


def test_tracking_does_not_bridge_occlusions_or_camera_breaks():
    diagnostics = {"trajectory": [[2, 2]] * 4 + [None] + [[1, 1]] * 2, "bg_breaks": [1]}
    assert continuity(diagnostics) == {"detected_frames": 6, "longest_joint_track": 3}
    assert continuity({"trajectory": [None] * 121, "bg_breaks": []})["longest_joint_track"] == 0


def test_dmd_uses_training_table_and_two_fresh_noise_draws():
    pytest.importorskip("diffusers")
    steps = [1000, 757, 522]
    sigmas = dmd_sigmas(steps)
    assert sigmas == pytest.approx([1.0, 0.75675672, 0.52173913], abs=1e-7)

    class Field:
        dtype = torch.bfloat16

        def __init__(self):
            self.times = []

        def __call__(self, hidden_states, timestep, encoder_hidden_states, return_dict):
            self.times.append(timestep.item())
            return (hidden_states * 0.5 + encoder_hidden_states,)

    field = Field()
    initial = torch.linspace(-1, 1, 120).reshape(1, 2, 3, 4, 5)
    prompt = torch.tensor(0.25, dtype=field.dtype)
    generator = torch.Generator().manual_seed(234)
    result = sample_student(field, prompt, initial, generator, steps, sigmas)
    reference = torch.Generator().manual_seed(234)
    x = initial.transpose(1, 2)
    for i, sigma in enumerate(sigmas):
        pred = x.bfloat16() * 0.5 + prompt
        x = (x.double() - pred.double() * sigma).bfloat16()
        if i != 2:
            eps = torch.randn(x.shape, generator=reference, dtype=field.dtype)
            s = torch.tensor([sigmas[i + 1]])
            x = ((1 - s) * x + s * eps).bfloat16()
    assert field.times == steps
    assert torch.equal(generator.get_state(), reference.get_state())
    assert torch.equal(result, x.transpose(1, 2))


def test_complete_pairs_and_floor():
    result = paired_statistics([[1, 2], [2, 4], [3, 6], [4, None]], 0.0)
    assert result["counts_TS"] == [4, 3]
    assert result["paired"] == 3
    assert result["variance_TS"] == [1.0, 4.0]
    assert result["ratio"] == result["ratio_low"] == result["ratio_high"] == 4.0
    assert result["difference"] == 3
    assert 0 < result["ratio_invalid"] < 1
    assert paired_statistics([[1, 2], [2, 4], [3, 6]], 1)["ratio"] is None
    assert paired_statistics([[1, None], [2, 4], [3, 6]], 0)["ratio"] is None
    assert paired_statistics([[None, None]] * 4, 0)["paired"] == 0
    assert np.isclose(paired_statistics([[1, 0], [2, 0], [3, 0]], 0)["ratio"], 0)


def test_mismatched_seed_hash_and_corrupt_video_are_rejected(tmp_path):
    for role in ("T", "S"):
        video = tmp_path / f"{role}-123.mp4"
        video.write_bytes(b"test")
        record = {
            "seed": 123,
            "role": role,
            "run": "key",
            "shape": [1, 48, 31, 44, 80],
            "initial_sha256": role,
            "video_sha256": checksum(video),
        }
        video.with_suffix(".json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unmatched input"):
        read_pair(tmp_path, 123, "key")
    (tmp_path / "T-123.mp4").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        read_pair(tmp_path, 123, "key")
