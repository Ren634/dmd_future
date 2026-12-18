"""CPU-only contract tests. No released models, prompts or videos are loaded."""

import json
from copy import deepcopy
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from futures_exp.wan import (
    STUDENT_GRID,
    TEACHER,
    Wan,
    _load_student,
    _read_biases,
    _verify,
    schedule,
)


class _TwoBlocks(nn.Module):
    """Tiny conditional vector field to observe the actual hook calls."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.calls = []

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict):
        self.calls.append(timestep.item())
        tokens = hidden_states + encoder_hidden_states
        for block in self.blocks:
            tokens = block(tokens)
        return (tokens,)


@pytest.fixture
def fake():
    net = Wan.__new__(Wan)
    net.device = torch.device("cpu")
    net.transformer = _TwoBlocks()
    net.sigmas, net.timesteps = schedule({}, "S")
    net.method = "S"
    net.layers = {1}
    net.steps = {0}
    net.cfg = 1.0
    net.scheduler = None
    net.biases = {}
    state = {
        "index": 0,
        "history": {},
        "text": torch.zeros(1, 1, 2),
        "sigmas": net.sigmas.copy(),
        "timesteps": net.timesteps.copy(),
    }
    return net, state


def test_grid_and_shapes_before_loading():
    for method in ("S", "S+R", "T4"):
        grid, steps = schedule({"models": {"shift": 42}}, method)
        assert grid == [0.999, 0.937, 0.833, 0.624, 0]
        assert steps == [999, 937, 833, 624]
    grid, steps = schedule({}, "T")
    assert len(grid) == 51 and len(steps) == 50
    assert grid[0] == pytest.approx(5 * 0.999 / (1 + 4 * 0.999))
    assert grid[-1] == 0 and steps[0] == 999
    assert (np.diff(grid) < 0).all()
    with pytest.raises(ValueError):
        schedule({"models": {"shift": 0}}, "T")
    with pytest.raises(ValueError):
        schedule({"models": {"teacher_steps": 1001}}, "T")
    with pytest.raises(ValueError, match="frames"):
        Wan({"height": 256, "width": 256, "frames": 16}, "T")
    with pytest.raises(ValueError, match="divisible"):
        Wan({"height": 256, "width": 248, "frames": 17}, "T")


def test_first_step_only_and_hook_removal(fake):
    net, state = fake
    x = torch.ones(3, 2)
    baseline, _ = net.predict(x, 0, state)
    net.method = "S+R"
    disabled, _ = net.predict(x, 0, state)
    assert torch.equal(disabled, baseline)
    net.biases = {0: torch.tensor([1.0, 2.0]), 1: torch.tensor([0.0, -3.0])}
    rng = torch.random.get_rng_state()
    for i in range(4):
        v, features = net.predict(x, i, state)
        if i == 0:
            assert torch.equal(v, baseline + torch.tensor([1.0, -1.0]))
            assert features.keys() == {"block_1"}
            np.testing.assert_array_equal(features["block_1"], [2, 0])
        else:
            assert torch.equal(v, baseline)
            assert features == {}
        assert all(not b._forward_hooks for b in net.transformer.blocks)
        next_x = net.step(x, v, i, state)
        torch.testing.assert_close(next_x, x + (STUDENT_GRID[i + 1] - STUDENT_GRID[i]) * v)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert net.transformer.calls == [999, 999, 999, 937, 833, 624]


def test_matched_time_probes_cfg_and_timestep_guard(fake):
    net, state = fake
    x = torch.zeros(3, 2)
    with pytest.raises(ValueError, match="trained"):
        net.at_sigma(x, 0.7, state)
    value, features = net.at_sigma(x, 0.937, state)
    assert torch.equal(value, x) and "block_1" in features
    net.method = "T"
    net.cfg = 5
    state["text"] = torch.tensor([[[3, 2]], [[1, 0]]])
    value, features = net.at_sigma(x, 0.7125, state)
    assert net.transformer.calls == [937, 712.5, 712.5]
    assert net.at_sigma(x, 0.0, state, capture=False)[1] == {}
    np.testing.assert_array_equal(features["block_1"], [3, 2])
    assert torch.equal(value, x + torch.tensor([11, 10]))
    assert state["index"] == 0
    with pytest.raises(ValueError, match="index"):
        net.predict(x, 2, state)
    state["sigmas"][0] = 0.3
    with pytest.raises(ValueError, match="schedule"):
        net.step(x, x, 0, state)


def test_start_keeps_text_padding_zero_and_prompts_separate(fake):
    pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    net, _ = fake
    net.negative = "negative"

    def tokenize(texts, **kwargs):
        assert texts == ["positive prompt", "negative"]
        assert kwargs["max_length"] == 512 and kwargs["padding"] == "max_length"
        return transformers.BatchEncoding(
            {
                "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
                "attention_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
            }
        )

    net.tokenizer = tokenize
    net.text_encoder = lambda ids, attention_mask: SimpleNamespace(
        last_hidden_state=ids[..., None].float()
    )
    state = net.start("  positive  prompt ")
    assert state["index"] == 0 and not state["history"]
    assert state["text"].squeeze(-1).tolist() == [[1, 2, 0], [4, 0, 0]]
    state["sigmas"][0] = 0
    assert net.sigmas[0] == 0.999


def test_unipc_matches_native_and_serialized_branch(tmp_path, fake):
    diffusers = pytest.importorskip("diffusers")
    net, state = fake
    native = diffusers.UniPCMultistepScheduler(
        num_train_timesteps=1000,
        use_flow_sigmas=True,
        prediction_type="flow_prediction",
        flow_shift=3,
    )
    native.save_pretrained(tmp_path / "scheduler")
    native = diffusers.UniPCMultistepScheduler.from_pretrained(
        tmp_path / "scheduler", local_files_only=True, flow_shift=5
    )
    native.set_timesteps(50)
    net.scheduler = deepcopy(native)
    net.sigmas, net.timesteps = schedule({}, "T")
    assert net.sigmas == native.sigmas.tolist()
    assert net.timesteps == native.timesteps.tolist()
    state.update(sigmas=net.sigmas, timesteps=net.timesteps)
    x = torch.linspace(-1, 1, 12).reshape(1, 3, 2, 2)
    expected = x[None]
    for i, timestep in enumerate(native.timesteps):
        if i == 3:
            torch.save((x, state), tmp_path / "state.pt")
        expected = native.step(expected.square() / 10, timestep, expected).prev_sample
        x = net.step(x, x.square() / 10, i, state)
        assert torch.equal(x, expected[0])
    assert net.scheduler.step_index is None and net.scheduler.model_outputs == [None, None]
    resumed, restored = torch.load(tmp_path / "state.pt", weights_only=True)
    assert restored["history"]["_step_index"] == 3
    for i in range(3, 50):
        resumed = net.step(resumed, resumed.square() / 10, i, restored)
    assert torch.equal(x, resumed)


def test_vae_rgb_and_latent_normalization(fake):
    net, _ = fake
    net.mean = torch.tensor([-0.3, 0.1, 1])[:, None, None, None]
    net.std = torch.tensor([0.5, 1, 2])[:, None, None, None]
    net.vae = SimpleNamespace(
        encode=lambda x: SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: x)),
        decode=lambda x, return_dict: (x,),
    )
    frames = np.arange(72, dtype=np.uint8).reshape(2, 3, 4, 3)
    latent = net.encode(frames)
    assert latent.shape == (3, 2, 3, 4)
    assert latent[0, 0, 0, 0] == pytest.approx(-1.4)
    np.testing.assert_array_equal(net.decode(latent), frames)


def test_adapter_manifest_and_sha(tmp_path):
    shared = {
        "step": 300,
        "t_list": list(STUDENT_GRID),
        "student_ckpt_iter": 1000,
        "active_interval": 0,
        "blocks": [0],
        "shift": 5,
        "micro_steps": 13,
        "teacher_guidance_scale": 5,
        "student_checkpoint": "path/dmd2_t2v_vipe/0001000",
    }
    manifest = {
        **shared,
        "teacher": TEACHER,
        "seed": 42,
        "student_guidance_scale": None,
        "num_parameters": 2,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256"):
        _verify(tmp_path, {path.name: "wrong"})
    block = SimpleNamespace(attn1=SimpleNamespace(to_out=[SimpleNamespace(out_features=2)]))
    model = SimpleNamespace(blocks=[block])
    torch.save(
        {
            **shared,
            "adapter_type": "wan-block-residual-bias-v1",
            "widths": {0: 2},
            "state_dict": {"biases.0": torch.ones(2)},
        },
        tmp_path / "residual_biases.pt",
    )
    assert torch.equal(_read_biases(tmp_path, model)[0], torch.ones(2))
    manifest["active_interval"] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="active_interval"):
        _read_biases(tmp_path, model)


@pytest.mark.filterwarnings("ignore:.*torch.distributed is disabled.*:UserWarning")
@pytest.mark.filterwarnings("ignore:TypedStorage is deprecated.*:UserWarning")
def test_fastgen_distributed_checkpoint_key_and_shape_validation(tmp_path):
    import torch.distributed.checkpoint as dcp

    folder = tmp_path / "0001000.net_model"
    data = {
        "transformer.weight": torch.tensor([[1.0, 2.0, 3.0]]),
        "transformer.bias": torch.tensor([-1.0]),
    }
    dcp.save(data, checkpoint_id=folder, no_dist=True)
    archive = tmp_path / "0001000.net_model.zip"
    with ZipFile(archive, "w") as bundle:
        for path in folder.iterdir():
            bundle.write(path, path.relative_to(tmp_path))
    model = nn.Linear(3, 1)
    assert _load_student(model, archive)["missing_keys"] == []
    assert torch.equal(model.weight, data["transformer.weight"])
    assert torch.equal(model.bias, data["transformer.bias"])
    with pytest.raises(ValueError, match="wrong_shape"):
        _load_student(nn.Linear(1, 3), archive)
    with pytest.raises(ValueError, match="transformer.bias"):
        _load_student(nn.Linear(3, 1, bias=False), archive)


def test_unipc_reset_restarts_at_current_sigma_without_old_corrector(fake):
    diffusers = pytest.importorskip("diffusers")
    net, state = fake
    net.scheduler = diffusers.UniPCMultistepScheduler(
        use_flow_sigmas=True, prediction_type="flow_prediction", flow_shift=5
    )
    net.scheduler.set_timesteps(50)
    net.sigmas, net.timesteps = schedule({}, "T")
    state.update(sigmas=net.sigmas, timesteps=net.timesteps)
    x = torch.ones(1, 2, 2, 2)
    velocity = torch.full_like(x, 0.1)
    for i in range(5):
        x = net.step(x, velocity, i, state)
    changed = x + 2
    stale = net.step(changed, velocity, 5, deepcopy(state))
    state["history"].clear()
    restarted = net.step(changed, velocity, 5, state)
    assert state["history"]["_step_index"] == 6
    assert state["history"]["this_order"] == 1
    torch.testing.assert_close(restarted, changed + (net.sigmas[6] - net.sigmas[5]) * velocity)
    assert (restarted - stale).abs().mean() > 1.9
