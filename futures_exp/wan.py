"""Local, frozen Wan2.1 T2V inference. See WAN.md for pinned upstream sources.

The sampler owns the random stream. A checkpoint contains no Python model
objects and can be loaded with torch.load(weights_only=True).
"""

import json
import math
from copy import copy
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch

from .design import checksum

STUDENT_GRID = (0.999, 0.937, 0.833, 0.624, 0.0)
TEACHER = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
DFD_REVISION = "de6416cac1e06562d29aaf96a13bb0ab99099cdf"
RESEED_REVISION = "eed9a03bd85a0af8a7dc36e8da5b48d2a31f58ca"

# Hugging Face LFS SHA-256 values and digests of the small JSON files.
_TEACHER_FILES = {
    "scheduler/scheduler_config.json": "3fed2abbd9bbc301a74db01947198057ec5049808910dccab320925bf27bea6e",
    "text_encoder/config.json": "4087b6192155a4643f6d29fd326c4610103130674011ef4d0a53f8bce5de967d",
    "text_encoder/model-00001-of-00005.safetensors": "c0ef3a140898e228a3520c9adec60743d2e8e5b3d229651bb37f1a3921919f99",
    "text_encoder/model-00002-of-00005.safetensors": "481c7b2b39771c44df6dd8d13ee12ed072d731b4a650bd092885d4d52db229ad",
    "text_encoder/model-00003-of-00005.safetensors": "f93148bcc04052a169e1e49bfcf6125df6cf9bf243cb9c627da75266cf8e35c3",
    "text_encoder/model-00004-of-00005.safetensors": "a451792c739c05bca4606190cc2dd16731411bac03b4cf6aacc5767321f857c9",
    "text_encoder/model-00005-of-00005.safetensors": "7e76e18d224531b8197a46231cb53daf7f2f6ca707130252becf933026ac4eea",
    "text_encoder/model.safetensors.index.json": "8af791f24a6447aa30c95786f40adf23d3c9df97470d2f36159c8f1113f120b4",
    "tokenizer/special_tokens_map.json": "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270",
    "tokenizer/spiece.model": "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458",
    "tokenizer/tokenizer.json": "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef",
    "tokenizer/tokenizer_config.json": "1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd",
    "transformer/config.json": "0b093fa072e9ff28763febe9b964ee582f566733a6d6709deb9dfba1bde16b81",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": "6d011927dbd2cc8afe53d57abab04a8fd86f615d83324770d985fb058ece3a24",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": "b92ec2309b1f239af6f746431815a881afcc938abb26a4f08d9a2fd6c892f872",
    "transformer/diffusion_pytorch_model.safetensors.index.json": "dcbcf3497134a3f50557ff069dd7d2c84b5c4d8c5932472f6bdb780fb4016589",
    "vae/config.json": "f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527",
    "vae/diffusion_pytorch_model.safetensors": "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793",
}
_STUDENT_FILES = {
    "0001000.net_model.zip": "3e3a9adc5cbb02debf5cd6fc86934663b5d328bdda08a77c371385509d073694",
    "0001000.pth": "afc6ebb9cef81455e017954fe2b4bfb1db5426da207c58d40aaed54b7219ea24",
}
_ADAPTER_FILES = {
    "manifest.json": "e6075a110c5c12d21eb7cad200df6aa12cde76242996ea9990760c4d9c0284bc",
    "residual_biases.pt": "1f3ba005c6a473d567a7bd7235a2f11b441e9e7d82451c359b1e36072d52a1a7",
}


def schedule(config: dict, method: str) -> tuple[list[float], list[float]]:
    """Plan the exact UniPC flow grid or the already shifted DMD2 boundaries."""
    if method in {"T4", "S", "S+R"}:
        return list(STUDENT_GRID), [1000 * s for s in STUDENT_GRID[:-1]]
    if method != "T":
        raise ValueError(f"Unknown method {method}")
    models = config.get("models", {})
    n = models.get("teacher_steps", 50)
    shift = float(models.get("shift", 5))
    if not isinstance(n, int) or n < 1 or not (0 < shift < math.inf):
        raise ValueError("Invalid number of teacher steps or flow shift")
    # UniPC 0.35.1 truncates 1000*sigma in float64 before storing FP32 sigmas.
    base = 1 - np.linspace(1, 1 / 1000, n + 1)
    grid = (shift * base / (1 + (shift - 1) * base))[::-1]
    times = (1000 * grid[:-1]).astype(np.int64)
    if np.any(np.diff(times) >= 0) or times[-1] == 0:
        raise ValueError("Teacher grid has duplicate timesteps or a zero evaluation")
    return grid.astype(np.float32).tolist(), times.tolist()


@lru_cache(maxsize=128)
def _verify_file(path, expected, size, modified_ns):
    # Size and modification time invalidate the cache across backend loads.
    if checksum(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. See WAN.md for the pinned revision.")


def _verify(directory, hashes):
    for name, expected in hashes.items():
        path = directory / name
        info = path.stat()
        _verify_file(path.resolve(), expected, info.st_size, info.st_mtime_ns)


def _load_student(transformer, archive):
    """Read only the sharded network from the verified FastGen DCP archive."""
    import torch.distributed.checkpoint as dcp

    # DCP needs random access to its files. Never trust a stale unpacked directory.
    with TemporaryDirectory(prefix="dmd2-") as scratch, ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.filename.endswith((".metadata", ".distcp")):
                bundle.extract(member, scratch)
        metadata = list(Path(scratch).rglob(".metadata"))
        if len(metadata) != 1:
            raise ValueError("Expected one FastGen DCP metadata file")
        reader = dcp.FileSystemReader(metadata[0].parent)
        found = reader.read_metadata().state_dict_metadata
        expected = {"transformer." + key: value for key, value in transformer.state_dict().items()}
        missing = sorted(expected.keys() - found.keys())
        extra = sorted(found.keys() - expected.keys())
        wrong_shape = {
            key: [list(value.shape), list(found[key].size)]
            for key, value in expected.items()
            if key in found and tuple(value.shape) != tuple(found[key].size)
        }
        if missing or extra or wrong_shape:
            raise ValueError(f"DMD2 checkpoint mismatch: {missing=}, {extra=}, {wrong_shape=}")
        # The tensors share storage with the live module. Load on CPU, on a single rank.
        dcp.load(state_dict=expected, storage_reader=reader, no_dist=True)
        return {"missing_keys": missing, "unexpected_keys": extra, "mismatched_keys": wrong_shape}


def _read_biases(directory, transformer):
    """Require agreement between the video checkpoint, manifest and network."""
    manifest = json.loads((directory / "manifest.json").read_text())
    payload = torch.load(directory / "residual_biases.pt", map_location="cpu", weights_only=True)
    if (
        manifest["teacher"] != TEACHER
        or manifest["seed"] != 42
        or manifest["student_guidance_scale"] is not None
        or not manifest["student_checkpoint"].endswith("dmd2_t2v_vipe/0001000")
        or payload["adapter_type"] != "wan-block-residual-bias-v1"
    ):
        raise ValueError("Expected the Wan2.1 DMD2 video adapter")
    for key, value in {
        "step": 300,
        "student_ckpt_iter": 1000,
        "student_checkpoint": manifest["student_checkpoint"],
        "active_interval": 0,
        "t_list": list(STUDENT_GRID),
        "blocks": list(range(len(transformer.blocks))),
        "shift": 5,
        "micro_steps": 13,
        "teacher_guidance_scale": 5,
    }.items():
        if manifest[key] != value or payload[key] != value:
            raise ValueError(f"ReSeed mismatch for {key}")
    weights = payload["state_dict"]
    if weights.keys() != {f"biases.{i}" for i in manifest["blocks"]}:
        raise ValueError("Unexpected or missing ReSeed bias keys")
    biases = {}
    for i, block in enumerate(transformer.blocks):
        width = block.attn1.to_out[0].out_features
        bias = weights[f"biases.{i}"]
        if (
            payload["widths"][i] != width
            or bias.shape != (width,)
            or not torch.isfinite(bias).all()
        ):
            raise ValueError(f"Invalid residual bias for block {i}")
        biases[i] = bias
    if sum(b.numel() for b in biases.values()) != manifest["num_parameters"]:
        raise ValueError("ReSeed parameter count mismatch")
    return biases


class Wan:
    """One frozen method. A fresh independent state is returned for each prompt."""

    transformer: Any
    text_encoder: Any
    vae: Any

    def __init__(self, config: dict, method: str):
        self.method = method
        self.sigmas, self.timesteps = schedule(config, method)
        self.initial_scale = self.timesteps[0] / 1000
        models = config.get("models", {})
        self.cfg = float(models.get("cfg", 5)) if method in ("T", "T4") else 1.0
        self.layers = set(config.get("features", {}).get("layers", []))
        self.steps = set(config.get("features", {}).get("steps", []))
        frames, height, width = (config[k] for k in ("frames", "height", "width"))
        if min(frames, height, width) < 1 or (frames - 1) % 4 or height % 16 or width % 16:
            raise ValueError("Wan needs 4n+1 frames and spatial dimensions divisible by 16")
        self.shape = (16, 1 + (frames - 1) // 4, height // 8, width // 8)
        self.device = torch.device(config.get("device", "cuda"))
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Wan requires a CUDA GPU. See WAN.md.")
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("Native BF16 support is required for Wan")
        teacher = Path(models.get("teacher", "weights/Wan2.1-T2V-1.3B-Diffusers"))
        student = Path(models.get("student", "weights/dmd2_t2v_vipe/0001000"))
        adapter = Path(models.get("adapter", "weights/adapters/wan21/seed_42/checkpoint-300"))
        self.negative = None
        provenance: dict[str, dict] = {}
        if self.cfg != 1:
            path = Path(models.get("negative_prompt", "weights/negative_prompt.txt"))
            sha256 = "4611c91c2631d662a2071176b5ac523b2d32433f58462d5b1b161656eb2297aa"
            _verify(path.parent, {path.name: sha256})
            self.negative = path.read_text().strip()
            provenance["negative_prompt"] = {"revision": DFD_REVISION, "sha256": sha256}
        if method in ("S", "S+R"):
            if student.parts[-2:] != ("dmd2_t2v_vipe", "0001000"):
                raise ValueError("Provide the DMD2 prefix ending in dmd2_t2v_vipe/0001000")
            _verify(student.parent, _STUDENT_FILES)
            provenance["student"] = {
                "source": "csusupergear/wan_t2v_checkpoints_release",
                "revision": "f76f075036542e9e56cdd7c9622c3360aa0f4fcd",
                "license": "not specified on model card",
                "sha256": _STUDENT_FILES,
            }
        if method == "S+R":
            _verify(adapter, _ADAPTER_FILES)
            provenance["adapter"] = {
                "source": "Wenwu2000/ReSeed",
                "revision": "d4de1ecb2197837f7e09421f460b9bbec2f370e4",
                "license": "upstream-model-licenses-apply",
                "sha256": _ADAPTER_FILES,
                "training_seed": 42,
                "checkpoint": 300,
                "active_interval": 0,
            }
        _verify(teacher, _TEACHER_FILES)
        provenance["teacher"] = {
            "source": TEACHER,
            "revision": "0fad780a534b6463e45facd96134c9f345acfa5b",
            "license": "Apache-2.0",
            "sha256": _TEACHER_FILES,
        }
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.scheduler = None
        if method == "T":
            self.scheduler = UniPCMultistepScheduler.from_pretrained(
                teacher / "scheduler",
                local_files_only=True,
                flow_shift=float(models.get("shift", 5)),
            )
            self.scheduler.set_timesteps(len(self.timesteps), device=self.device)
            if (
                self.scheduler.config.prediction_type != "flow_prediction"
                or not self.scheduler.config.use_flow_sigmas
                or self.scheduler.sigmas.tolist() != self.sigmas
                or self.scheduler.timesteps.tolist() != self.timesteps
            ):
                raise ValueError(
                    "UniPC prediction type or actual time grid disagrees with protocol"
                )

        self.tokenizer = AutoTokenizer.from_pretrained(teacher / "tokenizer", local_files_only=True)
        loading = {}
        for name, cls, dtype in [
            ("text_encoder", UMT5EncoderModel, torch.bfloat16),
            ("vae", AutoencoderKLWan, torch.float32),
            ("transformer", WanTransformer3DModel, torch.bfloat16),
        ]:
            model, info = cls.from_pretrained(
                teacher / name,
                torch_dtype=dtype,
                local_files_only=True,
                use_safetensors=True,
                output_loading_info=True,
            )
            if any(
                info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise ValueError(f"Cannot use incomplete {name}: {info}")
            loading[name] = info
            if name == "transformer" and method in ("S", "S+R"):
                loading["student"] = _load_student(model, student.with_suffix(".net_model.zip"))
            setattr(self, name, model.eval().requires_grad_(False).to(self.device))
        if not self.layers.issubset(range(len(self.transformer.blocks))):
            raise ValueError(f"Invalid Wan feature layers {self.layers}")
        self.biases = _read_biases(adapter, self.transformer) if method == "S+R" else {}
        self.mean = torch.tensor(self.vae.config.latents_mean, device=self.device)[
            :, None, None, None
        ]
        self.std = torch.tensor(self.vae.config.latents_std, device=self.device)[
            :, None, None, None
        ]
        self.metadata = {
            "method": method,
            "solver": "UniPC" if self.scheduler else "Euler",
            "cfg": self.cfg if self.cfg != 1 else None,
            "nfe_per_step": 2 if self.cfg != 1 else 1,
            "shift": float(models.get("shift", 5)) if self.scheduler else None,
            "prediction_type": "flow_prediction",
            "initial_scale": self.initial_scale,
            "shape": list(self.shape),
            "timesteps": self.timesteps,
            "sigmas": self.sigmas,
            "transformer_dtype": "bfloat16",
            "vae_dtype": "float32",
            "latent_dtype": "float32",
            "transformer_shapes": {
                k: list(v.shape) for k, v in self.transformer.state_dict().items()
            },
            "adapter_shapes": {str(k): list(v.shape) for k, v in self.biases.items()},
            "provenance": provenance,
            "load_info": loading,
            "reference_code": {"DFD": DFD_REVISION, "ReSeed": RESEED_REVISION},
        }

    @torch.no_grad()
    def start(self, prompt: str):
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean

        texts = [prompt] if self.negative is None else [prompt, self.negative]
        tokens = self.tokenizer(
            [prompt_clean(text) for text in texts],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        mask = tokens.attention_mask
        encoded = self.text_encoder(tokens.input_ids, attention_mask=mask).last_hidden_state
        return {
            "text": encoded.to(torch.bfloat16).masked_fill(~mask.bool().unsqueeze(-1), 0),
            "index": 0,
            "history": {},
            "sigmas": self.sigmas.copy(),
            "timesteps": self.timesteps.copy(),
        }

    @torch.no_grad()
    def _forward(self, x, timestep, state, layers, biases):
        features = {}
        handles = []

        def capture(block, args, output, *, layer):
            if layer in biases:
                output = output + biases[layer].to(output)
            if layer in layers:
                features[f"block_{layer}"] = (
                    output.mean(dim=1, dtype=torch.float32)[0].cpu().numpy()
                )
            return output

        hidden = x.unsqueeze(0).to(torch.bfloat16)
        t = torch.tensor([timestep], device=self.device, dtype=torch.float32)
        try:
            for i in layers | biases.keys():
                handles.append(
                    self.transformer.blocks[i].register_forward_hook(partial(capture, layer=i))
                )
            prediction = self.transformer(
                hidden_states=hidden,
                timestep=t,
                encoder_hidden_states=state["text"][:1],
                return_dict=False,
            )[0].float()
        finally:
            for handle in handles:
                handle.remove()
        if self.cfg != 1:
            negative = self.transformer(
                hidden_states=hidden,
                timestep=t,
                encoder_hidden_states=state["text"][1:],
                return_dict=False,
            )[0].float()
            prediction = negative + self.cfg * (prediction - negative)
        return prediction[0], features

    def predict(self, x, index, state):
        if index != state["index"]:
            raise ValueError("Prediction index differs from saved next step")
        layers = self.layers if index in self.steps else set()
        biases = self.biases if self.method == "S+R" and index == 0 else {}
        return self._forward(x, self.timesteps[index], state, layers, biases)

    def at_sigma(self, x, sigma, state, *, capture=True):
        """Probe identical latent states and exact times independently of solver progress."""
        if not 0 <= sigma <= 1:
            raise ValueError("Sigma must be in [0,1]")
        if self.method in ("S", "S+R") and not any(
            math.isclose(float(sigma), s, abs_tol=1e-7) for s in STUDENT_GRID[:-1]
        ):
            raise ValueError("Student probes must use a trained DMD2 evaluation time")
        biases = self.biases if math.isclose(sigma, STUDENT_GRID[0], abs_tol=1e-7) else {}
        return self._forward(x, sigma * 1000, state, self.layers if capture else set(), biases)

    @torch.no_grad()
    def step(self, x, velocity, index, state):
        if (
            index != state["index"]
            or state["sigmas"] != self.sigmas
            or state["timesteps"] != self.timesteps
        ):
            raise ValueError("Cannot resume with an incompatible schedule or index")
        if self.scheduler is None:
            result = x + (self.sigmas[index + 1] - self.sigmas[index]) * velocity
        else:
            # Keep one immutable scheduler template. Restore branch-local corrector history.
            solver = copy(self.scheduler)
            solver.model_outputs = self.scheduler.model_outputs.copy()
            solver.timestep_list = self.scheduler.timestep_list.copy()
            for key, value in state["history"].items():
                setattr(solver, key, value)
            result = solver.step(
                velocity[None], solver.timesteps[index], x[None], return_dict=False
            )[0][0]
            state["history"] = {
                name: getattr(solver, name)
                for name in (
                    "model_outputs",
                    "timestep_list",
                    "last_sample",
                    "lower_order_nums",
                    "_step_index",
                    "this_order",
                )
            }
        state["index"] += 1
        return result.float()

    @torch.no_grad()
    def encode(self, frames):
        """Deterministic posterior mode for shared reference-video probes."""
        rgb = torch.as_tensor(frames, device=self.device).permute(3, 0, 1, 2).float()
        latent = self.vae.encode((rgb / 127.5 - 1)[None]).latent_dist.mode()[0]
        return (latent - self.mean) / self.std

    @torch.no_grad()
    def decode(self, x):
        video = self.vae.decode((x * self.std + self.mean)[None], return_dict=False)[0][0]
        rgb = (video.clamp(-1, 1) + 1).mul(127.5).round().byte()
        return rgb.permute(1, 2, 3, 0).contiguous().cpu().numpy()
