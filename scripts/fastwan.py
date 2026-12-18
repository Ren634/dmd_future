"""Paired Wan2.2 TI2V-5B and FastWan FullAttn text-to-video pilot."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import yaml

from futures_exp.design import checksum, digest
from futures_exp.measurement import measure
from futures_exp.runner import save_video
from futures_exp.storage import locked, write_json


def dmd_sigmas(steps):
    """Nearest training sigmas from FastVideo's dense CUDA WanDMDPipeline."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    # Independent of the inference scheduler. The three model inputs are raw times.
    table = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=8.0)
    indices = (table.timesteps[:, None] - torch.tensor(steps)).abs().argmin(dim=0)
    return table.sigmas[indices].tolist()


def sample_student(transformer, prompt, initial, generator, steps, sigmas):
    """DMD with fresh BTCHW noise after each nonterminal clean prediction."""
    latents = initial
    for i, (t, sigma) in enumerate(zip(steps, sigmas, strict=True)):
        prediction = transformer(
            hidden_states=latents.to(transformer.dtype),
            timestep=torch.tensor([t], device=latents.device),
            encoder_hidden_states=prompt.to(transformer.dtype),
            return_dict=False,
        )[0]
        clean = (latents.double() - sigma * prediction.double()).to(prediction.dtype)
        if i + 1 == len(steps):
            return clean
        noise = (
            torch.randn(clean.transpose(1, 2).shape, dtype=clean.dtype, generator=generator)
            .transpose(1, 2)
            .to(clean.device)
        )
        s = sigmas[i + 1]
        latents = ((1 - s) * clean.float() + s * noise.float()).to(clean.dtype)
    raise ValueError("DMD requires at least one evaluation")


def load_pipeline(role, weights, config):
    from diffusers import (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
    )
    from transformers import T5TokenizerFast, UMT5EncoderModel

    root = Path("weights")
    base = root / weights["T"]["repository"].split("/")[1]
    model = root / weights[role]["repository"].split("/")[1]
    for group, source in weights.items():
        for name, sha in source["sha256"].items():
            if group != role and (group == "S" or name.startswith("transformer/")):
                continue
            path = root / source["repository"].split("/")[1] / name
            if checksum(path) != sha:
                raise ValueError(f"Weight or config hash mismatch at {path}")
    negative = root / "negative_prompt.txt"
    if checksum(negative) != config["negative_sha256"]:
        raise ValueError("Unexpected negative prompt")
    info = {}
    tokenizer = T5TokenizerFast.from_pretrained(base / "tokenizer", local_files_only=True)
    encoder, info["encoder"] = UMT5EncoderModel.from_pretrained(
        base / "text_encoder",
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    scheduler = UniPCMultistepScheduler.from_pretrained(base / "scheduler", local_files_only=True)
    vae, info["vae"] = AutoencoderKLWan.from_pretrained(
        base / "vae", torch_dtype=torch.float32, output_loading_info=True, local_files_only=True
    )
    pipe = WanPipeline(tokenizer, encoder.to("cuda"), vae, scheduler, expand_timesteps=True)
    prompt, neg = pipe.encode_prompt(
        config["prompt"],
        negative_prompt=negative.read_text().strip(),
        do_classifier_free_guidance=role == "T",
        max_sequence_length=512,
        device=torch.device("cuda"),
    )
    pipe.text_encoder = None
    del encoder
    torch.cuda.empty_cache()
    transformer, info["transformer"] = WanTransformer3DModel.from_pretrained(
        model / "transformer",
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
        local_files_only=True,
    )
    for part, loading in info.items():
        if any(
            loading.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError(f"Incompatible {part} checkpoint: {loading}")
    pipe.transformer = transformer.to("cuda")
    pipe.vae.to("cuda")
    return pipe, prompt, neg, info


def denoise(pipe, role, seed, config, prompt, negative):
    shape = (
        1,
        (config["frames"] - 1) // pipe.vae_scale_factor_temporal + 1,
        pipe.vae.config.z_dim,
        config["height"] // pipe.vae_scale_factor_spatial,
        config["width"] // pipe.vae_scale_factor_spatial,
    )
    generator = torch.Generator().manual_seed(seed)
    initial = torch.randn(shape, generator=generator).transpose(1, 2).contiguous()
    noise_hash = hashlib.sha256(initial.numpy().tobytes()).hexdigest()
    initial = initial.to("cuda")
    snapshots = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if role == "T":
        scheduler = pipe.scheduler
        scheduler.set_timesteps(config["teacher_steps"])
        steps = scheduler.timesteps.tolist()
        sigmas = scheduler.sigmas.tolist()
        progress = 1 - scheduler.sigmas[:-1] / scheduler.sigmas[0]
        capture = {int((progress - u).abs().argmin()) for u in (0.243, 0.65)}

        def observe(pipeline, i, t, kwargs):
            if i in capture:
                # UniPC stores the flow-converted x0 prediction from the current evaluation.
                snapshots[str(i)] = pipeline.scheduler.model_outputs[-1].detach().cpu().clone()
            return kwargs

        result = pipe(
            prompt_embeds=prompt,
            negative_prompt_embeds=negative,
            height=config["height"],
            width=config["width"],
            num_frames=config["frames"],
            latents=initial,
            guidance_scale=config["guidance"],
            num_inference_steps=config["teacher_steps"],
            output_type="latent",
            callback_on_step_end=observe,
        ).frames
    else:
        steps = config["student_steps"]
        sigmas = dmd_sigmas(steps)
        result = sample_student(pipe.transformer, prompt, initial, generator, steps, sigmas)
        sigmas.append(0.0)
    torch.cuda.synchronize()
    meta = {
        "role": role,
        "seed": seed,
        "initial_sha256": noise_hash,
        "shape": list(initial.shape),
        "timesteps": steps,
        "sigmas": sigmas,
        "nfe": len(steps) * (2 if role == "T" else 1),
        "denoise_s": time.perf_counter() - started,
        "gpu": torch.cuda.get_device_name(),
        "denoise_peak_bytes": torch.cuda.max_memory_allocated(),
        "snapshots": {i: 1 - sigmas[int(i)] / sigmas[0] for i in snapshots},
    }
    return {"meta": meta, "final": result.cpu(), "snapshots": snapshots}


def decode(vae, latent, config):
    z = latent.to(device="cuda", dtype=vae.dtype)
    mean = z.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    scale = z.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    video = vae.decode(z / (1.0 / scale) + mean, return_dict=False)[0]
    expected = (1, 3, config["frames"], config["height"], config["width"])
    if tuple(video.shape) != expected or not torch.isfinite(video).all():
        raise ValueError(f"Invalid decoded video, expected {expected}")
    frames = ((video[0].clamp(-1, 1) + 1) * 127.5).round().byte()
    return frames.permute(1, 2, 3, 0).contiguous().cpu().numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["T", "S"])
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/fastwan-pilot"))
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/fastwan.yaml").read_text())
    weights = json.loads(Path("configs/fastwan-weights.json").read_text())
    if not set(args.seeds) <= set(config["seeds"]):
        parser.error("seed outside protocol")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    sources = {
        p: checksum(Path(p))
        for p in ("scripts/fastwan.py", "futures_exp/measurement.py", "uv.lock")
    }
    manifest = {
        "config": config,
        "weights": weights,
        "sources": sources,
        "torch": str(torch.__version__),
    }
    key = digest(manifest)
    with locked(root / ".lock"):
        path = root / "manifest.json"
        if path.exists() and digest(json.loads(path.read_text())) != key:
            raise ValueError("Different protocol, code or weights. Use another directory.")
        write_json(path, manifest)
        (root / "protocol.md").write_text(config["protocol"])
    pipe, prompt, neg, info = load_pipeline(args.role, weights, config)
    for seed in args.seeds:
        name = f"{args.role}-{seed}"
        with locked(root / f".{name}.lock"):
            video = root / f"{name}.mp4"
            record = root / f"{name}.json"
            checkpoint = root / f"{name}.pt"
            if record.exists():
                saved = json.loads(record.read_text())
                if saved["run"] != key or checksum(video) != saved["video_sha256"]:
                    raise ValueError("Modified record or video")
                continue
            if not checkpoint.exists():
                sample = denoise(pipe, args.role, seed, config, prompt, neg)
                sample["meta"]["run"] = key
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(sample, tmp)
                tmp.replace(checkpoint)
            sample = torch.load(checkpoint, weights_only=True, map_location="cpu")
            meta = sample["meta"]
            if (meta["run"], meta["role"], meta["seed"]) != (key, args.role, seed):
                raise ValueError("Checkpoint does not match task")
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            rgb = decode(pipe.vae, sample["final"], config)
            meta.update(
                decode_s=time.perf_counter() - start,
                decode_peak_bytes=torch.cuda.max_memory_allocated(),
            )
            rows, diagnostics = measure(
                rgb, config["fps"], config["condition"], settings=config["measurement"]
            )
            save_video(video, rgb, config["fps"])
            write_json(
                record,
                dict(
                    **meta,
                    loading=info,
                    rows=rows,
                    diagnostics=diagnostics,
                    video_sha256=checksum(video),
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                ),
            )
            print(
                name, meta["denoise_s"], meta["decode_s"], diagnostics["track_window"], flush=True
            )
            del rgb, sample


if __name__ == "__main__":
    main()
