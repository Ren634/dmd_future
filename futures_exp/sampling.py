"""Flow sampling with full multistep history, independent of the Wan weights."""

import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .design import checksum
from .storage import log_event


def gaussian(shape, seed, device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(device)


def renoise(x, velocity, sigma, strength, epsilon):
    if not 0 <= strength <= 1 or not 0 <= sigma <= 1:
        raise ValueError("invalid sigma or re-noising strength")
    if strength == 0:
        return x
    clean = x - sigma * velocity
    noise = x + (1 - sigma) * velocity
    return (1 - sigma) * clean + sigma * (math.sqrt(1 - strength**2) * noise + strength * epsilon)


def sample(model, task, prompt, initial, root, grid, features):
    """Return the final latent and actual NFE, including any lost-prefix recovery.

    Persist at the *entrance* to a step. torch.load makes a private copy for
    each branch, including the corrector history. Never use a global RNG.
    """
    start = task["step"]
    role = task["role"]
    parent = task["parent_seed"]
    device = model.device
    cache = root / "states" / str(parent)
    steps = {p["step"] for p in grid}
    nfe = 0
    x = initial
    state = None
    first = 0
    if start:
        # A checksum failure cannot invalidate the already measured parent video.
        for index in sorted((i for i in steps if i <= start), reverse=True):
            path = cache / f"{index}.pt"
            if not path.exists():
                continue
            try:
                if checksum(path) != path.with_suffix(".sha256").read_text():
                    raise ValueError("corrupt checkpoint")
                snapshot = torch.load(path, weights_only=True, map_location=device)
                if snapshot["parent"] != parent or snapshot["step"] != index:
                    raise ValueError("wrong checkpoint identity")
                x, state, first = snapshot["x"], snapshot["state"], index
                break
            except (OSError, ValueError, KeyError, RuntimeError, EOFError):
                path.rename(root / "quarantine" / f"{parent}-{index}-{time.time_ns()}.pt")
                log_event(root, id=task["id"], status="checkpoint_quarantined", step=index)
    if state is None:
        state = model.start(prompt)
    for i in range(first, len(model.timesteps)):
        if task["method"] == "T" and (role == "ordinary" or first < i <= start) and i in steps:
            cache.mkdir(exist_ok=True)
            path = cache / f"{i}.pt"
            temp = path.with_suffix(".partial")
            torch.save({"x": x, "state": state, "step": i, "parent": parent}, temp)
            os.replace(temp, path)
            path.with_suffix(".sha256").write_text(checksum(path))
        if i == start and task.get("reset_history"):
            # Keep the schedule, location and text. UniPC initializes at this
            # timestep without correcting the new sample from the old path.
            state["history"].clear()
        if i == start and role == "branch":
            velocity, _ = model.predict(x, i, state)
            nfe += model.metadata["nfe_per_step"]
            eps = gaussian(model.shape, task["branch_seed"], device)
            x = renoise(x, velocity, model.sigmas[i], task["strength"], eps)
        velocity, pooled = model.predict(x, i, state)
        nfe += model.metadata["nfe_per_step"]
        if role == "ordinary" and task["method"] == "T" and i in steps:
            clean = x - model.sigmas[i] * velocity
            spatial = torch.nn.functional.adaptive_avg_pool3d(clean[None], (4, 2, 2))
            np.savez_compressed(
                Path(features) / f"free_{i}.npz", x0=spatial.flatten().cpu().numpy(), **pooled
            )
        x = model.step(x, velocity, i, state)
    if not torch.isfinite(x).all():
        raise ValueError("non-finite final latent")
    return x, nfe
