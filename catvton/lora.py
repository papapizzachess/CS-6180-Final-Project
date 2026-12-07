"""LoRA adapters on CatVTON's self-attention layers, shared by train_spike.py (training) and infer_lora.py
(inference), so both build exactly the same modules and parameter names. Needs only torch."""
import json
from pathlib import Path

import torch


class LoRALinear(torch.nn.Module):
    """y = base(x) + up(down(x)) * alpha / rank. The up-projection starts at zero."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_down = torch.nn.Linear(base.in_features, rank, bias=False)
        self.lora_up = torch.nn.Linear(rank, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.lora_down.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(self.lora_up.weight)
        self.to(base.weight.device, dtype=torch.float32)

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scale


def add_lora(unet, rank, alpha):
    """Wrap the q, k, v and output projections of every self-attention block (attn1)."""
    blocks = [m for n, m in unet.named_modules() if n.endswith("attn1") and hasattr(m, "to_q")]
    for attn in blocks:
        attn.to_q = LoRALinear(attn.to_q, rank, alpha)
        attn.to_k = LoRALinear(attn.to_k, rank, alpha)
        attn.to_v = LoRALinear(attn.to_v, rank, alpha)
        attn.to_out[0] = LoRALinear(attn.to_out[0], rank, alpha)
    return len(blocks)


def save_weights(unet, mode, path, meta):
    """Save the trained tensors (LoRA adapters, or the attn1 weights in self_attn mode) plus a JSON sidecar."""
    keep = "lora_" if mode == "lora" else "attn1"
    torch.save({k: v.detach().cpu() for k, v in unet.state_dict().items() if keep in k}, path)
    Path(path).with_suffix(".json").write_text(json.dumps({"mode": mode, **meta}, indent=2))


def load_weights(unet, path, alpha=None):
    """Load weights saved by save_weights into a CatVTON UNet. Returns a short description.

    LoRA files are detected by their 'lora_' keys; the rank comes from the tensor shapes and alpha from the
    JSON sidecar (or the alpha argument, or rank if neither is given). Every saved tensor must find a matching
    parameter, otherwise this raises.
    """
    state = torch.load(path, map_location="cpu")
    meta_path = Path(path).with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if any("lora_" in k for k in state):
        rank = next(v.shape[0] for k, v in state.items() if k.endswith("lora_down.weight"))
        alpha = alpha if alpha is not None else meta.get("alpha", rank)
        n_blocks = add_lora(unet, rank, alpha)
        desc = f"LoRA rank {rank}, alpha {alpha}, {n_blocks} self-attention blocks"
    else:
        desc = "self-attention weights"
    missing, unexpected = unet.load_state_dict(state, strict=False)
    if unexpected:
        raise SystemExit(f"{len(unexpected)} saved tensors do not match the model, e.g. {unexpected[:3]}")
    trained = [k for k in unet.state_dict() if ("lora_" in k if "LoRA" in desc else "attn1" in k)]
    not_loaded = [k for k in trained if k not in state]
    if not_loaded:
        raise SystemExit(f"{len(not_loaded)} trained parameters were not in {path}, e.g. {not_loaded[:3]}")
    return f"{desc}, {len(state)} tensors from {path}"
