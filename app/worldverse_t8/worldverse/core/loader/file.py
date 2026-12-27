# Modified by T8, 2026-12-27, for local WorldVerse Studio and ComfyUI inference. See NOTICE.
from safetensors import safe_open
import torch


def load_state_dict(file_path, torch_dtype=None, device="cpu", *, mmap=True):
    if isinstance(file_path, list):
        state_dict = {}
        for item in file_path:
            state_dict.update(load_state_dict(item, torch_dtype, device,mmap=mmap))
        return state_dict
    if str(file_path).endswith(".safetensors"):
        return load_state_dict_from_safetensors(str(file_path), torch_dtype=torch_dtype, device=device, mmap=mmap)
    return load_state_dict_from_bin(str(file_path), torch_dtype=torch_dtype, device=device,mmap=mmap)


def load_state_dict_from_safetensors(file_path, torch_dtype=None, device="cpu", *, mmap=True):
    state_dict = {}
    with safe_open(file_path, framework="pt", device=str(device)) as f:
        if not mmap and str(device) == "cpu":
            from pathlib import Path
            from ....tensor_io import source_tensors

            items = source_tensors(Path(file_path), f, sequential=True)
        else:
            items = ((k, f.get_tensor(k)) for k in f.keys())
        for k, tensor in items:
            if torch_dtype is not None:
                tensor = tensor.to(torch_dtype)
            state_dict[k] = tensor
    return state_dict


def load_state_dict_from_bin(file_path, torch_dtype=None, device="cpu", *,mmap=True):
    # T8: prefer lazy memory mapping for the 11 GB CPU T5 checkpoint.
    try:
        state_dict = torch.load(file_path, map_location=device, weights_only=True, mmap=mmap)
    except RuntimeError as error:
        if "mmap" not in str(error).lower():
            raise
        state_dict = torch.load(file_path, map_location=device, weights_only=True)
    if len(state_dict) == 1:
        for wrapper in ("state_dict", "module", "model_state"):
            if wrapper in state_dict:
                state_dict = state_dict[wrapper]
                break
    if torch_dtype is not None:
        for k in state_dict:
            if isinstance(state_dict[k], torch.Tensor):
                state_dict[k] = state_dict[k].to(torch_dtype)
    return state_dict
