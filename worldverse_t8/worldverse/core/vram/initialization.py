# Modified by T8, 2026-12-27, for local WorldVerse Studio and ComfyUI inference. See NOTICE.
from contextlib import contextmanager
import torch


@contextmanager
def skip_model_initialization(device=torch.device("meta")):
    # T8: use a thread-local device context. Do not patch global nn.Module in ComfyUI.
    with torch.device(device):
        yield
