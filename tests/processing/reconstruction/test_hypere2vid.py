from pathlib import Path

import numpy as np
import torch

from evlib.processing.reconstruction import HyperE2Vid
from evlib.processing.reconstruction.hypere2vid import HyperE2VIDNet
from evlib.utils import basics as basic_utils


def test_build_hypere2vid_shape(tmp_path: Path) -> None:
    num_events = 500
    height, width = 20, 42  # not divisible by 8, so the input is padded
    # Use untrained weights, to avoid downloading the pretrained model.
    model_path = str(tmp_path / "hypere2vid.pth")
    torch.save(HyperE2VIDNet().state_dict(), model_path)
    reconstructor = HyperE2Vid((height, width), use_gpu=False, model_path=model_path)
    for _ in range(2):
        events = basic_utils.generate_events(num_events, height, width, 0.1, 0.24)
        image = reconstructor(events)
        assert image.shape == (height, width)
        assert image.dtype == np.uint8

    reconstructor.reset()
    image = reconstructor(np.zeros((0, 4)))  # no events
    assert image.shape == (height, width)
