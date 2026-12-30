"""Image reconstruction with HyperE2VID."""

from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...representation import VoxelGrid
from .e2vid_module.model.submodules import ConvLayer
from .e2vid_module.model.submodules import RecurrentConvLayer
from .e2vid_module.model.submodules import ResidualBlock
from .e2vid_module.model.submodules import UpsampleConvLayer
from .e2vid_module.utils.loading_utils import get_device


MODEL_URL = "https://github.com/ercanburak/HyperE2VID/releases/download/v1.0/hypere2vid.pth"

NUM_BINS = 5
NUM_ENCODERS = 3
BASE_NUM_CHANNELS = 32
NUM_RESIDUAL_BLOCKS = 2
KERNEL_SIZE = 5
NUM_ATOMS = 6
NUM_BASES = 6
CONTEXT_CHANNELS = 32

States = List[Optional[Tuple[torch.Tensor, torch.Tensor]]]


class ConvolutionalContextFusion(nn.Module):
    """Fuse the event tensor and the previous reconstruction into a context tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(NUM_BINS + 1, CONTEXT_CHANNELS, kernel_size=3, padding=1)

    def forward(self, event_tensor: torch.Tensor, prev_image: torch.Tensor) -> torch.Tensor:
        context = torch.cat((event_tensor, prev_image), dim=1)
        context = F.interpolate(context, scale_factor=0.25, mode="bilinear", align_corners=False)
        return self.conv(context)  # type: ignore


class DynamicAtomGeneration(nn.Module):
    """Generate per-pixel dynamic atoms from the context tensor.

    The network predicts coefficients for a set of multiscale Fourier-Bessel bases,
    and each atom is a linear combination of these bases.
    """

    def __init__(self) -> None:
        super().__init__()
        self.num_multiscale_bases = (KERNEL_SIZE // 2) * NUM_BASES
        # The values of the bases are read from the pretrained weights.
        self.bases: torch.Tensor
        self.register_buffer("bases", torch.zeros(self.num_multiscale_bases, KERNEL_SIZE**2))
        num_coefficients = NUM_ATOMS * self.num_multiscale_bases
        self.bases_net = nn.Sequential(
            nn.Conv2d(CONTEXT_CHANNELS, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.Tanh(),
            nn.Conv2d(64, num_coefficients, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_coefficients),
            nn.Tanh(),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        n, _, h, w = context.shape
        coefficients = self.bases_net(context).view(n, NUM_ATOMS, self.num_multiscale_bases, h, w)
        return torch.einsum("bmkhw,kl->bmlhw", coefficients, self.bases)


class DynamicConv(nn.Module):
    """Convolve the input with per-pixel kernels, which are composed from the dynamic atoms."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.compositional_coefficients = nn.Parameter(
            torch.zeros(out_channels, in_channels * NUM_ATOMS, 1, 1)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
        n, _, h, w = x.shape
        x = F.unfold(x, kernel_size=KERNEL_SIZE, padding=KERNEL_SIZE // 2)
        x = x.view(n, self.in_channels, KERNEL_SIZE**2, h, w)
        x = torch.einsum("bmlhw,bclhw->bcmhw", atoms, x)
        x = x.reshape(n, self.in_channels * NUM_ATOMS, h, w)
        return F.conv2d(x, self.compositional_coefficients, self.bias)


class DynamicUpsampleLayer(nn.Module):
    """Upsample the input and filter it with a context-guided dynamic convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.context_fusion = ConvolutionalContextFusion()
        self.dynamic_atom_generation = DynamicAtomGeneration()
        self.dynamic_conv = DynamicConv(in_channels, out_channels)

    def forward(
        self, x: torch.Tensor, event_tensor: torch.Tensor, prev_image: torch.Tensor
    ) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        atoms = self.dynamic_atom_generation(self.context_fusion(event_tensor, prev_image))
        return torch.relu(self.dynamic_conv(x, atoms))


class HyperE2VIDNet(nn.Module):
    """Recurrent U-Net of HyperE2VID, where the first decoder is a dynamic layer."""

    def __init__(self) -> None:
        super().__init__()
        channels = [BASE_NUM_CHANNELS * 2**i for i in range(NUM_ENCODERS + 1)]
        padding = KERNEL_SIZE // 2
        self.head = ConvLayer(NUM_BINS, channels[0], KERNEL_SIZE, padding=padding)
        self.encoders = nn.ModuleList(
            RecurrentConvLayer(c_in, c_out, KERNEL_SIZE, stride=2, padding=padding)
            for c_in, c_out in zip(channels[:-1], channels[1:])
        )
        self.resblocks = nn.ModuleList(
            ResidualBlock(channels[-1], channels[-1]) for _ in range(NUM_RESIDUAL_BLOCKS)
        )
        decoder_channels = list(zip(channels[:0:-1], channels[-2::-1]))
        self.decoders = nn.ModuleList([DynamicUpsampleLayer(*decoder_channels[0])])
        for c_in, c_out in decoder_channels[1:]:
            self.decoders.append(UpsampleConvLayer(c_in, c_out, KERNEL_SIZE, padding=padding))
        self.pred = ConvLayer(channels[0], 1, 1, activation=None)

    def forward(
        self, event_tensor: torch.Tensor, prev_image: torch.Tensor, prev_states: States
    ) -> Tuple[torch.Tensor, States]:
        """Reconstruct an image.

        Args:
            event_tensor: [N x NUM_BINS x H x W], where H and W are divisible by 2^NUM_ENCODERS.
            prev_image: [N x 1 x H x W] the previous reconstruction.
            prev_states: the previous ConvLSTM state of each encoder.

        Returns:
            The reconstructed image [N x 1 x H x W], and the new state of each encoder.
        """
        x = self.head(event_tensor)
        head = x

        blocks = []
        states: States = []
        for encoder, prev_state in zip(self.encoders, prev_states):
            x, state = encoder(x, prev_state)
            blocks.append(x)
            states.append(state)

        for resblock in self.resblocks:
            x = resblock(x)

        for decoder, block in zip(self.decoders, reversed(blocks)):
            if isinstance(decoder, DynamicUpsampleLayer):
                x = decoder(x + block, event_tensor, prev_image)
            else:
                x = decoder(x + block)

        return self.pred(x + head), states


class HyperE2Vid:
    """Integration of HyperE2VID image reconstruction.

    Based on https://github.com/ercanburak/HyperE2VID

    This wrapper allows you to instantiate the model and
    reconstruct images by using __call__.
    Note that you need to iteratively call this module with subsequent
    event batches for good reconstruction results.
    The number of events per batch can affect the reconstruction results.

    Args:
        image_shape: (height, width)
        use_gpu: if GPU should be used for image reconstruction
        model_path: file with the state dict of the model. If None, the pretrained weights
            are downloaded.
    """

    def __init__(
        self,
        image_shape: Tuple[int, int],
        use_gpu: bool = True,
        model_path: Optional[str] = None,
    ) -> None:
        assert image_shape[0] > 0
        assert image_shape[1] > 0
        self.image_shape = image_shape
        self.device = get_device(use_gpu)

        if model_path is None:
            state_dict = torch.hub.load_state_dict_from_url(MODEL_URL, map_location="cpu")
        else:
            state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        # The names in the weights of the HyperE2VID repository start with "unetrecurrent."
        state_dict = {name.replace("unetrecurrent.", ""): w for name, w in state_dict.items()}
        self.model = HyperE2VIDNet()
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.voxelizer = VoxelGrid(image_shape, NUM_BINS)

        # The height and the width of the network input must be divisible by 2^NUM_ENCODERS.
        factor = 2**NUM_ENCODERS
        pad_h, pad_w = -image_shape[0] % factor, -image_shape[1] % factor
        self.top, self.left = pad_h - pad_h // 2, pad_w - pad_w // 2
        self.padding = (self.left, pad_w - self.left, self.top, pad_h - self.top)
        self.reset()

    def reset(self) -> None:
        """Reset the recurrent states, to start the reconstruction of a new sequence."""
        height = self.image_shape[0] + self.padding[2] + self.padding[3]
        width = self.image_shape[1] + self.padding[0] + self.padding[1]
        self.prev_image = torch.zeros(1, 1, height, width, device=self.device)
        self.states: States = [None] * NUM_ENCODERS

    def __call__(self, events: np.ndarray) -> np.ndarray:
        """Reconstruct image from event batch.

        Args:
            events: a NumPy array of size [n x d], where n is the number of events and d = 4.
                    Every event is encoded with 4 values (y, x, t, p).

        Returns:
            The reconstructed image of size <image_shape>.
        """
        assert events.shape[1] == 4
        height, width = self.image_shape
        if len(events) > 0:
            event_tensor = torch.from_numpy(self.voxelizer(events))
        else:
            event_tensor = torch.zeros(NUM_BINS, height, width)
        event_tensor = F.pad(event_tensor.unsqueeze(0).to(self.device), self.padding)

        with torch.no_grad():
            image, self.states = self.model(event_tensor, self.prev_image, self.states)
        self.prev_image = image

        image = image[0, 0, self.top : self.top + height, self.left : self.left + width]
        image = (image.clamp(0, 1) * 255).round().byte()
        return image.cpu().numpy()  # type: ignore
