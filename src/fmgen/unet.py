"""The U-Net: the network that looks at a noisy image and predicts the noise in it.

Shape of the data as it flows through (channels x height x width):

    image 1x28x28
      -> down block 1   32x28x28   (saved as skip 1)
      -> down block 2   64x14x14   (saved as skip 2)
      -> middle block  128x7x7
      -> up block 2     64x14x14   (uses skip 2)
      -> up block 1     32x28x28   (uses skip 1)
      -> predicted noise 1x28x28

Every block also receives the "condition": the step t and the class label,
turned into one vector.
"""

import math

import torch
from torch import nn

NUM_CLASSES = 10
NULL_CLASS = NUM_CLASSES  # label 10 means "no class given" (used when we drop labels)


def time_features(t, dim):
    """Turn step numbers into vectors of sines and cosines.

    A single number like 500 is hard for a network to use. Waves of different
    speeds give each step its own recognisable pattern.
    t: (B,) -> (B, dim)
    """
    half = dim // 2
    speeds = torch.exp(-math.log(10000) * torch.arange(half) / half).to(t.device)
    angles = t[:, None].float() * speeds[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResBlock(nn.Module):
    """Two convolutions, the condition added in between, and a shortcut around both."""

    def __init__(self, in_channels, out_channels, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.cond_to_channels = nn.Linear(cond_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # The shortcut needs the same number of channels as the output.
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x, cond):
        h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        h = h + self.cond_to_channels(cond)[:, :, None, None]  # add the condition
        h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
        return h + self.shortcut(x)


class UNet(nn.Module):
    def __init__(self, base_channels=32, cond_dim=128):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4  # 32, 64, 128
        self.cond_dim = cond_dim

        # Condition: step number and class label become one vector.
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.class_embedding = nn.Embedding(NUM_CLASSES + 1, cond_dim)  # +1 for "no class"

        self.first_conv = nn.Conv2d(1, c1, 3, padding=1)

        # Going down: the picture gets smaller, the channels grow.
        self.down1 = ResBlock(c1, c1, cond_dim)  # 28x28
        self.shrink1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)  # 28 -> 14
        self.down2 = ResBlock(c1, c2, cond_dim)  # 14x14
        self.shrink2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)  # 14 -> 7

        self.middle = ResBlock(c2, c3, cond_dim)  # 7x7

        # Going up: the picture grows back, skips are glued on before each block.
        self.grow = nn.Upsample(scale_factor=2, mode="nearest")
        self.grow_conv2 = nn.Conv2d(c3, c3, 3, padding=1)
        self.up2 = ResBlock(c3 + c2, c2, cond_dim)  # 14x14
        self.grow_conv1 = nn.Conv2d(c2, c2, 3, padding=1)
        self.up1 = ResBlock(c2 + c1, c1, cond_dim)  # 28x28

        self.last_norm = nn.GroupNorm(8, c1)
        self.last_conv = nn.Conv2d(c1, 1, 3, padding=1)

    def forward(self, x, t, labels):
        """x: (B, 1, 28, 28) noisy images, t: (B,) steps, labels: (B,) class ids 0-10."""
        cond = self.time_mlp(time_features(t, self.cond_dim)) + self.class_embedding(labels)

        x = self.first_conv(x)

        skip1 = self.down1(x, cond)  # 32 x 28 x 28
        x = self.shrink1(skip1)
        skip2 = self.down2(x, cond)  # 64 x 14 x 14
        x = self.shrink2(skip2)

        x = self.middle(x, cond)  # 128 x 7 x 7

        x = self.grow_conv2(self.grow(x))  # 128 x 14 x 14
        x = self.up2(torch.cat([x, skip2], dim=1), cond)  # 64 x 14 x 14
        x = self.grow_conv1(self.grow(x))  # 64 x 28 x 28
        x = self.up1(torch.cat([x, skip1], dim=1), cond)  # 32 x 28 x 28

        return self.last_conv(torch.nn.functional.silu(self.last_norm(x)))


def check():
    """Run `uv run python -m fmgen.unet` to check the network."""
    torch.manual_seed(0)
    model = UNet()
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    x = torch.randn(4, 1, 28, 28)
    t = torch.tensor([0, 100, 500, 999])
    labels = torch.tensor([0, 3, 7, NULL_CLASS])

    out = model(x, t, labels)
    print("input", tuple(x.shape), "-> output", tuple(out.shape))
    assert out.shape == x.shape

    # A different class or step must change the output, or the condition is ignored.
    other_class = model(x, t, torch.tensor([1, 4, 8, 2]))
    other_step = model(x, torch.tensor([5, 150, 600, 900]), labels)
    print("class changes output:", not torch.allclose(out, other_class))
    print("step changes output:", not torch.allclose(out, other_step))

    # Gradients must reach the first and last layers.
    out.square().mean().backward()
    print("gradient reaches first layer:", model.first_conv.weight.grad.abs().sum() > 0)
    print("gradient reaches class embedding:", model.class_embedding.weight.grad.abs().sum() > 0)


if __name__ == "__main__":
    check()
