"""The noise schedule: how much noise is added at each step (fixed, not learned).

Step 0 adds a tiny bit of noise. Step T-1 leaves almost only noise.
Every number here is computed once from START and END, nothing is trained.
"""

from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]


class NoiseSchedule:
    def __init__(self, steps=1000, start=1e-4, end=0.02):
        self.steps = steps

        # beta: the noise added at each single step. Grows in a straight line.
        self.betas = torch.linspace(start, end, steps)

        # alpha: how much of the image survives one step.
        self.alphas = 1.0 - self.betas

        # alpha_bar: how much of the ORIGINAL image survives after t steps in total.
        # It starts near 1 (image intact) and falls toward 0 (image gone).
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, images, t, noise):
        """Jump straight to step t: mix each image with noise.

        images: (B, 1, 28, 28), t: (B,) whole numbers in 0..steps-1,
        noise: same shape as images, random numbers with mean 0 and spread 1.
        """
        alpha_bar = self.alpha_bars[t].view(-1, 1, 1, 1)  # one value per image
        keep = alpha_bar.sqrt()  # how much image stays
        add = (1 - alpha_bar).sqrt()  # how much noise comes in
        return keep * images + add * noise

    def to(self, device):
        """Move the tables to the GPU if we use one."""
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        return self


def check():
    """Run `uv run python -m fmgen.schedule` to check the schedule."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fmgen.data import load_split

    schedule = NoiseSchedule()
    bars = schedule.alpha_bars
    print(f"alpha_bar at step 0: {bars[0]:.4f} (image almost intact)")
    print(f"alpha_bar at last step: {bars[-1]:.6f} (image almost gone)")
    assert bars[0] > 0.999 and bars[-1] < 1e-3
    assert (bars[1:] < bars[:-1]).all(), "alpha_bar must fall at every step"

    # Take 6 training images and noise them to a few different steps.
    torch.manual_seed(0)
    images, _ = load_split("train")
    images = images[:6]
    noise = torch.randn_like(images)
    steps_to_show = [0, 100, 250, 500, 750, 999]

    fig, axes = plt.subplots(6, len(steps_to_show), figsize=(7, 7))
    for col, step in enumerate(steps_to_show):
        t = torch.full((len(images),), step)
        noisy = schedule.add_noise(images, t, noise)
        for row in range(len(images)):
            axes[row][col].imshow(noisy[row, 0].clamp(-1, 1), cmap="gray", vmin=-1, vmax=1)
            axes[row][col].axis("off")
        axes[0][col].set_title(f"t={step}", fontsize=8)
    fig.tight_layout()
    path = PROJECT_DIR / "runs" / "schedule-check.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved", path)

    # At the last step the result should look like pure noise: mean 0, spread 1.
    last = schedule.add_noise(images, torch.full((len(images),), 999), noise)
    print(f"last step: mean {last.mean():.2f}, spread {last.std():.2f} (pure noise is 0 and 1)")


if __name__ == "__main__":
    check()
