"""One training step of the diffusion model.

The idea: take clean images, add a random amount of noise, and ask the U-Net
to guess the noise we added. The loss is how far off the guess was.
"""

import time

import torch
import torch.nn.functional as F

from fmgen.data import load_split
from fmgen.schedule import NoiseSchedule
from fmgen.unet import NULL_CLASS, UNet


def training_loss(model, schedule, images, labels, drop_label_chance=0.1):
    """Return the loss for one batch of clean images.

    Steps:
      1. Pick a random step t for every image (some barely noisy, some very noisy).
      2. Make random noise and add it to the images, as much as step t says.
      3. Sometimes hide the class label. This teaches the model to also work
         without a label, which we will use later to make samples sharper.
      4. Ask the model to predict the noise from the noisy image, t and label.
      5. Loss = average squared difference between predicted and real noise.
    """
    batch_size = images.shape[0]

    t = torch.randint(0, schedule.steps, (batch_size,), device=images.device)
    noise = torch.randn_like(images)
    noisy_images = schedule.add_noise(images, t, noise)

    hide_label = torch.rand(batch_size, device=images.device) < drop_label_chance
    labels = torch.where(hide_label, torch.full_like(labels, NULL_CLASS), labels)

    predicted_noise = model(noisy_images, t, labels)
    return F.mse_loss(predicted_noise, noise)


@torch.no_grad()  # sampling never learns, so skip the gradient bookkeeping
def sample(model, schedule, labels, guidance_scale=1.0, generator=None):
    """Make one new image per label, starting from pure noise.

    labels: (B,) class ids 0-9. Returns images (B, 1, 28, 28) in [-1, 1].

    Walk the steps backwards, from the noisiest (t = steps - 1) to 0.
    At each step the model guesses the noise in the current image, and we
    remove a bit of it. Then we add a little fresh noise (except at the very
    last step), which keeps the samples varied.

    guidance_scale: 1.0 = just follow the class label. Above 1.0 pushes the
    result harder toward the class (sharper, less varied). It uses the
    "no label" guess the model learned from the dropped labels.
    """
    model.eval()
    device = labels.device
    batch_size = labels.shape[0]
    no_label = torch.full_like(labels, NULL_CLASS)

    # Start: an image of pure noise.
    x = torch.randn(batch_size, 1, 28, 28, device=device, generator=generator)

    for step in reversed(range(schedule.steps)):
        t = torch.full((batch_size,), step, device=device, dtype=torch.long)

        # 1. The model's guess of the noise in x.
        if guidance_scale == 1.0:
            predicted_noise = model(x, t, labels)
        else:
            with_label, without_label = model(
                torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, no_label])
            ).chunk(2)
            predicted_noise = without_label + guidance_scale * (with_label - without_label)

        # 2. Remove a bit of that noise.
        alpha = schedule.alphas[step]
        alpha_bar = schedule.alpha_bars[step]
        beta = schedule.betas[step]
        x = (x - beta / (1 - alpha_bar).sqrt() * predicted_noise) / alpha.sqrt()

        # 3. Add a little fresh noise, except at the last step.
        if step > 0:
            x = x + beta.sqrt() * torch.randn(x.shape, device=device, generator=generator)

    return x.clamp(-1, 1)


def check_sampler():
    """Run `uv run python -m fmgen.diffusion sampler`.

    Uses an untrained, small model, so the pictures are meaningless. This only
    checks the mechanics: shapes, value range, repeatability and guidance.
    """
    torch.manual_seed(0)
    model = UNet(base_channels=16)
    schedule = NoiseSchedule(steps=50)  # fewer steps, just to be quick
    labels = torch.tensor([0, 3, 7, 9])

    def run(seed, scale):
        generator = torch.Generator().manual_seed(seed)
        return sample(model, schedule, labels, scale, generator)

    a = run(1, 1.0)
    print("shape:", tuple(a.shape), "range:", f"{a.min():.2f} to {a.max():.2f}")
    assert a.shape == (4, 1, 28, 28) and a.min() >= -1 and a.max() <= 1
    print("same seed, same images:", torch.equal(a, run(1, 1.0)))
    print("other seed, other images:", not torch.equal(a, run(2, 1.0)))
    guided = run(1, 3.0)
    print("guidance changes the result:", not torch.equal(a, guided), "| shape", tuple(guided.shape))


def check():
    """Run `uv run python -m fmgen.diffusion`.

    Trains on ONE fixed batch of 128 images. If the model and the loss work,
    the loss must fall clearly. It starts near 1.0, which is the loss of
    guessing "no noise" every time.
    """
    torch.manual_seed(0)
    images, labels = load_split("train")
    images, labels = images[:128], labels[:128]

    model = UNet()
    schedule = NoiseSchedule()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    steps = 300
    losses = []
    start = time.time()
    for step in range(1, steps + 1):
        loss = training_loss(model, schedule, images, labels)

        optimizer.zero_grad()  # forget the gradients from the last step
        loss.backward()  # work out how each weight should change
        optimizer.step()  # change the weights a little

        losses.append(loss.item())
        if step % 25 == 0 or step == 1:
            print(f"step {step:3d}  loss {loss.item():.3f}")

    seconds_per_step = (time.time() - start) / steps
    first = sum(losses[:10]) / 10
    last = sum(losses[-10:]) / 10
    print(f"average loss: first 10 steps {first:.3f}, last 10 steps {last:.3f}")
    print(f"time: {seconds_per_step:.2f} s per step with batch size 128 on this CPU")
    assert last < 0.5 * first, "loss did not fall enough"


if __name__ == "__main__":
    import sys

    # `python -m fmgen.diffusion` checks training, `... sampler` checks sampling.
    if sys.argv[1:] == ["sampler"]:
        check_sampler()
    else:
        check()
