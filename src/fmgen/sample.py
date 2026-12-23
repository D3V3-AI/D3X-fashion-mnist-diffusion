"""Draw new images from a trained run.

    uv run sample --run diffusion-base32
    uv run sample --run diffusion-base32 --per-class 12 --guidance 2.0 --seed 5
    uv run sample --run diffusion-base32 --only sneaker --per-class 4 --out my-sneakers.png

Needs runs/<name>/model.pt and runs/<name>/config.yaml, made by `uv run train`.
Saves one picture, one row per class, to runs/<name>/samples.png
(or samples-guidance-<scale>.png when guidance is used).
"""

import argparse
import time
from pathlib import Path

import torch
import yaml

from fmgen.data import CLASS_NAMES, PROJECT_DIR
from fmgen.diffusion import sample
from fmgen.schedule import NoiseSchedule
from fmgen.train import pick_device
from fmgen.unet import UNet


def load_run(run_name, device):
    """Rebuild the model and schedule of a finished run."""
    run_dir = PROJECT_DIR / "runs" / run_name
    config = yaml.safe_load((run_dir / "config.yaml").read_text())

    model = UNet(config["base_channels"], config["cond_dim"]).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    schedule = NoiseSchedule(
        config["timesteps"], config["beta_start"], config["beta_end"]
    ).to(device)
    return model, schedule, run_dir


def save_sample_grid(images, class_ids, per_class, path):
    """images: (len(class_ids) * per_class, 1, 28, 28), ordered class by class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(class_ids)
    fig, axes = plt.subplots(
        rows, per_class, figsize=(max(per_class * 0.9, 2.5), rows * 0.9 + 0.4), squeeze=False
    )
    for row, class_id in enumerate(class_ids):
        for j in range(per_class):
            ax = axes[row][j]
            ax.imshow((images[row * per_class + j, 0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        axes[row][0].set_title(CLASS_NAMES[class_id], fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Sample images from a trained run.")
    parser.add_argument("--run", required=True, help="run name, the folder in runs/")
    parser.add_argument("--per-class", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=1.0, help="1.0 = off, try 2.0-4.0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", help="make one class only: a name like sneaker, or a number 0-9")
    parser.add_argument("--out", help="where to save the picture (default: inside the run folder)")
    args = parser.parse_args()

    device = pick_device()
    model, schedule, run_dir = load_run(args.run, device)

    if args.only is None:
        class_ids = list(range(10))
    else:
        names = [n.lower() for n in CLASS_NAMES]
        class_ids = [int(args.only) if args.only.isdigit() else names.index(args.only.lower())]

    # per_class images of the first class, then of the next, and so on.
    labels = torch.tensor(class_ids, device=device).repeat_interleave(args.per_class)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    print(f"sampling {len(labels)} images on {device} ({schedule.steps} steps)...")
    start = time.time()
    images = sample(model, schedule, labels, args.guidance, generator).cpu()
    print(f"done in {time.time() - start:.0f} s")

    name = "samples.png" if args.guidance == 1.0 else f"samples-guidance-{args.guidance:g}.png"
    out = Path(args.out) if args.out else run_dir / name
    save_sample_grid(images, class_ids, args.per_class, out)
    print("saved", out)


if __name__ == "__main__":
    main()
