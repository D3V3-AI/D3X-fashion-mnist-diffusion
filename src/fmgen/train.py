"""Train the diffusion model.

    uv run train                              uses configs/diffusion.yaml
    uv run train --config configs/other.yaml

Everything about the run comes from the config file. The run folder
runs/<name>/ gets: config.yaml (a copy), losses.csv, loss.png, meta.json,
checkpoint.pt (saved after every epoch) and model.pt (the final weights).
"""

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from fmgen.data import PROJECT_DIR, make_loader
from fmgen.diffusion import training_loss
from fmgen.schedule import NoiseSchedule
from fmgen.unet import UNet


def set_seed(seed):
    """Fix every source of randomness, so the same config gives the same run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_loss_plot(losses, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 3.5))
    plt.plot(losses, linewidth=0.8)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def train(config, max_steps=None):
    """Run the whole training described by `config` (a dict)."""
    run_dir = PROJECT_DIR / "runs" / config["name"]
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists. Change `name` in the config, or delete it.")
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    set_seed(config["seed"])
    device = pick_device()
    print(f"run: {config['name']}  device: {device}")

    loader = make_loader("train", config["batch_size"], seed=config["seed"])
    schedule = NoiseSchedule(
        config["timesteps"], config["beta_start"], config["beta_end"]
    ).to(device)
    model = UNet(config["base_channels"], config["cond_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} parameters, {len(loader)} steps per epoch")

    losses = []  # one number per step
    step = 0
    started = time.time()

    for epoch in range(1, config["epochs"] + 1):
        epoch_losses = []
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            loss = training_loss(model, schedule, images, labels, config["drop_label_chance"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            losses.append(loss.item())
            epoch_losses.append(loss.item())
            if step % config["log_every"] == 0:
                print(f"epoch {epoch}  step {step}  loss {loss.item():.4f}")
            if max_steps and step >= max_steps:
                break

        average = sum(epoch_losses) / len(epoch_losses)
        elapsed = (time.time() - started) / 60
        print(f"== epoch {epoch}/{config['epochs']} done, average loss {average:.4f}, {elapsed:.1f} min so far")

        # Save after every epoch, so a crash does not lose everything.
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "epoch": epoch, "step": step, "config": config},
            run_dir / "checkpoint.pt",
        )
        if max_steps and step >= max_steps:
            break

    torch.save(model.state_dict(), run_dir / "model.pt")

    with open(run_dir / "losses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows(enumerate(losses, start=1))
    save_loss_plot(losses, run_dir / "loss.png")

    meta = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "parameters": n_params,
        "steps": step,
        "minutes": round((time.time() - started) / 60, 2),
        "final_loss_average_last_100_steps": round(sum(losses[-100:]) / len(losses[-100:]), 4),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print("finished:", json.dumps(meta))
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Train the diffusion model.")
    parser.add_argument("--config", default=str(PROJECT_DIR / "configs" / "diffusion.yaml"))
    # The next three are for quick tests. A real run uses the config as it is.
    parser.add_argument("--name", help="override the run name")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--max-steps", type=int, help="stop after this many steps (smoke test)")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    if args.name:
        config["name"] = args.name
    if args.epochs:
        config["epochs"] = args.epochs
    train(config, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
