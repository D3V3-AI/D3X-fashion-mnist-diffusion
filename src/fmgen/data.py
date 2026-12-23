"""Load Fashion-MNIST from the raw files in data/fashion-mnist/.

Images come out as tensors of shape (N, 1, 28, 28) with values in [-1, 1].
Labels are whole numbers 0-9, see CLASS_NAMES.
"""

import gzip
import struct
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "fashion-mnist"

CLASS_NAMES = [
    "t-shirt/top", "trouser", "pullover", "dress", "coat",
    "sandal", "shirt", "sneaker", "bag", "ankle boot",
]

# For each split: (images file, labels file)
FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}

# The first 4 bytes of an IDX file say what it holds.
IMAGES_MAGIC = 0x803
LABELS_MAGIC = 0x801


def read_idx(path):
    """Read one .gz file and return a numpy array of bytes.

    Images: shape (count, 28, 28). Labels: shape (count,).
    """
    with gzip.open(path, "rb") as f:
        raw = f.read()

    magic, count = struct.unpack(">II", raw[:8])  # two big-endian numbers

    if magic == IMAGES_MAGIC:
        rows, cols = struct.unpack(">II", raw[8:16])
        pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
        return pixels.reshape(count, rows, cols)

    if magic == LABELS_MAGIC:
        labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
        return labels.reshape(count)

    raise ValueError(f"{path.name} is not an IDX file (magic number {magic:#x})")


def load_split(split, data_dir=DATA_DIR):
    """Return (images, labels) for "train" or "test"."""
    images_file, labels_file = FILES[split]
    images = read_idx(data_dir / images_file)
    labels = read_idx(data_dir / labels_file)

    # Pixels are 0..255. Rescale to -1..1, which is what the model will use.
    images = images.astype(np.float32) / 127.5 - 1.0

    images = torch.from_numpy(images).unsqueeze(1)  # add the channel: (N, 1, 28, 28)
    labels = torch.from_numpy(labels.astype(np.int64))
    return images, labels


def make_loader(split, batch_size, seed, data_dir=DATA_DIR):
    """Give batches of (images, labels). The same seed gives the same order.

    Train batches are shuffled, test batches are not.
    """
    images, labels = load_split(split, data_dir)
    is_train = split == "train"

    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=is_train,
        generator=torch.Generator().manual_seed(seed),  # controls the shuffling
        drop_last=is_train,  # keep every training batch the same size
        num_workers=0,  # one process, so the order depends only on the seed
    )


def save_grid(images, labels, path, per_class=8):
    """Save a picture with one row per class, to check images and labels match."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 0.9, 9))
    for class_id in range(10):
        first_of_class = (labels == class_id).nonzero().flatten()[:per_class]
        for ax, i in zip(axes[class_id], first_of_class):
            ax.imshow((images[i, 0] + 1) / 2, cmap="gray")  # back to 0..1 for display
            ax.axis("off")
        axes[class_id][0].set_title(CLASS_NAMES[class_id], fontsize=7, loc="left")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def check():
    """Run `uv run python -m fmgen.data` to check the data loads correctly."""
    for split, expected_count in [("train", 60000), ("test", 10000)]:
        images, labels = load_split(split)
        per_class = torch.bincount(labels).tolist()
        print(f"{split}: {tuple(images.shape)}, "
              f"values {images.min():.0f} to {images.max():.0f}, per class {per_class}")
        assert len(images) == expected_count
        assert images.shape[1:] == (1, 28, 28)
        assert images.min() == -1 and images.max() == 1

    images, labels = load_split("train")
    grid_path = PROJECT_DIR / "runs" / "data-check.png"
    save_grid(images, labels, grid_path)
    print("saved", grid_path)

    first_batch = lambda seed: next(iter(make_loader("train", 64, seed)))[1]
    print("same seed, same batch:", torch.equal(first_batch(0), first_batch(0)))
    print("other seed, other batch:", not torch.equal(first_batch(0), first_batch(1)))


if __name__ == "__main__":
    check()
