"""Score a trained run: do the generated images look like the class we asked for?

    uv run evaluate --run diffusion-base32
    uv run evaluate --run diffusion-base32 --guidance 2.0 --per-class 500
    uv run evaluate --classifier-only          just train and check the classifier

How it works:
  1. A small classifier is trained once on the REAL training images, and its
     accuracy on the REAL test images is measured. It is saved and reused, so
     every run is judged by the same classifier.
  2. The model generates images for every class. The classifier labels them.
  3. Score = the share of generated images the classifier labels as the class
     that was asked for.
  4. Variety = how different generated images of one class are from each other,
     compared with real images of that class. (A model that draws the same
     sneaker every time would score 100% in step 3, but have no variety.)

Results go to runs/<name>/metrics.json (metrics-guidance-<scale>.json with guidance).
"""

import argparse
import json
import time

import torch
import torch.nn.functional as F
from torch import nn

from fmgen.data import CLASS_NAMES, PROJECT_DIR, load_split, make_loader
from fmgen.diffusion import sample
from fmgen.sample import load_run
from fmgen.train import pick_device, set_seed

CLASSIFIER_DIR = PROJECT_DIR / "runs" / "classifier"


class Classifier(nn.Module):
    """A small image classifier: 28x28 image in, 10 class scores out."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 7x7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict(classifier, images, device, batch_size=1000):
    """Class id for every image."""
    classifier.eval()
    out = []
    for i in range(0, len(images), batch_size):
        out.append(classifier(images[i : i + batch_size].to(device)).argmax(dim=1).cpu())
    return torch.cat(out)


def per_class_share(predicted, asked):
    """For each class: the share of images predicted as that class."""
    return [(predicted[asked == c] == c).float().mean().item() for c in range(10)]


def get_classifier(device, epochs=5, seed=0):
    """Load the saved classifier, or train it once on real data and save it."""
    path = CLASSIFIER_DIR / "classifier.pt"
    classifier = Classifier().to(device)

    if path.exists():
        classifier.load_state_dict(torch.load(path, map_location=device))
        info = json.loads((CLASSIFIER_DIR / "classifier.json").read_text())
        print(f"classifier loaded: accuracy on real test images {info['test_accuracy']:.4f}")
        return classifier, info

    set_seed(seed)
    loader = make_loader("train", 128, seed)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    print(f"training the classifier on real data ({epochs} epochs)...")
    for epoch in range(1, epochs + 1):
        classifier.train()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            loss = F.cross_entropy(classifier(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"  epoch {epoch}/{epochs}, last loss {loss.item():.3f}")

    test_images, test_labels = load_split("test")
    predicted = predict(classifier, test_images, device)
    info = {
        "epochs": epochs,
        "seed": seed,
        "test_accuracy": (predicted == test_labels).float().mean().item(),
        "test_accuracy_per_class": dict(zip(CLASS_NAMES, per_class_share(predicted, test_labels))),
    }
    CLASSIFIER_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(classifier.state_dict(), path)
    (CLASSIFIER_DIR / "classifier.json").write_text(json.dumps(info, indent=2))
    print(f"classifier trained: accuracy on real test images {info['test_accuracy']:.4f}")
    return classifier, info


def mean_pairwise_distance(images):
    """Average pixel distance between different images. Bigger = more varied."""
    flat = images.flatten(start_dim=1)
    distances = torch.cdist(flat, flat)
    n = len(flat)
    return (distances.sum() / (n * (n - 1))).item()  # the diagonal is zeros


def evaluate(run_name, per_class=1000, guidance=1.0, seed=0):
    device = pick_device()
    classifier, classifier_info = get_classifier(device)
    model, schedule, run_dir = load_run(run_name, device)

    labels = torch.arange(10, device=device).repeat_interleave(per_class)
    generator = torch.Generator(device=device).manual_seed(seed)

    print(f"generating {len(labels)} images on {device}...")
    start = time.time()
    batches = [
        sample(model, schedule, labels[i : i + 500], guidance, generator).cpu()
        for i in range(0, len(labels), 500)
    ]
    images = torch.cat(batches)
    print(f"generated in {time.time() - start:.0f} s")

    asked = labels.cpu()
    predicted = predict(classifier, images, device)
    share = per_class_share(predicted, asked)

    # Variety: generated vs real images of the same class (200 of each).
    real_images, real_labels = load_split("test")
    variety = {}
    for c in range(10):
        generated_c = images[asked == c][:200]
        real_c = real_images[real_labels == c][:200]
        variety[CLASS_NAMES[c]] = round(
            mean_pairwise_distance(generated_c) / mean_pairwise_distance(real_c), 3
        )

    metrics = {
        "run": run_name,
        "guidance": guidance,
        "seed": seed,
        "images_per_class": per_class,
        "score_overall": round(sum(share) / 10, 4),
        "score_per_class": {n: round(s, 4) for n, s in zip(CLASS_NAMES, share)},
        "variety_vs_real_per_class": variety,
        "variety_vs_real_mean": round(sum(variety.values()) / 10, 3),
        "classifier_accuracy_on_real_test_images": round(classifier_info["test_accuracy"], 4),
        "notes": "score = share of generated images the classifier labels as the requested class. "
                 "variety 1.0 = as varied as real images, well below 1.0 = repetitive.",
    }
    name = "metrics.json" if guidance == 1.0 else f"metrics-guidance-{guidance:g}.json"
    (run_dir / name).write_text(json.dumps(metrics, indent=2))

    print(f"\nscore (asked class recognised): {metrics['score_overall']:.3f}"
          f"   [classifier on real images: {metrics['classifier_accuracy_on_real_test_images']:.3f}]")
    for n, s in metrics["score_per_class"].items():
        print(f"  {n:12s} {s:.3f}   variety {variety[n]:.2f}")
    print(f"variety vs real, mean: {metrics['variety_vs_real_mean']}")
    print("saved", run_dir / name)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Score a trained run.")
    parser.add_argument("--run", help="run name, the folder in runs/")
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--classifier-only", action="store_true",
                        help="only train (or load) the classifier and report its accuracy")
    args = parser.parse_args()

    if args.classifier_only:
        get_classifier(pick_device())
        return
    if not args.run:
        parser.error("--run is required unless --classifier-only is given")
    evaluate(args.run, args.per_class, args.guidance, args.seed)


if __name__ == "__main__":
    main()
