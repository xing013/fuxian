import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


def load_scalar_series(event_file, tag):
    ea = event_accumulator.EventAccumulator(str(event_file))
    ea.Reload()
    values = ea.Scalars(tag)
    if not values:
        raise ValueError(f"No scalar data found for tag '{tag}' in {event_file}")
    steps = [item.step for item in values]
    scalars = [item.value for item in values]
    return steps, scalars


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event_file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="CA-Net Training on LSUI")
    args = parser.parse_args()

    event_file = Path(args.event_file)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    loss_steps, loss_values = load_scalar_series(event_file, "train_loss")
    lr_steps, lr_values = load_scalar_series(event_file, "learning_rate")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(loss_steps, loss_values, color="#0B6E4F", linewidth=2)
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title(args.title)

    axes[1].plot(lr_steps, lr_values, color="#C84C09", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning Rate")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(out_path)


if __name__ == "__main__":
    main()
