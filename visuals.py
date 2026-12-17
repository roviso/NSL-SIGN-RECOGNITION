"""Generate visual checks for labels, preprocessing and model behaviour."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt

from demo import image_tensor, load_image
from prepare import CODES, FIG, TABLE, cache_path, inventory


def label_sheet():
    rows = inventory()
    examples = {}
    for row in rows:
        group = row["signer"] + " " + row["condition"]
        with np.load(cache_path(row)) as cache:
            examples.setdefault(group, {})[row["code"]] = (
                cache["crop"][2],
                row["raw_code"],
            )
    for page in range(3):
        fig, axes = plt.subplots(12, 6, figsize=(12, 19))
        for j, (folder, items) in enumerate(examples.items()):
            for i, code in enumerate(CODES[12 * page : 12 * page + 12]):
                rgb, raw = items[code]
                ax = axes[i, j]
                ax.imshow(rgb)
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(folder, fontsize=10)
                if j == 0:
                    ax.set_ylabel(code, rotation=0, labelpad=26)
                if code != raw:
                    ax.text(0, 18, raw, color="white", backgroundcolor="black")
        fig.tight_layout()
        fig.savefig(FIG / f"labels_{page + 1}.jpg", dpi=95)
        plt.close(fig)


def transform_examples():
    rows = inventory()
    selected = [
        next(
            i
            for i, row in enumerate(rows)
            if row["condition"] == condition and row["code"] == "KA"
        )
        for condition in ("Bright", "Dark")
    ]
    fig, axes = plt.subplots(2, 6, figsize=(13, 5))
    for i, index in enumerate(selected):
        with np.load(cache_path(rows[index])) as cache:
            rgb = cache["full"][2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gamma = np.uint8(255 * (gray / 255.0) ** 0.7)
        rotation = cv2.getRotationMatrix2D((112, 112), 10, 1)
        images = [
            rgb,
            cv2.equalizeHist(gray),
            gamma,
            cv2.GaussianBlur(gray, (3, 3), 0),
            cv2.GaussianBlur(gray, (5, 5), 0),
            cv2.warpAffine(rgb, rotation, (224, 224)),
        ]
        for ax, image, title in zip(
            axes[i],
            images,
            ["Input", "Equalised", "Gamma 0.7", "3 × 3", "5 × 5", "10° rotation"],
        ):
            ax.imshow(image, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "transforms.png")
    plt.close(fig)


def gradcam():
    frame_table = pd.read_csv(TABLE / "predictions.csv", keep_default_na=False)
    candidates = frame_table.query("fold==1 and method=='cropped'")
    model = load_image(Path("models/fold1"), "cropped")
    fig, axes = plt.subplots(1, 2, figsize=(7, 4))
    for ax, correct in zip(axes, [True, False]):
        ax.axis("off")
        selected = candidates[candidates.correct == correct]
        if selected.empty:
            ax.set_title("No matching clip")
            continue
        record = selected.iloc[0]
        with np.load(cache_path(inventory()[record["clip"]])) as cache:
            image = cache["crop"][2]
        activation = model[1][0](model[0](image_tensor(image)))
        activation.retain_grad()
        logits = model[1][1](activation)
        label = int(logits.argmax())
        logits[0, label].backward()
        weights = activation.grad.mean((2, 3), keepdim=True)
        heat = (activation * weights).sum(1).relu().detach().numpy()[0]
        ax.imshow(image)
        ax.imshow(cv2.resize(heat, (224, 224)), cmap="jet", alpha=0.4)
        ax.set_title(
            f"True {record.true_code} · frame {CODES[label]}\nClip vote {record.pred_code}"
        )
    fig.tight_layout()
    fig.savefig(FIG / "gradcam.png")
    plt.close(fig)


if __name__ == "__main__":
    label_sheet()
    transform_examples()
