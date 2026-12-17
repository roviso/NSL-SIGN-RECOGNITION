"""Clip-level evaluation. All labels and charts use the same canonical class order."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from prepare import CODES, FIG, TABLE, array, classical, cv2, inventory, save_csv
from train import LABELS, METHODS, vote


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + ".png"), dpi=115, bbox_inches="tight")
    plt.close()


def theory():
    rgb = array("full")[2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    y, x = np.unravel_index(np.abs(edges[2:-2, 2:-2]).argmax(), (220, 220))
    patch = gray[y : y + 5, x : x + 5].astype(int)
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    manual = np.array(
        [
            [(patch[i : i + 3, j : j + 3] * kernel).sum() for j in range(3)]
            for i in range(3)
        ]
    )
    result = cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 1, 0)[1:-1, 1:-1]
    np.testing.assert_array_equal(manual, result)
    print(
        "5×5 patch",
        patch,
        "Sobel X",
        kernel,
        "Central products",
        patch[1:4, 1:4] * kernel,
        "Verified result",
        manual,
        sep="\n",
    )
    mask, crop = classical(rgb)
    contrast = cv2.createCLAHE(2, (8, 8)).apply(gray)
    _, axes = plt.subplots(2, 4, figsize=(11, 5))
    views = [
        rgb,
        gray,
        contrast,
        mask,
        crop,
        np.abs(edges),
        cv2.GaussianBlur(gray, (5, 5), 0),
    ]
    for ax, title, img in zip(
        axes.flat,
        [
            "RGB",
            "Gray",
            "CLAHE",
            "Threshold + cleanup",
            "Hand crop",
            "Sobel X",
            "5×5 blur",
        ],
        views,
    ):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    for data, name in [(gray, "Gray"), (contrast, "CLAHE")]:
        axes[1, 3].hist(data.ravel(), bins=40, alpha=0.55, label=name)
    axes[1, 3].legend()
    save("preprocessing")
    return patch, manual


def evaluate():
    rows = inventory()
    missing = (array("points") == 0).all(1).reshape(-1, 5).sum(1)
    records = []
    for fold in range(1, 5):
        path = Path(f"models/fold{fold}")
        for method in METHODS:
            with np.load(path / (method + ".npz")) as data:
                preds = vote(data["p"])
                seconds = float(data["seconds"]) if "seconds" in data else None
            for i, row in enumerate(rows):
                if row[f"fold_{fold}"] != "test":
                    continue
                records.append(
                    {
                        "fold": fold,
                        "method": method,
                        "clip": i,
                        "signer": row["signer"],
                        "condition": row["condition"],
                        "actual": CODES.index(row["code"]),
                        "pred": int(preds[i]),
                        "misses": missing[i],
                        "fit_seconds": seconds,
                    }
                )
    df = pd.DataFrame(records)
    assert len(df) == 216 * len(METHODS) and not df.duplicated(["clip", "method"]).any()
    df["correct"] = df.actual == df.pred
    df["true_code"] = df.actual.map(dict(enumerate(CODES)))
    df["pred_code"] = df.pred.map(dict(enumerate(CODES + ["abstain"])))
    df.to_csv(TABLE / "predictions.csv", index=False)
    scores = []
    classes = []
    for method, group in df.groupby("method"):
        for signer, g in [*group.groupby("signer"), ("pooled", group)]:
            precision, recall, f1, support = precision_recall_fscore_support(
                g.actual, g.pred, labels=LABELS, zero_division=0
            )
            scores.append(
                {
                    "method": method,
                    "signer": signer,
                    "n": len(g),
                    "accuracy": g.correct.mean(),
                    "precision": precision.mean(),
                    "recall": recall.mean(),
                    "macro_f1": f1.mean(),
                }
            )
            if signer == "pooled":
                for j, code in enumerate(CODES):
                    classes.append(
                        {
                            "method": method,
                            "code": code,
                            "f1": f1[j],
                            "precision": precision[j],
                            "recall": recall[j],
                            "support": support[j],
                        }
                    )
                matrix = confusion_matrix(g.actual, g.pred, labels=np.arange(37))[:36]
                pd.DataFrame(matrix, index=CODES, columns=CODES + ["miss"]).to_csv(
                    TABLE / f"confusion_{method}.csv"
                )
    save_csv(TABLE / "scores.csv", scores)
    save_csv(TABLE / "letters.csv", classes)
    metrics = pd.DataFrame(scores)
    vals = metrics.query("signer!='pooled'").pivot(
        index="signer", columns="method", values="macro_f1"
    )
    summary = (
        metrics.query("signer!='pooled'")
        .groupby("method")[["accuracy", "precision", "recall", "macro_f1"]]
        .mean()
    )
    summary["f1_sd"] = vals.std()
    summary.to_csv(TABLE / "comparison.csv")
    print(summary.round(4))
    pd.DataFrame(
        {
            "crop": vals.cropped - vals.reference,
            "add_points": vals.fusion - vals.cropped,
            "fine_tune": vals.cropped - vals.frozen,
            "proposed_vs_base": vals.fusion - vals.reference,
        }
    ).to_csv(TABLE / "differences.csv")
    vals.plot.bar(figsize=(10, 4), rot=0, ylabel="Macro-F1", ylim=(0, 1))
    save("comparison")
    hist = pd.read_csv(TABLE / "learning.csv")
    _, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["loss", "val_f1"]):
        hist.groupby(["epoch", "method"])[key].mean().unstack().plot(ax=ax, title=key)
    save("learning")
    matrix = pd.read_csv(TABLE / "confusion_fusion.csv", index_col=0)
    plt.figure(figsize=(10, 9))
    plt.imshow(matrix, cmap="Blues")
    plt.xticks(range(37), matrix.columns, rotation=90, fontsize=8)
    plt.yticks(range(36), CODES, fontsize=8)
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    save("confusion")
    mistakes = df.query("method=='fusion' and not correct").groupby("signer").head(2)
    imgs = array("full")
    _, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, mistakes.itertuples()):
        ax.imshow(imgs[r.clip * 5 + 2])
        ax.set_title(f"{r.signer}: {r.true_code} → {r.pred_code}")
    save("errors")
    theory()
    return summary


if __name__ == "__main__":
    evaluate()
