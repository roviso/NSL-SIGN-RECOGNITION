"""Four signer folds. Only validation clips select hyperparameters and checkpoints."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from network import DEVICE, backbone, features, head, mlp
from prepare import CODES, TABLE, array, inventory, save_csv

METHODS = ["svm", "landmarks", "reference", "cropped", "frozen", "fusion"]
LABELS = np.arange(36)


def vote(probabilities):
    # A missing frame casts an abstention; it never silently becomes class zero.
    choices = probabilities.argmax(1)
    choices[probabilities.sum(1) == 0] = 36
    frames = choices.reshape(-1, 5)
    counts = np.eye(37, dtype=int)[frames].sum(1)
    preferred = frames[:, [2, 1, 3, 0, 4]]
    scores = np.take_along_axis(counts, preferred, axis=1)
    return preferred[np.arange(len(frames)), scores.argmax(1)]


def score(labels, probs, mask):
    return f1_score(
        labels[mask][::5],
        vote(probs[mask]),
        labels=LABELS,
        average="macro",
        zero_division=0,
    )


def mixed(images, points, w):
    return np.where(
        points.sum(1, keepdims=True) > 0, (1 - w) * images + w * points, images
    )


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(chunk).softmax(1) for chunk in x.split(64)]).cpu().numpy()


def fit(kind, x, y, train, val, aug=None):
    torch.manual_seed(42)
    is_points = kind == "landmarks"
    if is_points:
        model = mlp()
        valid = x.abs().sum(1).numpy() > 0
        train = train & valid
    else:
        model = nn.Sequential(backbone()[-2:], head())
        valid = np.ones(len(x), bool)
    idx = torch.tensor(np.flatnonzero(train))
    target = torch.tensor(y)
    device = "cpu" if is_points else DEVICE
    model.to(device)
    target = target.to(device)
    if not is_points:
        x = x.to(device)
        aug = aug.to(device)
        # Cache pooled outputs while the feature extractor is frozen.
        with torch.no_grad():

            def pool(data):
                return torch.cat(
                    [
                        model[0](batch).mean((2, 3), keepdim=True)
                        for batch in data.split(48)
                    ]
                )

            pooled = pool(x)
            augmented = pool(aug)
    history = []
    best = -1
    for epoch in range(20):
        if epoch in (0, 10):
            tune = epoch >= 10 and kind != "frozen"
            if not is_points:
                model[0].requires_grad_(tune)
            lr = 0.003 if is_points else (0.005 if epoch < 10 else 0.00001)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        if not is_points:
            # Hold batch statistics fixed on this small pilot.
            model[0].eval()
        if is_points:
            active = model
            original = x
        else:
            active = model if tune else model[1]
            original = x if tune else pooled
            rotated = aug if tune else augmented
        loss_sum = 0.0
        for batch in idx[torch.randperm(len(idx))].split(32):
            optimizer.zero_grad()
            samples = original[batch]
            if not is_points:
                use_rotated = (torch.rand(len(batch)) < 0.5).to(device)
                samples = torch.where(
                    use_rotated[:, None, None, None], rotated[batch], samples
                )
            loss = nn.functional.cross_entropy(active(samples), target[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        probs = predict(active, original[val])
        probs[~valid[val]] = 0
        metric = f1_score(
            y[val][::5], vote(probs), labels=LABELS, average="macro", zero_division=0
        )
        history.append([epoch + 1, loss_sum / len(idx), metric])
        if metric > best:
            best = metric
            weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    model.load_state_dict(weights)
    probs = predict(model, x)
    probs[~valid] = 0
    return probs, weights, history


def train_all():
    rows = inventory()
    y = np.repeat([CODES.index(r["code"]) for r in rows], 5)
    all_history = []
    inputs = {"svm": array("hog"), "landmarks": torch.from_numpy(array("points"))}
    inputs["reference"] = features("full")
    inputs["cropped"] = inputs["frozen"] = features("crop")
    rotations = {"reference": features("full", True), "cropped": features("crop", True)}
    rotations["frozen"] = rotations["cropped"]
    print("Training on", DEVICE, flush=True)
    for fold in range(1, 5):
        path = Path(f"models/fold{fold}")
        path.mkdir(exist_ok=True)
        roles = np.repeat([r[f"fold_{fold}"] for r in rows], 5)
        train, val = roles == "train", roles == "validation"
        predictions = {}
        for method, x in inputs.items():
            checkpoint = path / (method + ".npz")
            model_file = path / (method + (".joblib" if method == "svm" else ".pt"))
            if not checkpoint.exists() or not model_file.exists():
                start = time.monotonic()
                if method == "svm":
                    best = -1
                    for c in (1, 10):
                        svm = make_pipeline(StandardScaler(), SVC(C=c))
                        svm.fit(x[train], y[train])
                        probs = np.eye(36)[svm.predict(x)]
                        metric = score(y, probs, val)
                        if metric > best:
                            best = metric
                            chosen = svm
                    probs = np.eye(36)[chosen.predict(x)]
                    joblib.dump(chosen, model_file)
                    history = []
                else:
                    probs, weights, history = fit(
                        method, x, y, train, val, rotations.get(method)
                    )
                    torch.save(weights, model_file)
                tmp = checkpoint.with_suffix(".tmp.npz")
                np.savez(
                    tmp, p=probs, history=history, seconds=time.monotonic() - start
                )
                tmp.replace(checkpoint)
                print("Completed", fold, method, flush=True)
            with np.load(checkpoint) as run:
                predictions[method] = run["p"]
                for epoch, loss, f1 in run["history"]:
                    all_history.append(
                        {
                            "fold": fold,
                            "method": method,
                            "epoch": int(epoch),
                            "loss": loss,
                            "val_f1": f1,
                        }
                    )

        def combine(w, predictions=predictions):
            return mixed(predictions["cropped"], predictions["landmarks"], w)

        weight = max([0.25, 0.5, 0.75], key=lambda w: score(y, combine(w), val))
        predictions["fusion"] = combine(weight)
        (path / "weight.json").write_text(json.dumps(weight))
        np.savez(path / "fusion.npz", p=predictions["fusion"])
    save_csv(TABLE / "learning.csv", all_history)


if __name__ == "__main__":
    train_all()
