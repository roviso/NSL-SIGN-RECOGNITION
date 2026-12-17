"""Run the project from the command line, Finder or an individual notebook."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(
    MPLCONFIGDIR=str(ROOT / ".mpl"), MPLBACKEND="Agg", GRADIO_ANALYTICS_ENABLED="False"
)
MODELS = Path("models")
RESULTS = Path("results")
CACHE = Path("data/frames")
STAGES = ("data", "train", "analysis", "timing")


def archive(path):
    if path.exists():
        folder = ROOT / ".previous" / str(time.time_ns())
        folder.mkdir(parents=True)
        path.rename(folder / path.name)


def ready(stage):
    if stage == "data":
        from prepare import cache_path, inventory

        return Path("data/splits/split.csv").exists() and all(
            cache_path(row).is_file() for row in inventory()
        )
    if stage == "train":
        names = ["svm.joblib", "weight.json", "fusion.npz", "svm.npz"]
        names.extend(
            m + suffix
            for m in ["reference", "cropped", "frozen", "landmarks"]
            for suffix in (".pt", ".npz")
        )
        return (
            all((MODELS / f"fold{i}" / f).is_file() for i in range(1, 5) for f in names)
            and (RESULTS / "tables/learning.csv").is_file()
        )
    if stage == "analysis":
        return (
            all(
                (RESULTS / "figures" / f).exists()
                for f in [
                    "gradcam.png",
                    "labels_1.jpg",
                    "comparison.png",
                    "transforms.png",
                    "errors.png",
                ]
            )
            and (RESULTS / "tables/comparison.csv").exists()
        )
    return (RESULTS / "tables/timing.csv").is_file()


def ensure(stage):
    if all(ready(s) for s in STAGES[: STAGES.index(stage) + 1]):
        return
    subprocess.run([sys.executable, "run.py", stage], check=True)


def notebooks():
    import nbformat
    from nbclient import NotebookClient

    # Use the same virtual environment even when another Jupyter is installed.
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    books = []
    combined = nbformat.v4.new_notebook()
    for path in sorted(Path("notebooks").glob("[0-9][0-9]*.ipynb")):
        book = nbformat.read(path, as_version=4)
        books.append((path, book))
        combined.cells.extend(book.cells)
    NotebookClient(
        combined, timeout=3600, kernel_name="python3", record_timing=False
    ).execute()
    for path, book in books:
        tmp = path.with_suffix(".tmp")
        nbformat.write(book, tmp)
        tmp.replace(path)
        print("Executed", path)


def execute(target, refresh=False):
    import prepare

    if refresh:
        for item in [
            CACHE,
            Path("data/splits/split.csv"),
            RESULTS / "tables",
            RESULTS / "figures",
        ] + [MODELS / f"fold{i}" for i in range(1, 5)]:
            archive(item)
        for item in (CACHE, RESULTS / "tables", RESULTS / "figures"):
            item.mkdir(exist_ok=True, parents=True)
    if target == "app" and ready("train"):
        return
    if not ready("data") or target in ("all", "data"):
        print("Checking clips and preparing frames", flush=True)
        prepare.prepare()
    if target == "data":
        return
    if not ready("train"):
        from train import train_all

        train_all()
    if target in ("app", "train"):
        return
    if not ready("analysis") or target in ("all", "analysis"):
        from analysis_nsl import evaluate
        from visuals import gradcam, label_sheet, transform_examples

        evaluate()
        gradcam()
        label_sheet()
        transform_examples()
    if target == "analysis":
        return
    if not ready("timing") or target in ("all", "timing"):
        from demo import benchmark

        benchmark()
    if target in ("all", "notebooks"):
        notebooks()
    from overview import overview

    overview()
    print("Results:", ROOT / "results/index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=(*STAGES, "all", "notebooks", "app"), nargs="?", default="all"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Archive the current run and rebuild from raw clips.",
    )
    args = parser.parse_args()
    with open(".run.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(
                "A project run is active. Wait for it to finish before starting another."
            )
        execute(args.stage, args.rebuild)
    if args.stage == "app":
        from demo import app

        app().launch(server_name="127.0.0.1", inbrowser=True, share=False)
