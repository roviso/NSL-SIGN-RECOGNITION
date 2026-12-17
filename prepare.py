"""NSL23 pilot ingestion and shared frame transforms."""

import csv
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
cv2.setNumThreads(1)
CODES = [
    "KA",
    "KHA",
    "GA",
    "GHA",
    "NGA",
    "CHA",
    "CHHA",
    "JA",
    "JHA",
    "YAN",
    "TA",
    "THA",
    "DA",
    "DHA",
    "NA",
    "TAA",
    "THAA",
    "DAA",
    "DHAA",
    "NAA",
    "PA",
    "PHA",
    "BA",
    "BHA",
    "MA",
    "YA",
    "RA",
    "LA",
    "WA",
    "T_SHA",
    "M_SHA",
    "D_SHA",
    "HA",
    "KSHA",
    "TRA",
    "GYA",
]
LETTERS = [
    "क",
    "ख",
    "ग",
    "घ",
    "ङ",
    "च",
    "छ",
    "ज",
    "झ",
    "ञ",
    "ट",
    "ठ",
    "ड",
    "ढ",
    "ण",
    "त",
    "थ",
    "द",
    "ध",
    "न",
    "प",
    "फ",
    "ब",
    "भ",
    "म",
    "य",
    "र",
    "ल",
    "व",
    "श",
    "ष",
    "स",
    "ह",
    "क्ष",
    "त्र",
    "ज्ञ",
]
ALIASES = {
    "K_SHA": "KSHA",
    "D_SA": "D_SHA",
    "KSH": "KSHA",
    "NYA": "YAN",
    "FA": "PHA",
    "SHA": "T_SHA",
    "SHHA": "M_SHA",
    "SA": "D_SHA",
    "D": "DAA",
    "DHHA": "DHAA",
    "T": "TAA",
    "THH": "THAA",
    "N": "NA",
}
DATA = Path("data/frames")
TABLE = Path("results/tables")
FIG = Path("results/figures")
for directory in (DATA, TABLE, FIG, Path("models"), Path("data/splits")):
    directory.mkdir(exist_ok=True, parents=True)


def save_csv(path, rows):
    rows = list(rows)
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def inventory():
    with open("docs/pilot_inventory.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        raw = row["raw_code"]
        code = ALIASES.get(raw, raw)
        if row["signer"] == "S7" and raw == "NA":
            code = "NAA"
        row.update(code=code, letter=LETTERS[CODES.index(code)])
    if len(rows) != 216 or len({r["sha256"] for r in rows}) != 216:
        raise ValueError("Expected 216 unique recordings")
    for folder in {Path(r["clip_path"]).parent for r in rows}:
        codes = [r["code"] for r in rows if Path(r["clip_path"]).parent == folder]
        if sorted(codes) != sorted(CODES):
            raise ValueError(f"Check class mapping in {folder}")
    for i in range(1, 5):
        groups = {(r["signer"], r[f"fold_{i}"]) for r in rows}
        if len(groups) != 4 or sorted(role for _, role in groups) != [
            "test",
            "train",
            "train",
            "validation",
        ]:
            raise ValueError("Signer leakage or missing split")
    if any(sum(r[f"fold_{i}"] == "test" for i in range(1, 5)) != 1 for r in rows):
        raise ValueError("Every clip must be tested exactly once")
    return rows


def tracker():
    import mediapipe as mp

    return mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.35,
    )


def detect_hand(rgb, detector):
    found = detector.process(rgb).multi_hand_landmarks
    missing = np.zeros(63, np.float32)
    if not found:
        return rgb, missing, None
    h, w = rgb.shape[:2]
    points = np.array(
        [[p.x * w, p.y * h, p.z * w] for p in found[0].landmark], np.float32
    )
    scale = np.linalg.norm(points[5] - points[17])
    lo, hi = points[:, :2].min(0), points[:, :2].max(0)
    center = (lo + hi) / 2
    radius = max(hi - lo) * 0.65
    x, y = np.maximum(0, center - radius).astype(int)
    right, bottom = np.minimum([w, h], center + radius).astype(int)
    if scale < 1 or right <= x or bottom <= y:
        return rgb, missing, None
    coords = ((points - points[0]) / scale).flatten()
    box = (x / w, y / h, right / w, bottom / h)
    return rgb[y:bottom, x:right], coords, box


def hand(rgb, detector):
    crop, coords, _ = detect_hand(rgb, detector)
    return crop, coords


def classical(rgb):
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contrast = cv2.createCLAHE(2, (8, 8)).apply(gray)
    mask = cv2.inRange(cv2.GaussianBlur(ycc, (5, 5), 0), (0, 128, 65), (255, 185, 140))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop = contrast
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if min(w, h) > 8:
            crop = contrast[y : y + h, x : x + w]
    return mask, cv2.resize(crop, (64, 64))


def hog(image):
    return (
        cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        .compute(image)
        .flatten()
    )


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        # Some MOV decoders ignore the display matrix. Apply it exactly once.
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fraction in (0.2, 0.35, 0.5, 0.65, 0.8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, round((n - 1) * fraction))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Decode failed at {fraction} in {path}")
            if rotation:
                frame = np.rot90(frame, -rotation // 90)
            height, width = frame.shape[:2]
            scale = 384 / max(height, width)
            yield cv2.cvtColor(
                cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2RGB
            )
    finally:
        cap.release()


def cache_path(row):
    suffix = "_upright" if row["signer"] == "S7" else ""
    return DATA / (row["sha256"] + suffix + ".npz")


def prepare():
    rows = inventory()
    save_csv("data/splits/label_map.csv", rows)
    index = []
    with (
        tracker()
        if any(not cache_path(row).exists() for row in rows)
        else nullcontext()
    ) as detector:
        for i, r in enumerate(rows):
            path = Path(r["clip_path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(f"Unexpected clip contents: {path}")
            dest = cache_path(r)
            if not dest.exists():
                full, crops, coords, features = [], [], [], []
                for rgb in frames(path):
                    crop, pts = hand(rgb, detector)
                    full.append(cv2.resize(rgb, (224, 224)))
                    crops.append(cv2.resize(crop, (224, 224)))
                    coords.append(pts)
                    features.append(hog(classical(rgb)[1]))
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp, full=full, crop=crops, points=coords, hog=features
                )
                tmp.replace(dest)
            index.extend(dict(r, frame=j, cache=str(dest)) for j in range(5))
            if i % 20 == 0:
                print("Clips prepared:", i + 1, flush=True)
    save_csv("data/splits/split.csv", index)
    return rows


def array(key):
    values = []
    for r in inventory():
        with np.load(cache_path(r)) as cache:
            values.append(cache[key])
    return np.concatenate(values)


if __name__ == "__main__":
    prepare()
