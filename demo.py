"""Local Gradio app and CPU timing for the saved models."""

import time
from collections import Counter
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from torch import nn

from network import WEIGHTS, backbone, head, mlp, transform
from prepare import (
    CODES,
    LETTERS,
    TABLE,
    classical,
    frames,
    detect_hand,
    hog,
    inventory,
    save_csv,
    tracker,
)
from train import mixed


def load_image(folder, name):
    net = backbone()
    classifier = nn.Sequential(net[-2:], head())
    classifier.load_state_dict(
        torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
    )
    return nn.Sequential(net[:-2], classifier).eval()


def load_points(folder):
    model = mlp()
    model.load_state_dict(
        torch.load(folder / "landmarks.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


def image_tensor(rgb):
    return transform(cv2.resize(rgb, (224, 224))[None])


class Predictor:
    def __init__(self, fold=1):
        folder = Path(f"models/fold{fold}")
        self.image = load_image(folder, "cropped")
        self.points = load_points(folder)
        self.weight = float((folder / "weight.json").read_text())
        # A low validation score prompts another attempt in the live UI.
        valid = np.repeat([r[f"fold_{fold}"] == "validation" for r in inventory()], 5)
        with np.load(folder / "fusion.npz") as saved:
            self.threshold = float(np.quantile(saved["p"][valid].max(1), 0.10))
        self.detector = tracker()

    def predict(self, rgb):
        probs, box = self.predict_with_box(rgb)
        return probs, box is not None

    @torch.inference_mode()
    def predict_with_box(self, rgb):
        scale = 384 / max(rgb.shape[:2])
        frame = cv2.resize(rgb, None, fx=scale, fy=scale)
        crop, coords, box = detect_hand(frame, self.detector)
        probs = self.image(image_tensor(crop)).softmax(1).numpy()
        if coords.any():
            points = self.points(torch.from_numpy(coords[None])).softmax(1).numpy()
            probs = mixed(probs, points, self.weight)
        return probs[0], box


def show(index):
    return f"{LETTERS[index]}  ({CODES[index]})"


def live_vote(history):
    counts = Counter(history)
    order = sorted(range(len(history)), key=lambda i: abs(i - (len(history) - 1) / 2))
    return max((history[i] for i in order), key=counts.get)


@lru_cache(maxsize=12)
def overlay_fonts(size):
    fonts = Path("/System/Library/Fonts/Supplemental")
    try:
        return (
            ImageFont.truetype(str(fonts / "Devanagari Sangam MN.ttc"), size + 3),
            ImageFont.truetype(str(fonts / "Arial Bold.ttf"), size),
        )
    except OSError:
        return None, ImageFont.load_default(size=size)


def annotate(rgb, box, index, probability, uncertain):
    """Map the detected crop back to the original video without resizing the preview."""
    frame = Image.fromarray(rgb)
    draw = ImageDraw.Draw(frame)
    w, h = frame.size
    x, y, right, bottom = (round(v * (n - 1)) for v, n in zip(box, (w, h, w, h)))
    size = max(14, min(38, round(min(w, h) * 0.047)))
    devanagari, latin = overlay_fonts(size)
    color = "#ffcc63" if uncertain else "#4af3bb"
    pad = max(4, size // 3)
    draw.rectangle((x, y, right, bottom), outline=color, width=max(2, size // 7))
    text = f"{CODES[index]}   {probability:.1%}"
    glyph = LETTERS[index] if devanagari else ""
    offset = round(devanagari.getlength(glyph)) + pad if glyph else 0
    width = round(latin.getlength(text)) + offset + 2 * pad
    height = size + 2 * pad
    left = max(0, min(x, w - width))
    top = (
        y - height
        if y >= height
        else bottom
        if bottom + height < h
        else max(0, min(y, h - height))
    )
    draw.rounded_rectangle(
        (left, top, left + width, top + height), radius=pad, fill="#10252c"
    )
    if glyph:
        draw.text(
            (left + pad, top + height // 2),
            glyph,
            font=devanagari,
            anchor="lm",
            fill="white",
        )
    draw.text(
        (left + pad + offset, top + height // 2),
        text,
        font=latin,
        anchor="lm",
        fill=color,
    )
    return np.asarray(frame)


def app():
    import gradio as gr

    predictor = Predictor()

    def respond(rgb, history):
        if rgb is None:
            return None, "", []
        probs, box = predictor.predict_with_box(rgb)
        if box is None:
            return rgb, "No hand detected · bring your hand into view", []
        uncertain = probs.max() < predictor.threshold
        history = [] if uncertain else (history + [int(probs.argmax())])[-5:]
        index = live_vote(history) if history else int(probs.argmax())
        probability = float(probs[index])
        uncertain = probability < predictor.threshold
        status = " · Low confidence, hold steady" if uncertain else ""
        preview = annotate(rgb, box, index, probability, uncertain)
        return preview, f"{show(index)}   ·   {probability:.1%}{status}", history

    def still(rgb):
        if rgb is None:
            return ""
        probs, tracked = predictor.predict(rgb)
        if probs.max() < predictor.threshold:
            return "Try again · hold the sign steady in good light"
        source = "Hand tracked" if tracked else "Image only"
        return f"{show(probs.argmax())}   ·   {probs.max():.1%}   ·   {source}"

    with gr.Blocks(title="NSL consonants", analytics_enabled=False) as ui:
        gr.Markdown(
            "# Nepali Sign Language · Consonants\nHold one sign in view. The percentage is the current frame’s model probability for the displayed letter. Amber means low confidence."
        )
        with gr.Tab("Webcam"):
            with gr.Row():
                with gr.Column(scale=1):
                    camera = gr.Image(
                        label="Camera",
                        sources=["webcam"],
                        type="numpy",
                        streaming=True,
                        webcam_options=gr.WebcamOptions(mirror=False),
                    )
                with gr.Column(scale=2):
                    preview = gr.Image(
                        label="Live prediction",
                        type="numpy",
                        interactive=False,
                        show_download_button=False,
                        format="jpeg",
                    )
                    output = gr.Textbox(label="Five-frame vote · current probability")
            state = gr.State([])
            camera.stream(
                respond,
                [camera, state],
                [preview, output, state],
                stream_every=0.15,
                concurrency_id="detector",
                concurrency_limit=1,
            )
            camera.clear(lambda: (None, "", []), outputs=[preview, output, state])
        with gr.Tab("Still image"):
            upload = gr.Image(sources=["upload"], type="numpy")
            result = gr.Textbox(label="Single frame")
            upload.change(
                still,
                upload,
                result,
                concurrency_id="detector",
                concurrency_limit=1,
            )
    return ui


@torch.inference_mode()
def benchmark():
    folder = Path("models/fold1")
    pred = Predictor()
    rgb_model = load_image(folder, "reference")
    svm = joblib.load(folder / "svm.joblib")
    sample = [
        next(frames(row["clip_path"]))
        for row in inventory()[::3]
        if row["fold_1"] == "test"
    ]
    methods = {
        "svm": (lambda x: svm.predict(hog(classical(x)[1])[None]), ["svm.joblib"]),
        "reference": (lambda x: rgb_model(image_tensor(x)), ["reference.pt"]),
        "fusion": (pred.predict, ["cropped.pt", "landmarks.pt", "weight.json"]),
    }
    import mediapipe

    root = Path(mediapipe.__file__).parent / "modules"
    detector_size = sum(
        (root / f).stat().st_size
        for f in [
            "palm_detection/palm_detection_full.tflite",
            "hand_landmark/hand_landmark_full.tflite",
        ]
    )
    results = []
    for name, (fn, files) in methods.items():
        fn(sample[0])
        start = time.perf_counter()
        for frame in sample:
            fn(frame)
        seconds = (time.perf_counter() - start) / len(sample)
        size = sum((folder / f).stat().st_size for f in files)
        if name != "svm":
            size += WEIGHTS.stat().st_size
        if name == "fusion":
            size += detector_size
        results.append(
            {
                "method": name,
                "ms": seconds * 1000,
                "fps": 1 / seconds,
                "stored_MB": size / 1e6,
            }
        )
    pred.detector.close()
    save_csv(TABLE / "timing.csv", results)
    print(results)


if __name__ == "__main__":
    app().launch(server_name="127.0.0.1", inbrowser=True, share=False, show_error=True)
