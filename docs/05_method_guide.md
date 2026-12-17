# Method guide (what to build, in simple words)

This explains each part so you can build and defend it. It's a guide, not report text.

## Part 1: Data

Use five frames per clip and the four signer folds from [the audit](08_coursework_audit.md). Inspect motion and label variants before training. Preserve every clip in evaluation.

## Part 2: Classical baseline (Task 3)

Think of it as "hand-made rules + a simple classifier".

| Step | What it does | Tools to look up | Things to decide and justify |
|---|---|---|---|
| Colour conversion | RGB → HSV (and YCrCb) so skin colour is easier to separate from light level | `cv2.cvtColor` | Which colour space separates skin best in *your* frames? Show both. |
| Contrast fix | CLAHE evens out dark and bright videos | `cv2.createCLAHE` | Clip limit and tile size |
| Smoothing | Gaussian or median blur removes noise before thresholding | `cv2.GaussianBlur`, `cv2.medianBlur` | Kernel size: 3, 5 or 7? Show the effect |
| Skin mask | Keep pixels inside a skin-colour range | `cv2.inRange` | The ranges, and how they fail for dark rooms or different skin tones |
| Clean the mask | Opening removes dots; closing fills holes | `cv2.morphologyEx` | Kernel shape and size |
| Find the hand | Largest contour near the right of the face → bounding box | `cv2.findContours`, `cv2.boundingRect` | How to avoid picking the face (also skin) |
| Normalise | Crop, resize to a fixed size (e.g. 64×64 or 128×128), greyscale | `cv2.resize` | Size; keep aspect ratio? |
| Features | HOG describes the hand outline as edge directions in small cells | `skimage.feature.hog` | Cell size, block size, number of orientation bins |
| Classifier | SVM finds boundaries between letters in feature space; compare with KNN | `sklearn.svm.SVC`, `sklearn.neighbors.KNeighborsClassifier`, `sklearn.pipeline.Pipeline`, `StandardScaler` | Kernel (linear/RBF), C, gamma: tune on the validation signer |
| Evaluate | Results on unseen signers | `sklearn.metrics.classification_report`, `confusion_matrix` | Macro-F1 as main metric |

Expect the classical model to struggle with dark videos and real-world backgrounds. That's fine. Explaining *why* earns marks in Task 5.3.

## Part 3: Deep learning (Task 4)

Two deep models, so you can compare pixels vs hand points.

### 3a. MobileNetV2

Run the paper-based classifier on supplied frames, then apply the same architecture to padded hand crops. Follow the [training settings](08_coursework_audit.md). Keep validation and test frames free of augmentation.

### 3b. MediaPipe landmarks + small MLP (hand points)

- MediaPipe gives 21 points (x, y, z) per hand = 63 numbers.
- Normalise: subtract the wrist point and divide by hand size, so position and distance from the camera don't matter.
- Classifier: a small network (e.g. 63 → 128 → 64 → 36) or even an SVM on the same numbers.
- Why it might work better on new people: coordinates omit pixel colours, but lighting can still affect detection. This is your key hypothesis. Test it, don't assume it.

### 3c. Post-processing for the live app (a design decision you own)

- Smooth predictions over the last N frames (majority vote) so the letter doesn't flicker.
- Show "no hand" or "not sure" when confidence is below a threshold.

## Part 4. Experiments

Use the [comparison table and three controlled experiments](08_coursework_audit.md). Compare the same clip IDs. Retain misses and report per-signer results.

## Part 5: Error analysis

- Confusion matrix: which letters get mixed up? Look up those hand shapes in the NSL chart. Are they visually similar?
- Show 6–10 failure frames with the true and predicted letter.
- Grad-CAM on MobileNet: is it looking at the hand, or at the face/background?
- Sort the causes: lighting, similar hand shapes, signer style (beginner vs expert), background, motion blur, MediaPipe missing the hand.

## Part 6: Prototype (Task 4.3, Task 7)

- Gradio app with webcam input. Same preprocessing as training. Shows the letter, confidence and the detected hand box/landmarks.
- Practise with your own hand, in different rooms. You are an unseen signer, which is exactly what the demo should show.
- Keep a recorded backup video in case the webcam fails on the day.
