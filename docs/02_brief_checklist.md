# Brief checklist (every requirement, where it will live)

Tick a box only when the evidence exists. `/check-brief` in Claude Code updates this.

## Proposal clarification from Juned Alam

- [x] Show classical image processing and a multilayer neural network.
- [ ] Compare the proposed approach and results with the base paper and related research using appropriate metrics. Use the [audit](08_coursework_audit.md) for the matched experiment and published benchmarks.
- A direct comparison of classical ML and deep learning is optional under the clarification. The checklist below records the original PDF for traceability. Keep the HOG + SVM run as supporting evidence while the written marking rows differ.

## Submission package

- [ ] Report PDF with the Islington College cover page, 2,500 words ±10%
- [ ] Source code (.zip or GitHub link) with `requirements.txt` and `README.md`
- [ ] Notebooks submitted **with outputs visible**
- [x] Model weights saved, or a Drive/GitHub link that stays open until results are out
- [ ] Reflective logbook as Appendix A (Weeks 5–12, Gibbs' cycle, AI-Use Declaration)
- [ ] Appendix B: repository link, README, screenshots
- [ ] Harvard referencing throughout

## Task 1: Problem and literature (10)

- [ ] Abstract 150–200 words: problem, approach, key results, conclusion → `report/`
- [ ] Problem, application context, stakeholders → `docs/01_project_plan.md` §1–3
- [ ] 3–5 measurable objectives + metrics → plan §5
- [ ] ≥ 8 peer-reviewed sources, ≥ 4 from 2020+, covering classical AND deep → `docs/04_literature_notes.md`
- [ ] Literature summary table (author/year, method, dataset, metric, result)

**Distinction looks like:** precise, measurable objectives; ≥ 8 current, high-quality sources *synthesised* (compared and connected, not listed).

## Task 2: Theory (10)

- [ ] Equations + diagrams for: colour space (RGB→HSV), Gaussian/median filtering, convolution, Sobel/Canny, HOG, SVM, CNN layers, transfer learning
- [ ] Worked example: 3×3 kernel on a 5×5 patch **from your own NSL23 frame**, by hand, checked against OpenCV → `notebooks/02_theory_worked_example.ipynb`
- [ ] Why each technique suits the data (lighting changes, skin tones, hand size/scale, signer variation, class imbalance)

**Distinction:** correct equations, verified worked example, strong link between theory and the data.

## Task 3: Classical baseline (20)

3.1 Preprocessing (8)
- [x] Colour conversion (RGB/HSV/grey), histogram equalisation or CLAHE, an intensity transform
- [x] Geometric transforms (resize, rotation, affine) for normalising and augmenting
- [ ] Spatial filtering (Gaussian/median, sharpening) with **justified kernel sizes**
- [x] Before/after images **and histograms**

3.2 Features and model (12)
- [x] Thresholding + morphology (skin mask), contours to crop the hand
- [x] Feature method: HOG (optionally + colour/texture histograms)
- [x] Classical model: HOG + SVM
- [x] Baseline results on the held-out (unseen-signer) test set using Task 1 metrics

## Task 4: Deep learning system (20)

4.1 Design (6)
- [ ] Block diagram: input → preprocessing → model → post-processing → output
- [ ] Network architecture diagram
- [ ] **Your own** design decisions, justified: custom head, loss (e.g. label smoothing / class weights), augmentation, layer-freezing schedule, prediction smoothing over frames

4.2 Development (10)
- [x] Train/fine-tune in PyTorch or Keras
- [ ] Modular, commented code; fixed seeds; requirements.txt; README; saved weights

4.3 Prototype (4)
- [ ] One app (Gradio) using the same preprocessing + trained model on new, unseen webcam input

**Watch out:** "Standard pre-trained model used with little adaptation" = Pass band. Your own choices are what lift this to Merit/Distinction.

## Task 5: Experiments (20)

5.1 Set-up and metrics (6)
- [ ] Split described (signer-based), hardware, hyperparameters, training time
- [x] Accuracy, precision, recall, F1 (macro), per-class

5.2 Comparison and ablation (8)
- [x] Classical vs deep on the **same test set**: accuracy, inference time, model size
- [x] ≥ 3 controlled experiments in tables and graphs, **with learning curves**

5.3 Error analysis (6)
- [x] Confusion matrices + per-class results
- [x] Visual failure examples (Grad-CAM optional but recommended)
- [ ] Causes separated (lighting, similar hand shapes, signer differences, imbalance, background) and linked to design choices

## Task 6: Evaluation, ethics, reflection (10)

- [ ] Results vs objectives and vs published benchmarks (verify the exact paper version, metric and split)
- [ ] Strengths, limits, compute cost, deployment advice, future work
- [ ] LSEP: bias/fairness (beginners vs experts, skin tone, right hand only), privacy & consent (UK GDPR, Nepal Individual Privacy Act 2018), CC BY 4.0 licence terms, misuse, plus concrete mitigations
- [ ] Logbook entries Weeks 5–12 + Gibbs' reflection + AI-Use Declaration

## Task 7: Viva (10)

- [ ] 10-minute live demo on unseen input (your own hand)
- [ ] Can explain every line of code and every equation → `docs/07_viva_prep.md`
