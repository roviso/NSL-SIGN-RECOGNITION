# Project plan

See [the audit](08_coursework_audit.md) for sources, scope and evidence.

## 1. The problem in one paragraph

Deaf people in Nepal use Nepali Sign Language. Most hearing people can't read it. A tool that reads fingerspelled letters from a normal webcam would help learners practise and help with simple communication. Letters are the first building block: every NSL learner starts with the alphabet. The hard part is that hands look different from person to person, and the background and lighting change. A model that only works on the people it was trained on is not useful.

## 2. Category

**Image Classification** (from the brief's list). Input: one webcam frame with a hand. Output: one of 36 consonant letters.

## 3. Stakeholders (for Task 1)

- Deaf and hard-of-hearing NSL users
- People learning NSL (families, teachers, interpreters in training)
- Schools for the Deaf and the National Federation of the Deaf Nepal (NFDN)
- Developers of assistive apps

## 4. Research gap

Poudel et al. (2025, Tables 1–3) give a MobileNetV2 reference for 36 NSL classes. Their image split leaves performance on new people unclear. On NSL23, does combining cropped hand images and hand coordinates improve recognition for a held-out person? Measure the cost of finding the hand and the effect of detection failures.

## 5. Objectives (draft; make each one measurable)

| # | Objective | How it's measured | Evidence |
|---|---|---|---|
| O1 | Adapt the MobileNetV2 base paper to NSL23 | Clip accuracy and macro-F1 | One result for each held-out signer |
| O2 | Compare the reference and proposed models on unseen signers | Macro-F1, accuracy | Paired differences for all four signers |
| O3 | Compare the combined model with Poudel, Shrestha and Vignesh | Published metrics, dataset, split and test unit | Explain differences and limits for each study |
| O4 | Measure the effect of design choices | ≥ 3 ablations | Tables + learning curves |
| O5 | Build a live webcam prototype | Runs on a laptop CPU on new input | ≥ 10 frames per second |

Why macro-F1: it treats every letter equally, even letters with fewer samples. Accuracy alone can hide weak letters.

## 6. Pipeline

Clip → five frames → parallel classifiers → frame predictions → one vote per clip → letter or abstention. The live demo uses a rolling window.

## 7. Experiments

Compare the classical and paper-based models with the proposed system. Vary one component per experiment, covering hand cropping, landmark fusion and fine-tuning. Use the [shared protocol](08_coursework_audit.md).

## 8. Timeline (confirm dates with tutor)

| Week | Dates (approx.) | Goal |
|---|---|---|
| 6 | 15 Dec 2026 (verify) | Proposal (Milestone 1). Data on Colab. Read core papers. |
| 7 | 15–21 Dec | Frames + splits ready. Explore data. Theory worked example. |
| 8 | 22–28 Dec | Classical pipeline + results. |
| 9 | 29 Dec–4 Jan | **Milestone 2**: baseline results, first deep run, draft sections 1–4. |
| 10 | 5–11 Jan | MobileNet + MediaPipe MLP, ablations. |
| 11 | 12–15 Jan | Error analysis, Grad-CAM, Gradio app, report. |
| 12 | by 18 Jan | Final report, code, logbook. Practise the viva demo. |

## 9. Risks and what to do about them

| Risk | What to do |
|---|---|
| Not enough disk space | Do download + frame extraction on Colab; keep only small frames |
| Some signers have very few videos | Report all four signer scores and their mean and spread |
| Full-alphabet videos contain many letters in one file | Start with single-letter videos; skip "all" videos unless time allows |
| Webcam demo fails in the viva | Test in the viva room's lighting; keep a recorded backup video; use MediaPipe for hand finding |
| Classical baseline is weak | That's a valid result. Explain why (lighting, skin-colour variation) |
