# NSL consonant recognition • Coursework review, 15 December 2026

## Implementation update

All ten automated notebooks now have outputs. [The results dashboard](../results/index.html) and [run instructions](../README.md) supersede the preliminary status below. Training ran on an Apple M2 using PyTorch MPS. The validation dropout and rotations are disabled at inference. The class mapping uses the Zenodo chart and visual checks. The S2 bright YA filename is inconsistent with its folder and requires independent confirmation.

## Decision

Keep the image classification project. Can a webcam recognise a consonant from a new signer more reliably when the model sees both the hand image and finger positions? Test whether the extra processing is worth the delay. The contribution is a controlled test on NSL23 with a fallback when hand detection fails. Existing studies already use hand tracking and voting.

Juned Alam’s clarification makes **the proposed system versus the base paper and related studies** the main comparison. Cropping, resizing and image processing meet the proposal’s classical vision requirement. His message makes a classical ML versus deep learning comparison optional. The supplied AU26 PDF still allocates 12 marks to Task 3.2 and explicitly asks for this comparison in Task 5.2. Keep a compact HOG + SVM run as supporting evidence for those rows pending a revised rubric. KNN is expendable.

## Which papers fit?

| Evidence | What it establishes | How to compare |
|---|---|---|
| [Poudel et al., 2025, Tables 1–4 and §B](https://arxiv.org/pdf/2510.11243) | Base method. MobileNetV2 on 54,000 NSL images across 36 classes. Table 1 labels 90.45% as training and 98.99% as validation accuracy. Table 4 gives 0.99 accuracy for 8,100 images. Both validation and test contain 8,100. The authors also use voting. | Rebuild the described classifier locally. The paper does not establish a signer-disjoint split. Verify the class correspondence. Compare local runs directly and label published figures by split. This is an adaptation. Verify the journal version before counting it toward the peer-reviewed minimum. |
| [Shrestha et al., 2024, abstract and §4](https://conference.ioe.edu.np/publications/ioegc15/IOEGC-15-025-C1-4-63.pdf) | MediaPipe and CNN for 47 letters, two symbols and a blank. Overall classification accuracy 0.99. The abstract gives multiple validation figures. | Compare hand processing and the number of labels. Its 50-label image task differs from the 36-class clip task. |
| [Vignesh et al., institutional abstract, 2025](https://www.amrita.edu/publication/deep-learning-approach-for-nepal-sign-detection/) | YOLOv8, 98.6% reported accuracy on NSL23. Closest dataset match. | Full evaluation unit, class coverage and signer split remain unverified. Treat the score as context. Avoid equating detection accuracy with clip macro-F1. |
| [Holmes et al., 2022, Tables 2–3](https://aclanthology.org/2022.sltat-1.7.pdf) | Irish signing. With added layers trained, greyscale F1 fell from 0.885 to 0.433 when signers were held out. RGB scored 0.369 versus 0.545 with mostly rendered poses. | Motivates testing unseen people and landmark inputs. Their pose images differ from the 63 coordinates used here. |
| [Sunuwar et al., 2024](https://doi.org/10.1016/j.dib.2024.110080) and [Zenodo v2](https://zenodo.org/records/10478554) | 14 volunteers, 630 videos, 1,205 gestures, including sequences and individual signs. | Cite the dataset for its provenance and licence. Count original clips separately from extracted frames. |

## Data checks before training

The [inventory](pilot_inventory.csv) contains 216 distinct SHA-256 hashes. All 216 videos decoded successfully after 40 missing clips were restored. The 35 uppercase `.MOV` files matter. Preserve the folder in every clip ID. S1 and S2 repeat filenames across lighting conditions.

**Label verification is open.** Compare the dataset chart (Table 3), supplied details and sample frames across folders. Check `K_SHA`, `KSHA`, `KSH`, `D_SA`, `D_SHA`, the S7 `SA/SHA/SHHA` series, `D/DA`, `T/TA`, `N/NA`, `FA` and `NYA`. Shared spellings can be ambiguous. Save folder, raw code, verified character and evidence in `data/splits/label_map.csv`. Require 36 distinct verified characters in each folder. Check for motion across sampled frames. Escalate unresolved letters for knowledgeable review before scoring.

| Fold | Train | Validation | Test | Test clips |
|---|---|---|---|---:|
| 1 | S3, S7 | S2 | S1 | 72 |
| 2 | S1, S7 | S3 | S2 | 72 |
| 3 | S1, S2 | S7 | S3 | 36 |
| 4 | S2, S3 | S1 | S7 | 36 |

Freeze the protocol before viewing test results. Reinitialise models in each fold. Keep derivatives with their source. Use only training data for fitted preprocessing and augmentation. Choose settings on the validation signer. Test once per configuration. S1 and S2 have bright and dark cropped recordings. S3 has prepared cropped clips and S7 prepared uncropped clips. Compare lighting within S1 and S2. Individual identity, experience and framing overlap, so these four people cannot establish an expertise effect. Expand to more independently labelled signers for stronger claims.

## Matched experiments

Sample at 20%, 35%, 50%, 65% and 80% of clip duration. Use seed 42. For each method take the most frequent frame prediction. Break ties by the tied prediction nearest the middle, then the earlier frame. Treat a frame with no prediction as an abstention in that vote. A clip abstention counts as incorrect. Record missed detections even when a fallback succeeds.

| Run | Input and method | Purpose |
|---|---|---|
| A | Colour threshold, morphology, contour crop, edge histograms (HOG) and SVM | Supporting evidence for the written rubric |
| B | Supplied RGB frames resized to 224 × 224, MobileNetV2 | Local reference based on Poudel et al. |
| C | Same network trained using a square hand crop with 15% padding per side. Use the supplied frame if detection fails. | Isolate extra cropping. Some source clips already have a crop. |
| D | MediaPipe 21 three-dimensional points relative to wrist, scaled by palm width. Network with 63 inputs, 128 and 64 hidden units, 36 outputs. Abstain on missing or degenerate points. | Measure the contribution and coverage of geometry alone. |
| E | Combine C and D class probabilities. Choose the landmark weight from 0.25, 0.50 and 0.75 by validation macro-F1, preferring the smaller weight on ties. Use C alone on a miss. | Proposed system. Compare E against B on each signer. |

B and C use ImageNet MobileNetV2, global average pooling, 256 ReLU units, dropout 0.5, 128 ReLU units, dropout 0.3 and 36 outputs. Use Adam, sparse cross-entropy and batches of 32. Train the head for 10 epochs at 0.005, then tune the final two blocks and head for 10 at 0.00001. Input size, exact unfreezing boundary, crop padding and clip sampling are local choices. Use the same fixed training augmentation and checkpoint selection rule across paired runs. Document any departures.

1. **E1, crop** — C versus B, changing only the crop policy.
2. **E2, landmarks** — E versus C, reusing the same C weights.
3. **E3, fine-tuning** — C versus a copy with the backbone frozen through both stages. Keep epochs and learning rates identical.

Save one row per method, fold and clip with true label, prediction, misses and timing. Report accuracy, macro precision, recall and F1 over the 36 letters, per-class counts, a confusion matrix with an abstention column and representative errors. Show results for every signer, the equal-weight mean and sample standard deviation. Give pooled clip scores separately. Calculate E minus B in percentage points on matched folds. Show gains and losses. Compare published values in a separate table with dataset, split, unit and metric. Use the same device, batch one, warm-up and preprocessing-inclusive latency for each system. Include detector files in total model size. Save training curves, versions, hardware and training time.

## Marking evidence still needed

See the generated tables, figures and notebook outputs. The remaining personal assessment evidence includes handwritten work, reflection, the final report and a live demonstration.

| Task | Marks | Evidence to produce |
|---|---:|---|
| 1 | 10 | Define learners and teachers, 3–5 measurable objectives and metrics. Synthesise eight peer-reviewed sources, four from 2020 onward, covering classical and deep methods. Include author, year, method, dataset, metric and result. Write the 150–200 word abstract after results. |
| 2 | 10 | Explain each stage with equations and diagrams. Apply a 3 × 3 kernel by hand to a real 5 × 5 patch, verify with OpenCV and explain any sign or rounding difference. |
| 3 | 20 | Show colour conversion, contrast equalisation, intensity and geometric changes, augmentation, justified filter sizes and histograms (8). Save masks, contours, HOG features and held-out baseline results (12). |
| 4 | 20 | Full pipeline and network diagrams with justified design choices (6), modular training code, seeds, tested dependencies, README and weights (10), working prototype on new input (4). |
| 5 | 20 | Record setup and metrics (6), matched comparisons, three controlled changes and learning curves (8), per-class errors, images and likely causes (6). |
| 6 | 10 | Evaluate objectives, papers, compute costs, limits and deployment (4). Address consent, licence, bias, privacy and misuse with mitigations (3). Complete actual week 5–12 records, structured reflection and assistance declaration (3). |
| 7 | 10 | Rehearse a ten-minute unseen-input demo and ten minutes of questions. Explain code, equations, failed cases and trade-offs. |

**Milestone 1** — Check the 500-word draft, IDs, actual submission date, diagram and citations. Use current portal dates because the AU26 PDF contains older milestone dates. The PAT document specifies submission before 9 pm on the due date. The PDF’s AI-use section and PAT rules apply independently of project command settings.

**Milestone 2** — Prioritise the label map, folds, worked example, classical results, first reference training run and draft sections 1–4. Keep test scores sealed during design. Report validation progress until the protocol is fixed.

**Final** — Submit the 2,500-word report (±10%) with cover, PDF, code ZIP or repository, outputs, logbook and appendices. Verify the run instructions from a clean environment. See [checklist](02_brief_checklist.md) and [report plan](../report/report_plan.md).
