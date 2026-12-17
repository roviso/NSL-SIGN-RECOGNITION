# Report plan (2,500 words ±10%: aim for 2,400–2,600)

Cover page, tables, figure captions, references and appendices don't count. Draft each section in `report/drafts/`, one file per section, then combine. Use Harvard referencing.

| Section | Words | Task | Must include | Figures/tables to place here |
|---|---|---|---|---|
| Abstract | 150–200 | T1 | Problem, approach, key numbers, conclusion | — |
| 1. Introduction | 250 | T1 | NSL context, stakeholders, problem, 3–5 measurable objectives, metrics | — |
| 2. Literature review | 450 | T1 | Classical and deep methods; NSL work; signer independence; the gap | Literature summary table |
| 3. Theoretical background | 400 | T2 | Equations: HSV, convolution, Gaussian, Sobel, HOG, SVM, CNN layers, transfer learning; why they suit the data | Worked example (by hand vs OpenCV), pipeline figure |
| 4. Classical baseline | 300 | T3 | Preprocessing steps with justified settings, skin mask, HOG, SVM/KNN, baseline results | Before/after images + histograms, mask steps |
| 5. Deep learning system | 350 | T4 | Block diagram, network diagram, your design decisions and why, training, prototype | 2 diagrams, app screenshot |
| 6. Experiments and results | 400 | T5 | Set-up (split, hardware, hyperparameters, time), comparison table, ≥ 3 ablations, learning curves, confusion matrices, failure cases | Results tables, learning curves, confusion matrix, Grad-CAM grid |
| 7. Critical evaluation and LSEP | 250 | T6 | vs objectives, vs benchmarks, limits, cost, deployment advice; bias, privacy (UK GDPR, Nepal Individual Privacy Act 2018), licence, misuse, mitigations | — |
| 8. Conclusion and future work | 100 | T6 | What was achieved; next steps (vowels, words, more signers) | — |
| References | — | — | Harvard, alphabetical | — |
| Appendix A | — | T6 | Logbook Weeks 5–12, Gibbs reflection, AI-Use Declaration | — |
| Appendix B | — | T4 | Repo link, README, screenshots, user guide | — |

## Writing tips

- Every number in the report must come from a file in `results/`. Note the file next to each number in your drafts so you can check later.
- Use "I" or the passive voice consistently (check what your tutor prefers).
- Each figure gets a caption that says what to notice, e.g. "Figure 5: The classical mask fails in dark videos (right), which explains the low recall for S7."
- Avoid repeating the same point in the evaluation and the conclusion.
