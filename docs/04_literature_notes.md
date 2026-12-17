# Literature notes (study notes, not report text)

These are research leads. Verify publication details, splits and metrics against each full paper. The [audit](08_coursework_audit.md) identifies checked results.

The brief needs **≥ 8 peer-reviewed sources, ≥ 4 from 2020 or later, covering classical and deep methods.** Check peer review for each entry. arXiv-only papers are marked; use them as extra support, not to reach the eight.

## A. Nepali Sign Language (your direct related work)

| # | Source | Type | What it gives you |
|---|---|---|---|
| A1 | Sunuwar, Borah & Kharga (2024) *Data in Brief* 53, 110080. https://pmc.ncbi.nlm.nih.gov/articles/PMC10847474/ | Journal (dataset) | Your dataset. 14 signers (5 experts, 9 beginners), backgrounds, lighting, consent. No model results. |
| A2 | Poudel et al. (2025), [Nepali Sign Language Characters Recognition](https://arxiv.org/pdf/2510.11243) | Manuscript | 54,000 images. Table 1 reports 90.45% training and 98.99% validation for MobileNetV2. Confirm journal version separately. |
| A3 | Vignesh et al. (2026) "Deep Learning Approach for Nepal Sign Detection", in *Communication and Intelligent Systems*, Springer (online Oct 2025). https://link.springer.com/chapter/10.1007/978-981-96-5726-1_1 | Conference chapter | Verify full text, label set, evaluation unit and signer split before quoting a result. |
| A4 | "Sentence-Level Nepali Sign Language Recognition", IEEE (≈2024). https://ieeexplore.ieee.org/document/10544519/ | Conference (IEEE) | MediaPipe Holistic + spatial-temporal transformer, 40 sentences recorded at Shree Deaf School near Bhairahawa, 20.23% word error rate. Shows MediaPipe works for NSL. Check year and venue on the page. |
| A5 | "Two Dimensional (2D) CNN for Nepali Sign Language Recognition", IEEE (pre-2022). https://ieeexplore.ieee.org/document/8631515/ | Conference (IEEE) | Early NSL work: needed a **red glove** to find the hand; 5–9 signs. Good for showing how far the field has come. |
| A6 | Ligal & Baral (2022) "Nepali Sign Language Gesture Recognition using Deep Learning", *Proc. 12th IOE Graduate Conference*. https://conference.ioe.edu.np/publications/ioegc12/IOEGC-12-237-12349.pdf | Conference (peer-reviewed) | Word-level NSL, hybrid models. |
| A7 | IOE Graduate Conference (2024) "Nepali Sign Language Letter Detection and Finger Spelling Using MediaPipe and CNN", *Proc. 15th IOEGC*. https://conference.ioe.edu.np/publications/ioegc15/IOEGC-15-025-C1-4-63.pdf | Conference (peer-reviewed) | MediaPipe + CNN for 47 Nepali letters. Very close to your deep approach. Note authors from the PDF. |

## B. Signer-independent evaluation (supports your main gap)

| # | Source | Type | What it gives you |
|---|---|---|---|
| B1 | Holmes, Rushe, Fowley & Ventresque (2022) "Improving Signer Independent Sign Language Recognition for Low Resource Languages", *Proc. 7th SLTAT Workshop, LREC 2022*, pp. 45–52. https://aclanthology.org/2022.sltat-1.7.pdf | Workshop (peer-reviewed) | Shows the accuracy gap between signer-dependent and signer-independent models for Irish Sign Language, and compares image vs pose (landmark) inputs. **This supports the evaluation design.** |
| B2 | Sincan et al. (2021) "ChaLearn LAP Large Scale Signer Independent Isolated Sign Language Recognition Challenge", *CVPR Workshops*. https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Sincan_ChaLearn_LAP_Large_Scale_Signer_Independent_Isolated_Sign_Language_Recognition_CVPRW_2021_paper.pdf | Workshop (CVF) | A whole challenge built around unseen signers. Also raises fairness across demographics (useful for LSEP). |

## C. Classical methods (for Task 3 and the "classical" half of the review)

| # | Source | Type | What it gives you |
|---|---|---|---|
| C1 | Dalal & Triggs (2005) "Histograms of Oriented Gradients for Human Detection", *CVPR*. | Conference | The original HOG paper. Needed for Task 2 equations. |
| C2 | Cortes & Vapnik (1995) "Support-vector networks", *Machine Learning* 20, 273–297. | Journal | The original SVM paper. |
| C3 | Nigerian Journal of Technological Development 19(3), Sept 2022: static ASL recognition with Canny edges + HOG + KNN. https://ajol.info/index.php/njtd/article/view/232342/219442 | Journal | A recent classical sign-language pipeline very similar to your baseline. Note the authors from the PDF. |
| C4 | Pakistani Sign Language alphabets with Bag-of-Words + SVM (PubMed Central, PMC9734649), 36 static signs, 10 native signers. https://pmc.ncbi.nlm.nih.gov/articles/PMC9734649 | Journal (check name/year) | Classical BoW + SVM on a similar 36-letter alphabet. |
| C5 | Szeliski (2021) *Computer Vision: Algorithms and Applications*, 2nd edn. Springer. | Core text | Filters, edges, HOG, colour spaces. Listed in the brief. |

## D. Deep learning methods

| # | Source | Type | What it gives you |
|---|---|---|---|
| D1 | Zhang et al. (2020) "MediaPipe Hands: On-device Real-time Hand Tracking", *CVPR Workshop on Computer Vision for AR/VR*. | Workshop | Palm detector + 21 hand landmarks. The basis of your landmark model. |
| D2 | Bora et al. (2023) "Real-time Assamese Sign Language Recognition using MediaPipe and Deep Learning", *Procedia Computer Science* 218 (starts p. 1384). https://doi.org/10.1016/j.procs.2023.01.117 | Journal (proceedings) | Landmarks + neural net for a South Asian sign language. Cited by the NSL23 paper. |
| D3 | Sandler et al. (2018) "MobileNetV2: Inverted Residuals and Linear Bottlenecks", *CVPR*. | Conference | Your CNN backbone (or MobileNetV3: Howard et al., 2019, *ICCV*). |
| D4 | Selvaraju et al. (2020) "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization", *International Journal of Computer Vision* 128, 336–359. | Journal | Error analysis (Task 5.3). |
| D5 | Hasib et al. (2023) "BDSL 49: A comprehensive dataset of Bangla sign language", *Data in Brief* 49, 109329. | Journal (dataset) | A similar 49-letter South Asian alphabet dataset for comparison. |

arXiv-only (support only, don't count toward the 8): the leave-one-signer-out Arabic alphabet study on KArSL (preprints.org, Nov 2026) and "Uncovering bias..." style papers.

## Suggested summary table (fill in after reading; your words)

| Author (year) | Method | Dataset | Split type (random / signer) | Metric | Result |
|---|---|---|---|---|---|
| Vignesh et al. (2026) | YOLOv8 | NSL23 | ? | Accuracy | Verify full text |
| Poudel et al. (2025) | MobileNetV2 | Private collection, 36 classes | Image split, signer separation unclear | Training / validation accuracy | 90.45% / 98.99% |
| Holmes et al. (2022) | VGG, added layers trained | Irish SL | Unseen signers | F1, RGB / pose rendering | 0.369 / 0.545 |
| ... | | | | | |

Adding a **"Split type"** column is a nice touch: it makes your gap visible at a glance.

## Search tips for more sources

Google Scholar searches to try: `"signer independent" fingerspelling`, `"leave-one-signer-out" sign language`, `HOG SVM "hand gesture" recognition 2021`, `MediaPipe landmarks sign language alphabet journal`. Filter to 2020+, prefer journals and CVF/IEEE/ACL venues.
