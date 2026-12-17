"""Assemble an offline report from the latest run."""

from pathlib import Path

import pandas as pd

from prepare import TABLE


def overview():
    comparison = pd.read_csv(TABLE / "comparison.csv", index_col=0)
    scores = pd.read_csv(TABLE / "scores.csv")
    split = scores.query("signer!='pooled'").pivot(
        index="signer", columns="method", values="accuracy"
    )
    timing = pd.read_csv(TABLE / "timing.csv", index_col=0)
    changes = pd.read_csv(TABLE / "differences.csv", index_col=0)
    records = pd.read_csv(TABLE / "predictions.csv", keep_default_na=False)
    combined = records.query("method=='fusion'")
    delta = 100 * changes.proposed_vs_base.mean()
    count = int(combined.correct.sum())

    def show(frame):
        return frame.round(4).to_html(border=0, justify="right")

    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NSL23 pilot results</title>
<style>body{{margin:3em auto;padding:0 5%;max-width:920px;color:#183645;font:17px/1.55 system-ui}}
h1,h2{{line-height:1.2}}h2{{margin-top:2em}}strong,a{{color:#126962}}
table{{font-size:.88em;border-collapse:collapse;width:100%;display:block;overflow:auto}}
td,th{{padding:.48rem .77rem;text-align:right;border-bottom:1px solid #d5e0e5}}
th:first-child{{text-align:left}}thead{{background:#e1f2ef}}img{{width:100%;height:auto}}
@media print{{table,img{{break-inside:avoid}}}}</style>
<main><h1>Nepali Sign Language recognition</h1>
<p>36 consonants · 216 clips · 4 held-out signers · 5 frames per clip</p>
<p>The combined system recognised <strong>{count} of 216 clips</strong>.
Giving each signer equal weight, accuracy was <strong>{comparison.loc["fusion", "accuracy"]:.1%}</strong>
for fusion and <strong>{comparison.loc["reference", "accuracy"]:.1%}</strong> for the local reference.
The mean change in macro-F1 was {delta:+.2f} percentage points.</p>
<h2>What each model contributes</h2>
<p>Reference uses resized frames. Cropped uses an additional hand crop. Frozen keeps the cropped
network’s backbone fixed. Landmarks uses 21 hand points. Fusion combines cropped and landmark predictions,
falling back to the image on {combined.misses.sum()} of 1,080 frames. SVM uses edge features.</p>
{show(comparison)}
<p>Macro-F1 gives the 36 letters equal weight. The last column shows the sample standard deviation across people.
Values are proportions. See <a href="tables/scores.csv">all scores including pooled clips</a>.</p>
<img src="figures/comparison.png" alt="Macro-F1 by held-out signer">
<h2>Accuracy for each test signer</h2>{show(split)}
<h2>Controlled changes</h2><p>Macro-F1 differences in percentage points.
Each column measures the effect of an extra crop, adding points, fine-tuning, or the full proposal versus the reference.</p>
{show(100 * changes)}
<h2>Published comparisons</h2>
<p><a href="https://arxiv.org/pdf/2510.11243">Poudel et al. (2025), Table 1</a> report
98.99% validation accuracy on a separate image dataset. The reference here adapts their MobileNetV2
approach to a much smaller four-person pilot. <a href="https://www.amrita.edu/publication/deep-learning-approach-for-nepal-sign-detection/">Vignesh et al.</a>
report 98.6% on NSL23 with YOLOv8. Their abstract does not establish matching test signers or scoring units.
Only the local comparisons use identical held-out clips.</p>
<h2>Runtime on saved frames</h2>{show(timing)}
<p>Fold 1, batch one, CPU inference including preprocessing. Model size counts stored dependencies.
FPS excludes webcam capture and browser rendering.</p>
<h2>Training and validation</h2><img src="figures/learning.png" alt="Loss and validation macro-F1">
<h2>Error analysis</h2><img src="figures/confusion.png" alt="Fusion confusion matrix">
<p>Rows represent the recorded sign. Columns represent predictions. The examples below show a middle frame
and its clip vote. The heat maps show the cropped image branch alone.</p>
<img src="figures/errors.png" alt="Errors by signer"><img src="figures/gradcam.png" alt="Grad-CAM for cropped network">
<h2>Limitations</h2><p>Filming conditions and signer identity overlap. Results reflect these four people.
The S2 bright YA file has an S1 prefix and is grouped by its source folder. Spellings were mapped to
the dataset chart and reviewed visually. Independent confirmation by an NSL signer is pending.</p>
<p><a href="tables/predictions.csv">Clip predictions</a> · <a href="tables/letters.csv">Per-letter scores</a> ·
<a href="https://zenodo.org/records/10478554">NSL23 v2, Sunuwar, Borah and Kharga, CC BY 4.0</a></p></main></html>"""
    Path("results/index.html").write_text(page, encoding="utf-8")
