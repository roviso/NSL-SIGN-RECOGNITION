# Milestone 1 proposal guide (500 words, Week 6)

The brief asks for: chosen category and problem, dataset and licence, objectives, an initial pipeline diagram, and a draft literature list. It's formative (no marks), but the feedback is valuable.

## Suggested structure and word budget

| Section | Words | Answer these questions |
|---|---|---|
| Title + category | 15 | Which category from the brief? (Image Classification) |
| Problem and context | 100 | Who uses NSL? What problem does a letter recogniser solve? Who are the stakeholders? |
| Dataset and licence | 80 | Which dataset, how big, how many signers, which licence (CC BY 4.0), what you'll use (36 consonants), consent in the original collection |
| Objectives and metrics | 100 | 3–5 measurable objectives (see `01_project_plan.md` §5). Which metrics, and why macro-F1? |
| Approach | 120 | Classical: skin mask + HOG + SVM. Deep: MobileNet + MediaPipe MLP. Signer-independent split. Gradio webcam app. |
| Pipeline diagram | — | One simple block diagram (not counted in words if it's a figure) |
| Draft literature list | 85 | 8+ sources from `04_literature_notes.md`, Harvard style |

## Checklist before you send it

- [ ] Category named exactly as in the brief
- [ ] Licence stated (CC BY 4.0) and how you'll credit the authors
- [ ] Every objective has a number or a clear test attached
- [ ] Signer-independent testing is mentioned (it's your main idea)
- [ ] Diagram included
- [ ] ≥ 8 sources, ≥ 4 from 2020+, Harvard format
- [ ] Logbook entry for Week 6 written, including AI use (this chat counts)

## Rules from the "reference or rules" folder (checked 13 Dec 2026)

- **Deadline:** the MST portal shows 15 Dec 2026, 11:45 PM NPT. The PAT Office rules say coursework must be in **before 9:00 PM on the deadline date**. Aim for 9 PM on 15 Dec to be safe.
- **Milestones are formative**, but the PAT rules warn that missing milestones can trigger an integrity review or coursework defence. Submit it.
- **Style sheet** (written for the report; sensible for the proposal too): A4, Arial 12 pt (headings 14 pt), 1.5 line spacing, blank line between paragraphs, third person (no "I"/"you"), no contractions ("do not", not "don't"), Harvard references, module code in the footer.
- **File:** submit in the correct portal, correct name format (e.g. `12084536 John Smith`), and keep a screenshot of the "Submitted" status.
- **Dataset subset for now:** S1, S2, S3 (expert) and S7, 216 consonant clips, see the inventory. See `docs/03_dataset_guide.md` and mention in the proposal that the full 14-signer set is a possible extension.

## Questions worth asking your tutor in the feedback

1. Is it OK to focus on the 36 consonants only and leave vowels as future work?
2. Is rotating one test signer and one validation signer an acceptable experimental set-up?
3. Should the prototype show both models, or just the best one?
