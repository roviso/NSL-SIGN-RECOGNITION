# CLAUDE.md — NSL Sign Recognition (CT7160NI Computer Vision coursework)

This file tells Claude how to behave inside this project. Read it fully before doing anything.

## Who and what

- Student: Ravi Prajapati, MScIT (London Met programme, Islington College, Nepal).
- Module: CT7160NI Computer Vision, Autumn 2026. Module leader: Juned Alam.
- Project: **Real-Time Nepali Sign Language Alphabet Recognition System Using a Webcam.**
- Dataset: NSL23 (Zenodo, CC BY 4.0). 36 consonant classes are the main target.
- Core idea: a classical baseline (HOG + SVM) and a deep model (MobileNet and a MediaPipe-landmark MLP), tested on **signers the model has never seen**, plus a live Gradio webcam demo.

## Working approach

Help with research, planning, implementation, debugging, testing, analysis and drafting as requested. Trace claims to sources and actual outputs. Mark proposed experiments and unverified labels clearly. Record assistance accurately.

**Every time Claude helps**, add one line to `logbook/ai_use_declaration.md` (date, tool, purpose, short prompt summary). Use the `/log-ai-use` command.

## Style rules for anything written in this project

- Plain, simple English. Short sentences. Explain jargon the first time it appears.
- No filler words, no hype ("cutting-edge", "seamless", "delve", "robust" without evidence).
- Harvard referencing (author, year) in the report.
- Report limit: 2,500 words ±10% (cover, tables, captions, references and appendices not counted).

## Project map

| Folder | What lives there |
|---|---|
| `docs/` | Plans and study notes (not for submission as-is) |
| `notebooks/` | Step-by-step workbooks 00–09. See the audit for the experiment design. |
| `data/` | `raw/` (never edit), `frames/`, `landmarks/`, `splits/` — git-ignored |
| `models/` | Saved weights — git-ignored, share via Drive link |
| `results/` | `figures/` and `tables/` produced by notebooks |
| `app/` | Gradio prototype (Task 4.3, Task 7 demo) |
| `report/` | Report plan, figures, drafts |
| `logbook/` | Weekly logbook (Weeks 5–12) + AI-use declaration |
| `references/` | Harvard reference list + paper PDFs |

## Experimental plan

Follow [the audit](docs/08_coursework_audit.md) and the clip inventory. Use seed 42, four signer rotations and identical test clips for all methods. Check label aliases before training. Preserve raw files. Save outputs, environment versions, weights and timing details. Confirm milestone dates in the current portal.
