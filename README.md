# Nepali Sign Language consonant recognition

Open **Run Project.command** in Finder to verify the 216 local clips, reuse completed training, refresh charts and measurements, execute all ten notebooks and open [the offline results](results/index.html).

Open **Open Webcam.command** to launch the local Gradio demo. Use the webcam tab or upload a still image. Grant camera access in the browser for live video. Hold a single consonant steady for five frames. Close the server with Control-C in Terminal. The app binds to 127.0.0.1 and uses the first fold for demonstration. The reported performance covers all four folds.

## Terminal commands

Run in this folder. The launchers use the local Python 3.11 environment.

| Command | What it does |
|---|---|
| `./run.sh` | Run the full workflow and write results/index.html |
| `./run.sh app` | Launch the interactive demo |
| `./run.sh data` | Check hashes and create missing frame caches |
| `./run.sh train` | Train any missing models |
| `./run.sh analysis` | Refresh tables, figures, error gallery and Grad-CAM |
| `./run.sh timing` | Benchmark the saved models on the CPU |
| `./run.sh notebooks` | Refresh notebook outputs, building missing stages when needed |
| `./run.sh all --rebuild` | Move the current generated files to .previous and train again from the local recordings |

Use a rebuild after changing training settings, source labels, preprocessing or fold definitions. A regular run reuses checkpoints. Rebuilds need additional space for both copies. Interrupted training resumes at the next missing model. Keep this project folder together. The cache, environment, weights and video files are local and ignored by Git.

## Setup and dependencies

Tested on Apple Silicon, Python 3.11.11, PyTorch 2.6 and MediaPipe 0.10.21. The shell launcher creates a virtual environment if needed and installs requirements-lock.txt when its contents change. Direct dependencies are in requirements.txt. The first setup needs internet for packages and ImageNet weights. Run from a logged-in Mac session so MediaPipe can create a graphics context. If moving the project, recreate the virtual environment at the new path.

The dataset is the 216-clip subset in data/raw/NSL23_subset. [Pilot inventory](docs/pilot_inventory.csv) lists exact paths and checksums. The existing download helper is in ../helpers_not_submitted/fetch_nsl23_subset.py. Keep the original folder names and filename case. Source: Sunuwar, Borah and Kharga, [NSL23 v2](https://zenodo.org/records/10478554), CC BY 4.0. Derived data include sampled, resized, rotated and cropped frames and landmark coordinates.

## Implementation and evidence

- prepare.py checks the inventory and signer roles, samples five frames and applies OpenCV and MediaPipe. The code follows the dataset folder for the S2 bright YA file whose filename starts with S1. Confirm ambiguous codes with an NSL signer using results/figures/labels_1.jpg through labels_3.jpg.
- network.py and train.py fit HOG/SVM, landmark MLP, the locally adapted MobileNetV2 reference, the cropped variant and its frozen control. The model combines image and landmark scores using validation-selected weights. Seed 42 controls model initialisation, sample order and rotations. Hardware differences can affect retraining.
- analysis_nsl.py and visuals.py calculate letter and signer scores, compare three controlled changes, verify the Sobel calculation and generate visual explanations. The numerical worked example supports the separate handwritten task.
- demo.py measures CPU inference and serves the webcam and upload tabs. A live-only prompt uses the tenth percentile of maximum validation-frame scores. The published local tables use forced-choice clip votes, with landmark failures counted as abstentions. Live retry behaviour is separate from the measured classifier scores.
- [Scores](results/tables/scores.csv) distinguish signer and pooled metrics. [Differences](results/tables/differences.csv) are fractions. [Predictions](results/tables/predictions.csv) include missed frames. When loading these files with pandas, use `keep_default_na=False` because NA is a consonant code.
- The notebooks use shared Python modules. The shell runner supplies the environment and executes them without needing JupyterLab or a Colab account. For interactive editing choose .venv/bin/python in a notebook editor.

The course brief limits permissible AI assistance. [The assistance log](logbook/ai_use_declaration.md) records the generated implementation and draft work. The technical run cannot establish personal authorship, complete a reflective logbook or demonstrate performance with a new live signer.
