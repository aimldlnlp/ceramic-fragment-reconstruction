# Synthetic Data-Driven Ceramic Fragment Reconstruction

https://github.com/user-attachments/assets/22ae2135-79ae-46b2-9ae6-a588baba6c25

This project reconstructs shallow ceramic plates from synthetic camera images using computer vision, geometric registration and a lightweight learned compatibility model. Given one calibrated RGB image, it detects fragments, proposes possible boundary matches and estimates a planar arrangement. Blender generates the source assets; MuJoCo produces the synthetic observations and annotations. Reconstruction runs on CPU.

The system demonstrates genuine image-based reconstruction, including partial outputs and rejection of an unrelated fragment. Its full robustness evaluation **did not pass**: five of six held-out synthetic cases met the evaluation criteria. It is not validated on real ceramic artifacts or general three-dimensional fracture surfaces.

## How it works

1. A calibrated overhead image is segmented into separate contours using the light glaze and blue decoration in the controlled scene. A homography maps pixels to the observation plane in metres.
2. Circular-rim estimates provide a broad plate-class prior. The candidate generator searches relative rotations and translations, retains up to five hypotheses per pair, and filters by contour support and overlap.
3. A small trained model scores each candidate using five geometric features: initial seam support, overlap, supported samples, their median separation and relative boundary-normal direction. The final model is **geometry-only**; it is not an end-to-end RGB network.
4. A bounded search selects mutually consistent relationships, prevents reuse of a boundary, refines fragment poses against observed contour samples and checks seam support and overlap. It can return complete, partial, ambiguous or rejected results.

The runtime receives the RGB image, camera calibration and a preloaded model. Simulator positions, mesh identity and true adjacency are not runtime inputs. Synthetic ground truth is kept in separate annotations for training and offline evaluation. Focused tests block file readers during inference; they are not a complete audit of all possible side channels.

## Reconstruction evaluation

On an earlier controlled slice of seven images, segmentation detected all six fragments in each image; matched instance IoU ranged from **0.923 to 0.974**. Those measurements use the original segmentation configuration and do not establish robustness to new lighting or real imagery. [Development](outputs/segmentation/segmentation_development.json) · [Validation](outputs/segmentation/segmentation_validation.json) · [Test](outputs/segmentation/segmentation_test.json)

The final evaluation used six reserved synthetic scenes with different seeds and fracture files. A distractor donor came from the same reserved split, so these are not six statistically independent population samples. Each row is one scene, not a measured probability of success. Geometric errors are maxima after alignment; seam error is reference seam RMS. The acceptance limits were 6 mm centroid error, 6° rotation error, 5 mm seam RMS and 5% overlap, alongside coverage, seam-selection and status checks.

| Held-out case | Valid fragments selected | Centroid error | Rotation error | Seam RMS | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Nominal | 5/5 | 1.34 mm | 1.13° | 2.00 mm | Pass |
| Randomized nominal | 6/6 | 1.26 mm | 1.82° | 2.12 mm | Pass |
| Missing fragment | 5/6 | 57.49 mm | 91.59° | 99.70 mm | **Fail** |
| Unrelated fragment | 4/4 | 1.09 mm | 0.92° | 1.27 mm | Pass; distractor rejected |
| Symmetric | 6/6 | 1.51 mm | 0.93° | 2.43 mm | Pass under evaluated symmetry |
| Ambiguous | 5/5 | 1.17 mm | 0.63° | 1.65 mm | Pass with equivalent alternatives |

For the two symmetric cases, ordinary fixed-identity metrics are withheld in the main result; the table reports the corresponding symmetry-aware evaluation of the leading arrangement. See the complete [case results](outputs/reconstruction_evaluation/independent/evaluation.json) for alternatives and checks.

Across the six scenes, 31 of 32 observed valid fragments were selected. All 19 evaluable nonsymmetric reference seams had a qualifying candidate. The failed missing-fragment case selected an incorrect connection and withheld a valid visible fragment, despite candidate availability. An evaluator-only diagnostic using the correct graph still exceeded the 6 mm centroid limit after refinement. This points to both global selection and registration errors; oracle-assisted diagnostics are not runtime successes. [Evaluation summary](outputs/reconstruction_evaluation/evaluation_summary.json) · [Failure diagnostic](outputs/reconstruction_evaluation/independent/failed_case_oracle_diagnostic.json)

## Candidate ranking and ablation

The earlier grouped synthetic pilot used 24 groups: 14 for training, five for validation and five for a held-out comparison. Its candidate-ranking comparison contained 348 labeled hypotheses, including 24 positives. Symmetric cases were excluded from binary ranking where labels were ambiguous.

| Candidate score | Average precision | Precision | Recall |
| --- | ---: | ---: | ---: |
| Classical geometry | 0.902 | 0.697 | 0.958 |
| Learned RGB and geometry | 0.855 | 0.469 | 0.958 |
| Learned geometry only | 0.967 | 0.480 | 1.000 |

Average precision evaluates candidate ranking across thresholds; precision and recall use validation-selected thresholds. These numbers do **not** measure full-assembly success. In a later development ablation, neutralizing the geometry model's contribution left selected poses, links and statuses identical across five scenes. **The existing ablation does not demonstrate that learned compatibility improves reconstruction.** [Ranking results](outputs/compatibility_study/evaluation.json) · [Ablation outputs](outputs/reconstruction_evaluation/score_ablation/)

The independent six-scene run reported median CPU inference time of **4.39 s per image** (range 3.27–9.52 s) and a cumulative process peak working set of **354.4 MiB**, including the model and shared evaluation worker. These measurements were made on an AMD Ryzen 5 5600H under Windows, with two PyTorch threads; they are not real-time or cross-machine benchmarks. [Recorded timings](outputs/reconstruction_evaluation/evaluation_summary.json)

## Run a reconstruction

Requirements: Python 3.12 and a CPU. The following creates an isolated environment; on Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. Install the CPU-only PyTorch wheel separately, then the remaining dependencies:

```sh
python -m venv .venv
.venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/infer.py outputs/reconstruction_evaluation/independent/rgb/test/evaluation_case_00.png
```

The inference command and tests were checked with existing local dependencies, including PyTorch 2.9.1 CPU. A fresh installation from these commands has not been independently verified.

The command prints JSON with the status, observed fragment count, selected links and 3×3 planar pose matrices. It uses the included calibration and trained geometry model by default; pass `--calibration` and `--model` to select other files. Calibration is specific to the recorded camera and plane. Matching assumes near-planar, separately visible plate fragments and a controlled light ceramic/blue ornament appearance.

MuJoCo and PyOpenGL are optional dependencies for the synthetic-data rendering scripts, not for the inference command. They can be installed with `.venv/bin/python -m pip install -r requirements-simulation.txt`; Blender is a separate application. Rendering requires a verified CPU software OpenGL backend.

Run the tests from the repository root:

```sh
.venv/bin/python -m pytest -q -p no:cacheprovider
```

The included observations, annotations, Blender-generated meshes, frozen model weights and result JSONs support inspection of the reported experiments. The historical full-generation and evaluation scripts are provided for study, but the original frozen manifests contain platform-specific path formats and the original scene template is not included; a complete re-run of the historical dataset generation and evaluation has not been verified from this snapshot. Historical manifests retain original paths, group identifiers and hash values as provenance. Those hashes describe the original source files and do not validate the renamed files in this snapshot; the original published source is available at commit `4efee8117d8f0e06a05891937a23d053329f92a5`. Generated data should be written to new locations.

## Repository contents

- `ceramic/`: segmentation, candidate matching, pose graph, refinement and reconstruction.
- `scripts/`: CPU inference, synthetic-data preparation, training and evaluation source.
- `blender/create_plate.py`: reproducible procedural ceramic asset generator.
- `configs/`: recorded evaluation and segmentation settings.
- `outputs/`: selected synthetic observations, ground-truth annotations, source meshes, model weights, predictions and evaluation evidence. Annotations are for offline use only.
- `tests/`: geometry, inference isolation, seam and reconstruction checks.

The project has no selected open-source license. The code and data are published for viewing; no license grant for reuse is specified. Third-party dependencies are distributed under their respective licenses.
