# HRIPCB Preprocessing Lab

Does cleaning up a photo help a detector find faults on a circuit board? This project runs the same trained YOLOv8s model on images processed in different ways and compares the results. Team coursework by four students at TAR UMT.

This is my mirror of the [team repository](https://github.com/TanZhengYang0912/HRIPCB-Preprocessing-Lab). The code is synced from there daily; this page is my own summary. The team's full experiment notes are in their README.

The detector looks for six fault types: missing hole, mouse bite, open circuit, short, spurious copper and spur.

## Results

Best score per method on the validation set, using the same model for every run. Higher is better.

| Method | mAP50-95 |
|---|---:|
| Total variation denoising | 0.5281 |
| Total variation, then top-hat and black-hat (used in the app) | 0.5239 |
| Bilateral filtering | 0.5235 |
| **Gaussian filtering (mine)** | 0.5235 |
| Wavelet denoising (extra study) | 0.5227 |
| Non-local means | 0.5207 |
| No processing (baseline) | 0.5151 |
| **Gaussian, then BBHE contrast (mine)** | 0.5109 |

What this shows: light noise removal helped a little. Adding contrast enhancement usually made detection worse, including in my own Gaussian and BBHE combination.

These gains are small and were measured on the same validation images used to choose the settings. Only the baseline was scored on the separate test set: mAP50-95 0.4890, precision 0.9515, recall 0.9233.

All 179 result records are in [`runs/project_validation_comparison/results.json`](runs/project_validation_comparison/results.json).

## My part

- Gaussian filtering and BBHE (`member1` in the code): the processing, 20 comparison runs, image quality measures and reports
- The Streamlit app: image, ZIP and video input, before-and-after views, ranking, lower memory use and deployment fixes

## Run the app

Needs Python 3.12 or newer. The first install is large because it includes PyTorch.

```bash
git clone https://github.com/chunjie0213-ai/HRIPCB-Preprocessing-Lab.git
cd HRIPCB-Preprocessing-Lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run scripts/streamlit_dashboard.py -- --results runs/project_validation_comparison/results.json
```

Open http://localhost:8501. The trained model is included. Run the tests with `pytest -q`; one of them (`test_local_dataset_config_points_to_existing_split_directories`) fails until you add the dataset described below.

## Repeat the experiments

The dataset images are not included. Get HRIPCB yourself and arrange it like this:

```text
HRIPCB_UPDATE/
├── data.yaml
├── train/images  train/labels
├── val/images    val/labels
└── test/images   test/labels
```

```bash
python3 scripts/validate_dataset.py --root HRIPCB_UPDATE
python3 scripts/run_all_validation_sweeps.py --dataset HRIPCB_UPDATE --output-root runs
```

Fixed for every run: image size 1024, confidence 0.25, IoU 0.70, seed 42. Choose settings on `val` only and keep `test` for the final check.

## Limits

A student experiment on one dataset, not a factory inspection tool. The `.pt` model file can run code when loaded, so only load ones you trust.
