# Evaluating Pretrained Face Recognition Models on LFW

Undergraduate research at the University of Georgia **Multispectral Imagery Lab (MILab)**, advised by
Dr. Thirimachos Bourlai (Jan – Apr 2026).

**Question:** how do five widely used pretrained face-verification models compare on accuracy,
false acceptance and false rejection when they all run through the same pipeline on the same data?

The models are used as-is (no training or fine-tuning) through [DeepFace](https://github.com/serengil/deepface):
**ArcFace, VGG-Face, FaceNet, FaceNet512 and OpenFace.**

Full write-up with every figure: **[morris-lin.com/work/facial-recognition](https://morris-lin.com/work/facial-recognition/)**

![Mean accuracy per model](figures/summary-accuracy.png)

## Key results

**Model comparison.** 5 models × 10 independent runs × 1,000 random pairs (500 genuine, 500 impostor) =
**50,000 verifications**, each at the model's default threshold
([`results/model_comparison_summary.csv`](results/model_comparison_summary.csv)):

| Model | Accuracy | FAR (impostor accepted) | FRR (genuine rejected) | Time per 1,000 pairs |
|---|---|---|---|---|
| **ArcFace** | **93.83% ± 0.82** | 1.60% | 10.74% | ~10 min |
| VGG-Face | 92.98% ± 0.66 | 2.24% | 11.80% | ~8 min |
| FaceNet | 78.58% ± 1.06 | 0.34% | 42.50% | ~13 min |
| FaceNet512 | 71.77% ± 0.95 | 0.02% | 56.44% | ~13 min |
| OpenFace | 51.14% ± 0.37 | 0.02% | 97.70% | ~5 min |

*± is the standard deviation across the 10 runs. Times are on a laptop CPU.*

- **ArcFace was the best balance** of accuracy, FAR and FRR, with low run-to-run variance. VGG-Face
  was a close and faster second.
- **FaceNet, FaceNet512 and OpenFace barely ever accept an impostor**, but only because they reject
  most genuine matches too. Their default thresholds are badly miscalibrated for LFW's pose and
  lighting variation. Low FAR alone does not mean a model is good.
- **Threshold tuning matters.** Sweeping ArcFace's threshold to 0.70 raised accuracy from
  93.8% to 94.8% and cut FRR from 10.7% to 8.8% with no meaningful change in FAR. ROC AUC for
  ArcFace was 0.979 (figures 5–7).

![FAR vs FRR](figures/summary-far-frr.png)

## Dataset

[Labeled Faces in the Wild (LFW)](http://vis-www.cs.umass.edu/lfw/): real, unconstrained photos
collected from the web, with natural variation in pose, lighting, expression and occlusion. It's
loaded through scikit-learn.

- Everyone with **at least 3 images** is kept: **901 people, 7,606 images**. For testing, each person
  is capped at 5 images so a few heavily photographed people don't dominate.
- `generate_pairs.py` builds the full test set: every same-person pair (**6,225 genuine**) plus each
  person against 10 random others (**9,010 impostor**), **15,235 pairs** in total.

## Pipeline

Run the scripts in order:

| Step | Script | What it does |
|---|---|---|
| 1 | `lfw_download.py` | Downloads LFW and prints how many images each person has |
| 2 | `lfw_organize.py` | Saves up to 5 images for each of the 901 people to `lfw_full_dataset/`, one folder per person |
| 3 | `generate_pairs.py` | Builds the 15,235 genuine and impostor pairs and saves them to `test_pairs_database.csv` |
| 4 | `test_pairs.py` | Runs ArcFace on every pair (resumable, since it takes hours) and reports accuracy, FAR and FRR |
| 5 | `model_comparison.py` | Runs the 5-model, 10-run, 50,000-verification comparison |
| 6 | `threshold_tuning.py` | Sweeps decision thresholds for ArcFace, FaceNet and VGG-Face |
| 7 | `plot_results.py` | Rebuilds the summary charts from `results/` without running any model |

Shared settings and helpers (dataset path, random seed, metrics, pair sampling) are in `common.py`.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python lfw_download.py
python lfw_organize.py
python generate_pairs.py
python test_pairs.py
python model_comparison.py
python threshold_tuning.py
python plot_results.py
```

DeepFace downloads each model's pretrained weights the first time that model is used.

## Metrics

- **Accuracy:** share of all pairs answered correctly.
- **FAR (false acceptance rate):** share of impostor pairs wrongly accepted as the same person.
  This is the security risk.
- **FRR (false rejection rate):** share of genuine pairs wrongly rejected. This is the usability risk.

FAR and FRR trade off against each other through the decision threshold, so they have to be read together.

## Repository layout

```
├── common.py              shared settings, metrics and pair sampling
├── lfw_download.py ... plot_results.py   pipeline steps 1–7
├── results/
│   ├── model_comparison_summary.csv   per-run results behind the table above
│   └── pilot_100_pairs.csv            100-pair ArcFace pilot run before the full study
└── figures/
    ├── fig1–fig7                      figures from the final report
    └── summary-*.png                  charts made by plot_results.py
```

## Limitations

- **No liveness or anti-spoofing testing.** A printed photo or screen replay was never tested.
- **Still images only:** no video, near-infrared or thermal imagery.
- **Low-resolution grayscale input.** scikit-learn's LFW loader downsizes images (`resize=0.4`),
  which likely hurts every model somewhat.
- **`enforce_detection` was off** (`ENFORCE_DETECTION = False` in `common.py`) for these runs. When no
  face is detected, the whole image is compared instead of the pair being skipped, which can add
  errors. Setting it to `True` skips those pairs.
- **One benchmark.** The results describe LFW, not any specific real-world deployment.

## Author

**Jia-Mao (Morris) Lin**, Electrical Engineering, University of Georgia ·
[morris-lin.com](https://morris-lin.com) ·
[LinkedIn](https://www.linkedin.com/in/morris-lin-only1mor/)
