"""Step 5: compare five pretrained face-verification models.

Each model gets 10 independent runs. Every run samples 500 genuine + 500 impostor pairs, so
5 models x 10 runs x 1,000 pairs = 50,000 verifications. Each model uses DeepFace's default
threshold. Per-run results go to results/model_comparison_summary.csv.
"""

import os
import time
from datetime import datetime

import pandas as pd
from deepface import DeepFace

from common import (DISTANCE_METRIC, ENFORCE_DETECTION, RESULTS_DIR, compute_metrics,
                    load_people_images, sample_pairs, seed_everything)

MODELS = ["VGG-Face", "ArcFace", "Facenet", "Facenet512", "OpenFace"]
RUNS_PER_MODEL = 10
NUM_GENUINE = 500
NUM_IMPOSTOR = 500

seed_everything()
os.makedirs(RESULTS_DIR, exist_ok=True)
detail_dir = os.path.join(RESULTS_DIR, "detailed")
os.makedirs(detail_dir, exist_ok=True)

people_images = load_people_images()
print(f"Loaded {len(people_images)} people, "
      f"{sum(len(v) for v in people_images.values())} images")
print(f"Models: {MODELS}  |  {RUNS_PER_MODEL} runs x {NUM_GENUINE + NUM_IMPOSTOR} pairs each")

summary_rows = []
failed_pairs = []

for model_name in MODELS:
    print("\n" + "=" * 60)
    print(f"MODEL: {model_name}")
    print("=" * 60)
    model_start = datetime.now()

    for run in range(1, RUNS_PER_MODEL + 1):
        pairs = sample_pairs(people_images, NUM_GENUINE, NUM_IMPOSTOR)
        results, skipped = [], 0
        run_start = datetime.now()

        for i, pair in enumerate(pairs):
            if (i + 1) % 100 == 0:
                print(f"  Run {run}: {i + 1}/{len(pairs)} pairs...", end="\r")
            try:
                r = DeepFace.verify(
                    img1_path=pair["image1"],
                    img2_path=pair["image2"],
                    model_name=model_name,
                    distance_metric=DISTANCE_METRIC,
                    enforce_detection=ENFORCE_DETECTION,
                )
            except Exception as e:
                skipped += 1
                print(f"\n  Skipped pair {i + 1}: {str(e)[:60]}")
                continue

            row = {"model": model_name, "test_number": run, "pair_index": i, **pair,
                   "verified": r["verified"], "distance": r["distance"],
                   "correct": r["verified"] == pair["expected"]}
            results.append(row)
            if not row["correct"]:
                failed_pairs.append(row)
            time.sleep(0.02)

        if not results:
            continue

        df_run = pd.DataFrame(results)
        df_run.to_csv(os.path.join(detail_dir, f"{model_name.replace('-', '_')}_run{run}.csv"),
                      index=False)

        m = compute_metrics(df_run)
        duration = (datetime.now() - run_start).total_seconds()
        summary_rows.append({
            "model": model_name, "test_number": run, "total_pairs": m["total_pairs"],
            "skipped_pairs": skipped, "correct_matches": m["correct_matches"],
            "accuracy": m["accuracy"], "genuine_pairs": m["genuine_pairs"],
            "genuine_correct": m["genuine_pairs"] - m["false_rejections"],
            "false_rejections": m["false_rejections"], "frr": m["frr"],
            "impostor_pairs": m["impostor_pairs"],
            "impostor_correct": m["impostor_pairs"] - m["false_acceptances"],
            "false_acceptances": m["false_acceptances"], "far": m["far"],
            "test_duration_seconds": duration,
        })
        print(f"  Run {run}: accuracy {m['accuracy']:.2f}% | FAR {m['far']:.2f}% | "
              f"FRR {m['frr']:.2f}% | {duration:.0f}s")

    print(f"{model_name} finished in {(datetime.now() - model_start).total_seconds() / 60:.1f} min")

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(os.path.join(RESULTS_DIR, "model_comparison_summary.csv"), index=False)
pd.DataFrame(failed_pairs).to_csv(os.path.join(RESULTS_DIR, "all_failed_pairs.csv"), index=False)

print("\n" + "=" * 60)
print("AVERAGE OVER ALL RUNS")
print("=" * 60)
print(df_summary.groupby("model")[["accuracy", "far", "frr"]]
      .agg(["mean", "std"]).round(2).to_string())
