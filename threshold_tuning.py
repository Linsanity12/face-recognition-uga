"""Step 6: find a better decision threshold for ArcFace, FaceNet and VGG-Face.

Each model's default threshold was tuned on other data, not LFW. This script computes the
distance for 1,000 pairs once per model, then re-applies many thresholds to those same
distances (cheap, no re-running the model) and reports accuracy, FAR and FRR for each.
"""

import os

import pandas as pd
from deepface import DeepFace

from common import (DISTANCE_METRIC, ENFORCE_DETECTION, RESULTS_DIR, compute_metrics,
                    load_people_images, sample_pairs, seed_everything)

THRESHOLDS = {
    "Facenet": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "ArcFace": [0.5, 0.6, 0.68, 0.7, 0.8],
    "VGG-Face": [0.4, 0.5, 0.6, 0.7, 0.8],
}

seed_everything()
os.makedirs(RESULTS_DIR, exist_ok=True)

people_images = load_people_images()
test_pairs = sample_pairs(people_images, num_genuine=500, num_impostor=500)
print(f"Generated {len(test_pairs)} pairs")

all_results = []

for model_name, thresholds in THRESHOLDS.items():
    print(f"\n{'=' * 60}\n{model_name}: computing distances\n{'=' * 60}")
    distances = []
    for i, pair in enumerate(test_pairs):
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(test_pairs)}...", end="\r")
        try:
            r = DeepFace.verify(
                img1_path=pair["image1"],
                img2_path=pair["image2"],
                model_name=model_name,
                distance_metric=DISTANCE_METRIC,
                enforce_detection=ENFORCE_DETECTION,
            )
        except Exception:
            continue
        distances.append({"pair_type": pair["pair_type"], "expected": pair["expected"],
                          "distance": r["distance"]})

    df_distances = pd.DataFrame(distances)
    df_distances.to_csv(os.path.join(RESULTS_DIR, f"distances_{model_name.replace('-', '_')}.csv"),
                        index=False)

    print(f"\nTesting {len(thresholds)} thresholds on the same distances:")
    for threshold in thresholds:
        df = df_distances.copy()
        df["verified"] = df["distance"] < threshold
        df["correct"] = df["verified"] == df["expected"]
        m = compute_metrics(df)
        all_results.append({"model": model_name, "threshold": threshold, **m})
        print(f"  threshold {threshold:.2f}: accuracy {m['accuracy']:.1f}% | "
              f"FAR {m['far']:.1f}% | FRR {m['frr']:.1f}%")

df_results = pd.DataFrame(all_results)
df_results.to_csv(os.path.join(RESULTS_DIR, "threshold_tuning_results.csv"), index=False)

print("\n" + "=" * 60)
print("BEST THRESHOLD PER MODEL")
print("=" * 60)
for model, data in df_results.groupby("model"):
    best_acc = data.loc[data["accuracy"].idxmax()]
    best_bal = data.loc[(data["far"] - data["frr"]).abs().idxmin()]
    print(f"\n{model}")
    print(f"  Highest accuracy: threshold {best_acc['threshold']:.2f} -> "
          f"{best_acc['accuracy']:.2f}% (FAR {best_acc['far']:.2f}%, FRR {best_acc['frr']:.2f}%)")
    print(f"  Most balanced (FAR closest to FRR): threshold {best_bal['threshold']:.2f} -> "
          f"{best_bal['accuracy']:.2f}% (FAR {best_bal['far']:.2f}%, FRR {best_bal['frr']:.2f}%)")
