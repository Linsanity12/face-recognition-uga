"""Step 4: run ArcFace on every pair from generate_pairs.py and report accuracy, FAR and FRR.

The full run is ~15,000 verifications and takes hours on a laptop CPU, so progress is saved
every 500 pairs and the script offers to resume if it was interrupted.
"""

import os
import time
from datetime import datetime

import pandas as pd
from deepface import DeepFace

from common import DISTANCE_METRIC, ENFORCE_DETECTION, PAIRS_CSV, compute_metrics

MODEL_NAME = "ArcFace"
PROGRESS_CSV = "verification_results_progress.csv"
FINAL_CSV = "verification_results_final.csv"
SKIPPED_CSV = "skipped_pairs_final.csv"

print("Loading test pairs...")
all_pairs = pd.read_csv(PAIRS_CSV).to_dict("records")
print(f"Total pairs to test: {len(all_pairs)}")

results, processed = [], set()
if os.path.exists(PROGRESS_CSV):
    if input(f"\nFound {PROGRESS_CSV}. Resume from it? (y/n): ").strip().lower() == "y":
        existing = pd.read_csv(PROGRESS_CSV)
        results = existing.to_dict("records")
        processed = set(existing["pair_index"])
        print(f"Resuming with {len(processed)} pairs already done")

skipped_pairs = []
start_time = datetime.now()
done_at_start = len(results)

print("\n" + "=" * 60)
print(f"VERIFYING WITH {MODEL_NAME}  (started {start_time:%H:%M:%S})")
print("=" * 60)

for i, pair in enumerate(all_pairs):
    if i in processed:
        continue

    newly_done = len(results) - done_at_start
    if newly_done and newly_done % 100 == 0:
        rate = newly_done / (datetime.now() - start_time).total_seconds()
        eta_min = (len(all_pairs) - len(results)) / rate / 60
        print(f"Progress: {len(results)}/{len(all_pairs)} "
              f"({len(results) / len(all_pairs):.1%}) | ETA {eta_min:.0f} min")

    try:
        result = DeepFace.verify(
            img1_path=pair["image1"],
            img2_path=pair["image2"],
            model_name=MODEL_NAME,
            distance_metric=DISTANCE_METRIC,
            enforce_detection=ENFORCE_DETECTION,
        )
        results.append({
            "pair_index": i,
            **{k: pair[k] for k in ("person1", "person2", "image1", "image2", "pair_type", "expected")},
            "verified": result["verified"],
            "distance": result["distance"],
            "correct": result["verified"] == pair["expected"],
        })
    except Exception as e:  # e.g. no face found when ENFORCE_DETECTION is True
        print(f"\nPair {i + 1} skipped: {str(e)[:60]}")
        skipped_pairs.append({"pair_index": i, **pair, "error": str(e)})
        continue

    if len(results) % 500 == 0:
        pd.DataFrame(results).to_csv(PROGRESS_CSV, index=False)
        print(f"Progress saved ({len(results)} pairs)")

    time.sleep(0.05)  # keeps the laptop responsive during a multi-hour run

df_results = pd.DataFrame(results)
df_results.to_csv(FINAL_CSV, index=False)
print(f"\nResults saved to '{FINAL_CSV}'")
if skipped_pairs:
    pd.DataFrame(skipped_pairs).to_csv(SKIPPED_CSV, index=False)
    print(f"Skipped pairs saved to '{SKIPPED_CSV}'")

m = compute_metrics(df_results)
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
print(f"Pairs tested: {m['total_pairs']:,}   skipped: {len(skipped_pairs)}")
print(f"Accuracy: {m['accuracy']:.2f}%  ({m['correct_matches']:,}/{m['total_pairs']:,})")
print(f"Genuine pairs:  {m['genuine_pairs']:,}   FRR: {m['frr']:.2f}%")
print(f"Impostor pairs: {m['impostor_pairs']:,}   FAR: {m['far']:.2f}%")
print(f"Time: {(datetime.now() - start_time).total_seconds() / 60:.1f} min")
