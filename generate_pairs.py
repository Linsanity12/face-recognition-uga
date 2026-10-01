"""Step 3: build the full test set of genuine and impostor pairs.

Genuine pairs: every possible same-person comparison.
Impostor pairs: each person's first image against the first image of 10 other random people.
On the organized LFW subset (901 people, 3-5 images each) this gives 6,225 genuine and
9,010 impostor pairs, 15,235 in total.
"""

import random

import pandas as pd

from common import PAIRS_CSV, load_people_images, seed_everything

NUM_IMPOSTOR_PER_PERSON = 10

seed_everything()
people_images = load_people_images()

print(f"Loaded {len(people_images)} people")
print(f"Total images: {sum(len(imgs) for imgs in people_images.values())}")

print("\n" + "=" * 60)
print("GENERATING TEST PAIRS")
print("=" * 60)

genuine_pairs = []
impostor_pairs = []

print("\nGenerating genuine pairs (same person)...")
for person_name, images in people_images.items():
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            genuine_pairs.append({
                "person1": person_name,
                "person2": person_name,
                "image1": images[i],
                "image2": images[j],
                "pair_type": "genuine",
                "expected": True,
            })
print(f"  Total genuine pairs: {len(genuine_pairs)}")

print("\nGenerating impostor pairs (different people)...")
people_list = list(people_images.keys())
for person1 in people_list:
    other_people = [p for p in people_list if p != person1]
    sampled_others = random.sample(other_people, min(NUM_IMPOSTOR_PER_PERSON, len(other_people)))
    img1 = people_images[person1][0]

    for person2 in sampled_others:
        impostor_pairs.append({
            "person1": person1,
            "person2": person2,
            "image1": img1,
            "image2": people_images[person2][0],
            "pair_type": "impostor",
            "expected": False,
        })
print(f"  Total impostor pairs: {len(impostor_pairs)}")

all_pairs = genuine_pairs + impostor_pairs
random.shuffle(all_pairs)

print("\n" + "=" * 60)
print("PAIR GENERATION SUMMARY")
print("=" * 60)
print(f"Total genuine pairs: {len(genuine_pairs)}")
print(f"Total impostor pairs: {len(impostor_pairs)}")
print(f"Total pairs to test: {len(all_pairs)}")

pd.DataFrame(all_pairs).to_csv(PAIRS_CSV, index=False)
print(f"\nPairs saved to '{PAIRS_CSV}'")
