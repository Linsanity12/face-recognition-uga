"""Shared settings and helpers used by every script in this project."""

import os
import random
from collections import defaultdict

# ---------------------------------------------------------------- settings
DATASET_DIR = "lfw_full_dataset"   # written by lfw_organize.py
PAIRS_CSV = "test_pairs_database.csv"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"

DISTANCE_METRIC = "cosine"

# DeepFace's enforce_detection flag. With False, an image where no face is detected is still
# compared (the whole frame is treated as the face) instead of being skipped. The published
# results in results/ were produced with False, so that is the default here; set it to True to
# skip pairs where a face cannot be found.
ENFORCE_DETECTION = False

# Fixing the seed makes pair sampling repeatable, so a rerun tests the same pairs.
SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def load_people_images(base_folder=DATASET_DIR):
    """Return {person name: [image paths]} from the organized dataset folder."""
    if not os.path.isdir(base_folder):
        raise SystemExit(
            f"Dataset folder '{base_folder}' not found. Run lfw_organize.py first."
        )

    people_images = defaultdict(list)
    for person_folder in sorted(os.listdir(base_folder)):
        person_path = os.path.join(base_folder, person_folder)
        if os.path.isdir(person_path):
            person_name = person_folder.replace("_", " ")
            for image_file in sorted(os.listdir(person_path)):
                if image_file.endswith(".jpg"):
                    people_images[person_name].append(os.path.join(person_path, image_file))
    return people_images


def compute_metrics(df):
    """Accuracy, FAR and FRR (all in %) for a results table.

    df needs the columns 'pair_type' ('genuine' / 'impostor'), 'verified' and 'correct'.
    - FRR (false rejection rate): genuine pairs the model said were different people.
    - FAR (false acceptance rate): impostor pairs the model said were the same person.
    """
    total = len(df)
    genuine = df[df["pair_type"] == "genuine"]
    impostor = df[df["pair_type"] == "impostor"]

    false_rejections = int((~genuine["verified"].astype(bool)).sum())
    false_acceptances = int(impostor["verified"].astype(bool).sum())

    return {
        "total_pairs": total,
        "correct_matches": int(df["correct"].sum()),
        "accuracy": df["correct"].mean() * 100 if total else 0.0,
        "genuine_pairs": len(genuine),
        "false_rejections": false_rejections,
        "frr": false_rejections / len(genuine) * 100 if len(genuine) else 0.0,
        "impostor_pairs": len(impostor),
        "false_acceptances": false_acceptances,
        "far": false_acceptances / len(impostor) * 100 if len(impostor) else 0.0,
    }


def sample_pairs(people_images, num_genuine, num_impostor):
    """Randomly sample unique genuine (same person) and impostor (different people) pairs."""
    all_people = list(people_images.keys())
    people_with_multiple = [p for p in all_people if len(people_images[p]) >= 2]

    def draw(n, make_pair):
        pairs, seen, attempts = [], set(), 0
        while len(pairs) < n and attempts < n * 3:
            attempts += 1
            pair = make_pair()
            key = tuple(sorted([pair["image1"], pair["image2"]]))
            if key not in seen:          # never test the same comparison twice
                seen.add(key)
                pairs.append(pair)
        return pairs

    def genuine():
        person = random.choice(people_with_multiple)
        img1, img2 = random.sample(people_images[person], 2)
        return {"person1": person, "person2": person, "image1": img1, "image2": img2,
                "pair_type": "genuine", "expected": True}

    def impostor():
        person1, person2 = random.sample(all_people, 2)
        return {"person1": person1, "person2": person2,
                "image1": random.choice(people_images[person1]),
                "image2": random.choice(people_images[person2]),
                "pair_type": "impostor", "expected": False}

    pairs = draw(num_genuine, genuine) + draw(num_impostor, impostor)
    random.shuffle(pairs)
    return pairs
