"""Step 2: save a balanced LFW subset to disk, one folder per person.

Everyone with 3-5 images keeps all of them; people with more are capped at 5 random images,
so a few heavily photographed people (e.g. George W. Bush, 500+ images) don't dominate.
"""

import os
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

from common import DATASET_DIR, seed_everything

MAX_IMAGES_PER_PERSON = 5

seed_everything()

print("Loading LFW dataset...")
lfw_people = fetch_lfw_people(min_faces_per_person=3, resize=0.4)

people_images = defaultdict(list)
for i, (image, label) in enumerate(zip(lfw_people.images, lfw_people.target)):
    people_images[lfw_people.target_names[label]].append((i, image))

selected_people = {
    name: images if len(images) <= MAX_IMAGES_PER_PERSON
    else random.sample(images, MAX_IMAGES_PER_PERSON)
    for name, images in people_images.items()
}

print(f"\nTotal people selected: {len(selected_people)}")
print(f"Total images: {sum(len(imgs) for imgs in selected_people.values())}")

os.makedirs(DATASET_DIR, exist_ok=True)
saved = 0

print("\nSaving images...")
for person_name, images in selected_people.items():
    safe_name = person_name.replace(" ", "_")
    person_folder = os.path.join(DATASET_DIR, safe_name)
    os.makedirs(person_folder, exist_ok=True)

    for idx, (_, image) in enumerate(images):
        # fetch_lfw_people returns pixel values scaled to 0-1; convert back to 8-bit grayscale
        img = Image.fromarray((image * 255).astype(np.uint8))
        img.save(os.path.join(person_folder, f"{safe_name}_{idx:02d}.jpg"))
        saved += 1

print(f"\nSaved {saved} images to '{DATASET_DIR}'")

photo_counts = Counter(len(imgs) for imgs in selected_people.values())
print("\nPhotos per person:")
for count in sorted(photo_counts):
    print(f"  {count} photos: {photo_counts[count]} people")
