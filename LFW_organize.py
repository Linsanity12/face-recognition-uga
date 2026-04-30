import os
from PIL import Image
from sklearn.datasets import fetch_lfw_people
import numpy as np
from collections import defaultdict
import random

print("Loading full LFW dataset...")
lfw_people = fetch_lfw_people(min_faces_per_person=3, resize=0.4)

people_images = defaultdict(list)
for i, (image, label) in enumerate(zip(lfw_people.images, lfw_people.target)):
    person_name = lfw_people.target_names[label]
    people_images[person_name].append((i, image))

selected_people = {}

for person_name, images in people_images.items():
    num_images = len(images)
    
    if 3 <= num_images <= 5:
        selected_people[person_name] = images
    elif 6 <= num_images <= 10:
        selected_people[person_name] = random.sample(images, 5)
    elif num_images > 10:
        selected_people[person_name] = random.sample(images, 5)

print(f"\nTotal people selected: {len(selected_people)}")
print(f"Total images: {sum(len(imgs) for imgs in selected_people.values())}")

base_folder = "lfw_full_dataset"
os.makedirs(base_folder, exist_ok=True)

image_paths_db = []

print("\nSaving images...")
for person_name, images in selected_people.items():
    person_folder = os.path.join(base_folder, person_name.replace(" ", "_"))
    os.makedirs(person_folder, exist_ok=True)
    
    for idx, (orig_idx, image) in enumerate(images):
        image_path = os.path.join(person_folder, f"{person_name.replace(' ', '_')}_{idx:02d}.jpg")
        
        img = Image.fromarray((image * 255).astype(np.uint8))
        img.save(image_path)
        
        image_paths_db.append({
            'person_name': person_name,
            'image_path': image_path,
            'image_number': idx
        })

print(f"\n Saved {len(image_paths_db)} images to '{base_folder}' folder")
print(f"{len(selected_people)} people with 3-5 photos each")

from collections import Counter
photo_counts = Counter(len(imgs) for imgs in selected_people.values())
print("\nDistribution of photos per person:")
for count in sorted(photo_counts.keys()):
    print(f"  {count} photos: {photo_counts[count]} people")