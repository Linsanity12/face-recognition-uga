from sklearn.datasets import fetch_lfw_people
import numpy as np
from collections import Counter

print("Downloading full LFW dataset (this may take a few minutes)...")
lfw_people = fetch_lfw_people(min_faces_per_person=3, resize=0.4)

print(f"\nTotal images: {lfw_people.images.shape[0]}")
print(f"Total people: {len(lfw_people.target_names)}")

image_counts = Counter(lfw_people.target)
people_with_counts = [(lfw_people.target_names[person_id], count) 
                      for person_id, count in image_counts.items()]
people_with_counts.sort(key=lambda x: x[1], reverse=True)

print(f"\nTop 20 people by image count:")
for name, count in people_with_counts[:20]:
    print(f"  {name}: {count} images")

people_3_to_10 = [(name, count) for name, count in people_with_counts if 3 <= count <= 10]
print(f"\nPeople with 3-10 images: {len(people_3_to_10)}")

people_more_than_10 = [(name, count) for name, count in people_with_counts if count > 10]
print(f"People with 10+ images: {len(people_more_than_10)}")