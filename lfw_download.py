"""Step 1: download LFW and print how many images each person has.

Uses scikit-learn's copy of Labeled Faces in the Wild (LFW), keeping only people with at least
3 images. This only explores the data; lfw_organize.py saves the images used for testing.
"""

from collections import Counter

from sklearn.datasets import fetch_lfw_people

print("Downloading LFW dataset (this may take a few minutes)...")
lfw_people = fetch_lfw_people(min_faces_per_person=3, resize=0.4)

print(f"\nTotal images: {lfw_people.images.shape[0]}")
print(f"Total people: {len(lfw_people.target_names)}")

image_counts = Counter(lfw_people.target)
people_with_counts = sorted(
    ((lfw_people.target_names[person_id], count) for person_id, count in image_counts.items()),
    key=lambda x: x[1],
    reverse=True,
)

print("\nTop 20 people by image count:")
for name, count in people_with_counts[:20]:
    print(f"  {name}: {count} images")

print(f"\nPeople with 3-10 images: {sum(1 for _, c in people_with_counts if 3 <= c <= 10)}")
print(f"People with more than 10 images: {sum(1 for _, c in people_with_counts if c > 10)}")
