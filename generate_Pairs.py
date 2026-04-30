import pandas as pd
import random
from collections import defaultdict
import os

base_folder = "lfw_full_dataset"
people_images = defaultdict(list)

for person_folder in os.listdir(base_folder):
    person_path = os.path.join(base_folder, person_folder)
    if os.path.isdir(person_path):
        person_name = person_folder.replace("_", " ")
        for image_file in os.listdir(person_path):
            if image_file.endswith('.jpg'):
                image_path = os.path.join(person_path, image_file)
                people_images[person_name].append(image_path)

print(f"Loaded {len(people_images)} people")
print(f"Total images: {sum(len(imgs) for imgs in people_images.values())}")


print("\n" + "="*60)
print("GENERATING TEST PAIRS")
print("="*60)

genuine_pairs = []
impostor_pairs = []

print("\nGenerating genuine pairs (same person)...")
for person_name, images in people_images.items():
    if len(images) >= 2:
        for i in range(len(images)):
            for j in range(i + 1, len(images)):
                genuine_pairs.append({
                    'person1': person_name,
                    'person2': person_name,
                    'image1': images[i],
                    'image2': images[j],
                    'pair_type': 'genuine',
                    'expected': True
                })

print(f"  Total genuine pairs: {len(genuine_pairs)}")

print("\nGenerating impostor pairs (different people)...")
people_list = list(people_images.keys())


for person1 in people_list:
    other_people = [p for p in people_list if p != person1]
    sampled_others = random.sample(other_people, min(num_impostor_per_person, len(other_people)))
    
    img1 = people_images[person1][0]
    
    for person2 in sampled_others:
        img2 = people_images[person2][0]
        
        impostor_pairs.append({
            'person1': person1,
            'person2': person2,
            'image1': img1,
            'image2': img2,
            'pair_type': 'impostor',
            'expected': False
        })

print(f"  Total impostor pairs: {len(impostor_pairs)}")

all_pairs = genuine_pairs + impostor_pairs
random.shuffle(all_pairs) 

print("\n" + "="*60)
print("PAIR GENERATION SUMMARY")
print("="*60)
print(f"Total genuine pairs: {len(genuine_pairs)}")
print(f"Total impostor pairs: {len(impostor_pairs)}")
print(f"Total pairs to test: {len(all_pairs)}")
print(f"\nThis represents:")
print(f"  - All possible same-person comparisons")
print(f"  - Balanced sample of different-person comparisons")

df_pairs = pd.DataFrame(all_pairs)
df_pairs.to_csv('test_pairs_database.csv', index=False)
print(f"\n✓ Pairs saved to 'test_pairs_database.csv'")