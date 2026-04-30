import os
import random
from collections import defaultdict
from deepface import DeepFace
import pandas as pd
import time
from datetime import datetime

base_folder = "lfw_full_dataset"
models_to_test = ['VGG-Face', 'ArcFace', 'Facenet', 'Facenet512', 'OpenFace']
num_tests_per_model = 10
num_genuine_pairs = 500
num_impostor_pairs = 500

print(f"Models to test: {models_to_test}")
print(f"Tests per model: {num_tests_per_model}")
print(f"Pairs per test: {num_genuine_pairs + num_impostor_pairs}")


print("\nLoading image database...")
people_images = defaultdict(list)

for person_folder in os.listdir(base_folder):
    person_path = os.path.join(base_folder, person_folder)
    if os.path.isdir(person_path):
        person_name = person_folder.replace("_", " ")
        for image_file in os.listdir(person_path):
            if image_file.endswith('.jpg'):
                image_path = os.path.join(person_path, image_file)
                people_images[person_name].append(image_path)

total_people = len(people_images)
total_images = sum(len(imgs) for imgs in people_images.values())
print(f"✓ Loaded {total_people} people with {total_images} total images")

def generate_test_pairs(people_images, num_genuine, num_impostor):
    """Generate random test pairs from the dataset"""
    
    all_people = list(people_images.keys())
    
    people_with_multiple = [p for p in all_people if len(people_images[p]) >= 2]
    
    genuine_pairs = []
    impostor_pairs = []
    
    attempts = 0
    max_attempts = num_genuine * 3
    
    while len(genuine_pairs) < num_genuine and attempts < max_attempts:
        attempts += 1
        person = random.choice(people_with_multiple)
        
        if len(people_images[person]) >= 2:
            img1, img2 = random.sample(people_images[person], 2)
            
            pair_key = tuple(sorted([img1, img2]))
            if pair_key not in [tuple(sorted([p['image1'], p['image2']])) for p in genuine_pairs]:
                genuine_pairs.append({
                    'person1': person,
                    'person2': person,
                    'image1': img1,
                    'image2': img2,
                    'pair_type': 'genuine',
                    'expected': True
                })
    
    attempts = 0
    max_attempts = num_impostor * 3
    
    while len(impostor_pairs) < num_impostor and attempts < max_attempts:
        attempts += 1
        person1, person2 = random.sample(all_people, 2)
        
        img1 = random.choice(people_images[person1])
        img2 = random.choice(people_images[person2])
        
        pair_key = tuple(sorted([img1, img2]))
        if pair_key not in [tuple(sorted([p['image1'], p['image2']])) for p in impostor_pairs]:
            impostor_pairs.append({
                'person1': person1,
                'person2': person2,
                'image1': img1,
                'image2': img2,
                'pair_type': 'impostor',
                'expected': False
            })
    
    all_pairs = genuine_pairs + impostor_pairs
    random.shuffle(all_pairs)
    
    return all_pairs

all_model_results = []
all_failed_pairs = []

for model_name in models_to_test:
    print("\n" + "="*60)
    print(f"TESTING MODEL: {model_name}")
    print("="*60)
    
    model_start_time = datetime.now()
    
    for test_num in range(1, num_tests_per_model + 1):
        print(f"\n--- Test {test_num}/{num_tests_per_model} ---")
        
        test_pairs = generate_test_pairs(people_images, num_genuine_pairs, num_impostor_pairs)
        print(f"Generated {len(test_pairs)} pairs ({num_genuine_pairs} genuine, {num_impostor_pairs} impostor)")
        
        results = []
        skipped = 0
        
        test_start = datetime.now()
        
        for i, pair in enumerate(test_pairs):
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i+1}/{len(test_pairs)} pairs...", end='\r')
            
            try:
                result = DeepFace.verify(
                    img1_path=pair['image1'],
                    img2_path=pair['image2'],
                    model_name=model_name,
                    distance_metric='cosine',
                    enforce_detection=False
                )
                
                verified = result['verified']
                distance = result['distance']
                correct = (verified == pair['expected'])
                
                result_data = {
                    'model': model_name,
                    'test_number': test_num,
                    'pair_index': i,
                    'person1': pair['person1'],
                    'person2': pair['person2'],
                    'image1': pair['image1'],
                    'image2': pair['image2'],
                    'pair_type': pair['pair_type'],
                    'expected': pair['expected'],
                    'verified': verified,
                    'distance': distance,
                    'correct': correct
                }
                
                results.append(result_data)
                
                if not correct:
                    all_failed_pairs.append(result_data)
                
            except Exception as e:
                skipped += 1
                print(f"\n  ✗ Skipped pair {i+1}: {str(e)[:50]}...")
            
            time.sleep(0.02)
        
        if results:
            df_test = pd.DataFrame(results)
            
            total_tested = len(df_test)
            correct_count = df_test['correct'].sum()
            accuracy = (correct_count / total_tested) * 100
            
            genuine_df = df_test[df_test['pair_type'] == 'genuine']
            impostor_df = df_test[df_test['pair_type'] == 'impostor']
            
            false_rejections = genuine_df[genuine_df['verified'] == False].shape[0]
            frr = (false_rejections / len(genuine_df)) * 100 if len(genuine_df) > 0 else 0
            
            false_acceptances = impostor_df[impostor_df['verified'] == True].shape[0]
            far = (false_acceptances / len(impostor_df)) * 100 if len(impostor_df) > 0 else 0
            
            test_duration = (datetime.now() - test_start).total_seconds()
            
            all_model_results.append({
                'model': model_name,
                'test_number': test_num,
                'total_pairs': total_tested,
                'skipped_pairs': skipped,
                'correct_matches': correct_count,
                'accuracy': accuracy,
                'genuine_pairs': len(genuine_df),
                'genuine_correct': genuine_df['correct'].sum(),
                'false_rejections': false_rejections,
                'frr': frr,
                'impostor_pairs': len(impostor_df),
                'impostor_correct': impostor_df['correct'].sum(),
                'false_acceptances': false_acceptances,
                'far': far,
                'test_duration_seconds': test_duration
            })
            
            print(f"\n  Results: Accuracy={accuracy:.2f}% | FAR={far:.2f}% | FRR={frr:.2f}% | Time={test_duration:.1f}s")
        
        if results:
            df_test.to_csv(f'detailed_results_{model_name.replace("-", "_")}_{test_num}.csv', index=False)
    
    model_duration = (datetime.now() - model_start_time).total_seconds() / 60
    print(f"\n✓ {model_name} completed in {model_duration:.1f} minutes")

print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

df_summary = pd.DataFrame(all_model_results)
df_summary.to_csv('model_comparison_summary.csv', index=False)
print("✓ Summary saved to 'model_comparison_summary.csv'")

df_failed = pd.DataFrame(all_failed_pairs)
df_failed.to_csv('all_failed_pairs.csv', index=False)
print("✓ Failed pairs saved to 'all_failed_pairs.csv'")

print("\n" + "="*60)
print("OVERALL SUMMARY BY MODEL")
print("="*60)

for model in models_to_test:
    model_df = df_summary[df_summary['model'] == model]
    
    avg_accuracy = model_df['accuracy'].mean()
    avg_far = model_df['far'].mean()
    avg_frr = model_df['frr'].mean()
    
    print(f"\n{model}:")
    print(f"  Average Accuracy: {avg_accuracy:.2f}%")
    print(f"  Average FAR: {avg_far:.2f}%")
    print(f"  Average FRR: {avg_frr:.2f}%")

print("\n" + "="*60)
print("ALL TESTS COMPLETE!")
print("="*60)