import pandas as pd
from deepface import DeepFace
import os
from collections import defaultdict
import random

# Load your database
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

# Generate test pairs (500 genuine, 500 impostor)
def generate_test_pairs(people_images, num_genuine=500, num_impostor=500):
    people_with_multiple = [p for p in people_images.keys() if len(people_images[p]) >= 2]
    
    genuine_pairs = []
    impostor_pairs = []
    
    # Genuine pairs
    while len(genuine_pairs) < num_genuine:
        person = random.choice(people_with_multiple)
        if len(people_images[person]) >= 2:
            img1, img2 = random.sample(people_images[person], 2)
            genuine_pairs.append({
                'image1': img1,
                'image2': img2,
                'pair_type': 'genuine',
                'expected': True
            })
    
    # Impostor pairs
    all_people = list(people_images.keys())
    while len(impostor_pairs) < num_impostor:
        person1, person2 = random.sample(all_people, 2)
        img1 = random.choice(people_images[person1])
        img2 = random.choice(people_images[person2])
        impostor_pairs.append({
            'image1': img1,
            'image2': img2,
            'pair_type': 'impostor',
            'expected': False
        })
    
    return genuine_pairs + impostor_pairs

print("Generating test pairs...")
test_pairs = generate_test_pairs(people_images)
print(f"✓ Generated {len(test_pairs)} pairs")

# Test different models with MULTIPLE thresholds
models_to_test = {
    'Facenet': [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'ArcFace': [0.5, 0.6, 0.68, 0.7, 0.8],
    'VGG-Face': [0.4, 0.5, 0.6, 0.7, 0.8]
}

all_results = []

for model_name, thresholds in models_to_test.items():
    print(f"\n{'='*60}")
    print(f"Testing {model_name}")
    print(f"{'='*60}")
    
    # First, run verification to get distances
    print("Running verifications to get distances...")
    distances = []
    
    for i, pair in enumerate(test_pairs):
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{len(test_pairs)}...", end='\r')
        
        try:
            result = DeepFace.verify(
                img1_path=pair['image1'],
                img2_path=pair['image2'],
                model_name=model_name,
                distance_metric='cosine',
                enforce_detection=False
            )
            
            distances.append({
                'pair_type': pair['pair_type'],
                'expected': pair['expected'],
                'distance': result['distance']
            })
        
        except Exception as e:
            continue
    
    df_distances = pd.DataFrame(distances)
    
    # Now test different thresholds on the SAME distances
    print(f"\n\nTesting {len(thresholds)} different thresholds...")
    
    for threshold in thresholds:
        # Apply threshold manually
        df_test = df_distances.copy()
        df_test['verified'] = df_test['distance'] < threshold
        df_test['correct'] = (df_test['verified'] == df_test['expected'])
        
        # Calculate metrics
        total_tested = len(df_test)
        correct_count = df_test['correct'].sum()
        accuracy = (correct_count / total_tested) * 100
        
        genuine_df = df_test[df_test['pair_type'] == 'genuine']
        impostor_df = df_test[df_test['pair_type'] == 'impostor']
        
        false_rejections = genuine_df[genuine_df['verified'] == False].shape[0]
        frr = (false_rejections / len(genuine_df)) * 100 if len(genuine_df) > 0 else 0
        
        false_acceptances = impostor_df[impostor_df['verified'] == True].shape[0]
        far = (false_acceptances / len(impostor_df)) * 100 if len(impostor_df) > 0 else 0
        
        all_results.append({
            'model': model_name,
            'threshold': threshold,
            'total_pairs': total_tested,
            'accuracy': accuracy,
            'far': far,
            'frr': frr,
            'false_acceptances': false_acceptances,
            'false_rejections': false_rejections
        })
        
        print(f"  Threshold {threshold:.2f}: Acc={accuracy:.1f}%, FAR={far:.1f}%, FRR={frr:.1f}%")

# Save results
df_results = pd.DataFrame(all_results)
df_results.to_csv('threshold_tuning_results.csv', index=False)
print(f"\n✓ Saved results to 'threshold_tuning_results.csv'")

# Find best threshold for each model
print("\n" + "="*60)
print("BEST THRESHOLDS BY MODEL")
print("="*60)

for model in df_results['model'].unique():
    model_data = df_results[df_results['model'] == model]
    
    # Best by accuracy
    best_acc = model_data.loc[model_data['accuracy'].idxmax()]
    
    # Best balanced (minimize |FAR - FRR|)
    model_data['balance_score'] = abs(model_data['far'] - model_data['frr'])
    best_balanced = model_data.loc[model_data['balance_score'].idxmin()]
    
    print(f"\n{model}:")
    print(f"  Best Accuracy: threshold={best_acc['threshold']:.2f}")
    print(f"    Accuracy={best_acc['accuracy']:.2f}%, FAR={best_acc['far']:.2f}%, FRR={best_acc['frr']:.2f}%")
    print(f"  Best Balanced (FAR≈FRR): threshold={best_balanced['threshold']:.2f}")
    print(f"    Accuracy={best_balanced['accuracy']:.2f}%, FAR={best_balanced['far']:.2f}%, FRR={best_balanced['frr']:.2f}%")

print("\n" + "="*60)
print("COMPLETE!")
print("="*60)