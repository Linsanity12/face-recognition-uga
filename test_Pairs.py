from deepface import DeepFace
import pandas as pd
import time
import os
from datetime import datetime

# Load the pairs
print("Loading test pairs...")
df_pairs = pd.read_csv('test_pairs_database.csv')
all_pairs = df_pairs.to_dict('records')

print(f"Total pairs to test: {len(all_pairs)}")

# Check if we have previous progress
results_file = 'verification_results_progress.csv'
if os.path.exists(results_file):
    print(f"\n⚠ Found existing progress file: {results_file}")
    response = input("Resume from previous progress? (y/n): ")
    if response.lower() == 'y':
        existing_results = pd.read_csv(results_file)
        processed_pairs = set(existing_results['pair_index'].values)
        results = existing_results.to_dict('records')
        print(f"Resuming from pair {len(processed_pairs)}/{len(all_pairs)}")
    else:
        processed_pairs = set()
        results = []
else:
    processed_pairs = set()
    results = []

skipped_pairs = []
start_time = datetime.now()

print("\n" + "="*60)
print("STARTING VERIFICATION TEST")
print("="*60)
print(f"Model: ArcFace")
print(f"Start time: {start_time.strftime('%H:%M:%S')}")
print("="*60)

# Process each pair
for i, pair in enumerate(all_pairs):
    # Skip if already processed
    if i in processed_pairs:
        continue
    
    # Progress update every 100 pairs
    if i % 100 == 0:
        elapsed = (datetime.now() - start_time).total_seconds()
        pairs_done = len(results)
        if pairs_done > 0:
            rate = pairs_done / elapsed
            remaining = len(all_pairs) - pairs_done
            eta_seconds = remaining / rate
            eta_minutes = eta_seconds / 60
            
            print(f"\nProgress: {pairs_done}/{len(all_pairs)} pairs "
                  f"({(pairs_done/len(all_pairs)*100):.1f}%) | "
                  f"ETA: {eta_minutes:.1f} min")
    
    # Show current pair
    if i % 10 == 0:
        print(f"Testing pair {i+1}/{len(all_pairs)}...", end='\r')
    
    try:
        result = DeepFace.verify(
            img1_path=pair['image1'],
            img2_path=pair['image2'],
            model_name='ArcFace',
            distance_metric='cosine',
            enforce_detection=False
        )
        
        verified = result['verified']
        distance = result['distance']
        
        results.append({
            'pair_index': i,
            'person1': pair['person1'],
            'person2': pair['person2'],
            'image1': pair['image1'],
            'image2': pair['image2'],
            'pair_type': pair['pair_type'],
            'expected': pair['expected'],
            'verified': verified,
            'distance': distance,
            'correct': (verified == pair['expected'])
        })
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n✗ Pair {i+1} SKIPPED: {error_msg[:50]}...")
        
        skipped_pairs.append({
            'pair_index': i,
            'person1': pair['person1'],
            'person2': pair['person2'],
            'image1': pair['image1'],
            'image2': pair['image2'],
            'pair_type': pair['pair_type'],
            'error': error_msg
        })
    
    # Save progress every 500 pairs
    if len(results) % 500 == 0 and len(results) > 0:
        df_temp = pd.DataFrame(results)
        df_temp.to_csv(results_file, index=False)
        print(f"\n💾 Progress saved ({len(results)} pairs)")
    
    # Small delay to prevent system overload
    time.sleep(0.05)

# Final save
print("\n\n" + "="*60)
print("TEST COMPLETE!")
print("="*60)

df_results = pd.DataFrame(results)
df_results.to_csv('verification_results_final.csv', index=False)
print(f"✓ Final results saved to 'verification_results_final.csv'")

if skipped_pairs:
    df_skipped = pd.DataFrame(skipped_pairs)
    df_skipped.to_csv('skipped_pairs_final.csv', index=False)
    print(f"✓ Skipped pairs saved to 'skipped_pairs_final.csv'")

# Calculate metrics
total_tested = len(results)
total_skipped = len(skipped_pairs)
total_correct = df_results['correct'].sum()
accuracy = (total_correct / total_tested) * 100

genuine_df = df_results[df_results['pair_type'] == 'genuine']
impostor_df = df_results[df_results['pair_type'] == 'impostor']

# False Rejection Rate (FRR)
false_rejections = genuine_df[genuine_df['verified'] == False].shape[0]
frr = (false_rejections / len(genuine_df)) * 100 if len(genuine_df) > 0 else 0

# False Acceptance Rate (FAR)
false_acceptances = impostor_df[impostor_df['verified'] == True].shape[0]
far = (false_acceptances / len(impostor_df)) * 100 if len(impostor_df) > 0 else 0

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print(f"Total pairs tested: {total_tested:,}")
print(f"Total pairs skipped: {total_skipped}")
print(f"\nOverall Accuracy: {accuracy:.2f}%")
print(f"Correct matches: {total_correct:,}/{total_tested:,}")
print(f"\nGenuine Pairs (same person): {len(genuine_df):,}")
print(f"  Correctly verified: {genuine_df['correct'].sum():,}")
print(f"  False Rejection Rate (FRR): {frr:.2f}%")
print(f"\nImpostor Pairs (different people): {len(impostor_df):,}")
print(f"  Correctly rejected: {impostor_df['correct'].sum():,}")
print(f"  False Acceptance Rate (FAR): {far:.2f}%")

end_time = datetime.now()
duration = (end_time - start_time).total_seconds() / 60
print(f"\nTotal time: {duration:.1f} minutes")
print("="*60)
