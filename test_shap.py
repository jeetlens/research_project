"""
Standalone script to test SHAP analysis on trained model
This version loads the full pipeline and regenerates test data.
"""
import joblib
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))

from src.shap_analysis import SHAPAnalyzer
from src.config_loader import load_config
from src.text_preprocessing import TextPreprocessor
from src.feature_extraction import FeatureExtractor
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix
import pickle

# Load configuration
config = load_config()

print("[TEST] Loading dataset and regenerating features...")
df = pd.read_csv(config.dataset_path)
print(f"[TEST] Dataset loaded: {df.shape[0]} rows")

# Preprocess
preprocessor = TextPreprocessor(df, text_col=config.text_column)
df = preprocessor.preprocess()

# Split data (same way as training)
# Use 'clean_text' column after preprocessing
X = df['clean_text']
y = df[config.target_column]

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=config.test_size,
    random_state=config.random_state,
    stratify=y if config.get('split.stratify', True) else None
)

print(f"[TEST] Test split: {len(X_test)} samples")

# Load saved artifacts
model_dir = config.get('output.model_dir', 'src/saved_models')
if not os.path.exists(model_dir):
    if os.path.exists('src/saved_models'):
        model_dir = 'src/saved_models'

print(f"\n[TEST] Loading model from {model_dir}...")

try:
    # Load model
    if os.path.exists(os.path.join(model_dir, 'svm_model.pkl')):
        model = joblib.load(os.path.join(model_dir, 'svm_model.pkl'))
        print(f"[TEST] Loaded SVM model")
    elif os.path.exists(os.path.join(model_dir, 'logistic_model.pkl')):
        model = joblib.load(os.path.join(model_dir, 'logistic_model.pkl'))
        print(f"[TEST] Loaded Logistic Regression model")
    else:
        raise FileNotFoundError("No model file found")

    # Load vectorizer
    with open(os.path.join(model_dir, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
    print(f"[TEST] Loaded vectorizer")

    # Load scaler
    with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    print(f"[TEST] Loaded scaler")

    # Load artifacts for feature names
    with open(os.path.join(model_dir, 'artifacts.pkl'), 'rb') as f:
        artifacts = pickle.load(f)
    feature_names = artifacts['feature_names']
    extra_features_used = artifacts.get('extra_features', [])
    print(f"[TEST] Loaded feature names: {len(feature_names)} features")
    print(f"[TEST] Extra features used: {extra_features_used}")

except Exception as e:
    print(f"\n[ERROR] Could not load model artifacts: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Regenerate features for test data
print("\n[TEST] Regenerating features for test set...")

# Convert X_test to DataFrame for feature extraction
X_test_df = X_test.to_frame(name='clean_text')
X_test_df = X_test_df.reset_index(drop=True)

# Extract handcrafted features
feature_extractor = FeatureExtractor(X_test_df, config=config)
X_test_with_features = feature_extractor.run()

# Get only the extra feature columns (not the text columns)
extra_feature_cols = [col for col in X_test_with_features.columns
                      if col not in ['statement', 'clean_text', 'status']]

X_test_extra = X_test_with_features[extra_feature_cols]

# Keep only features that were used during training
if extra_features_used:
    # Filter to only features that exist in both
    available_features = [f for f in extra_features_used if f in X_test_extra.columns]
    X_test_extra = X_test_extra[available_features]
    print(f"[TEST] Extracted {len(available_features)} handcrafted features")
else:
    # No extra features used
    X_test_extra = X_test_extra[[]]  # Empty dataframe with same index
    print(f"[TEST] No extra features used")

# TF-IDF transform
X_test_tfidf = vectorizer.transform(X_test)
print(f"[TEST] TF-IDF features: {X_test_tfidf.shape}")

# Combine features
if X_test_extra.shape[1] > 0:
    X_test_combined = hstack([X_test_tfidf, csr_matrix(X_test_extra.values)])
else:
    X_test_combined = X_test_tfidf

print(f"[TEST] Combined features: {X_test_combined.shape}")

# Scale features
X_test_final = scaler.transform(X_test_combined)
print(f"[TEST] Scaled features: {X_test_final.shape}")

# Verify feature count matches
if X_test_final.shape[1] != len(feature_names):
    print(f"[WARNING] Feature mismatch: data has {X_test_final.shape[1]} features, but feature_names has {len(feature_names)}")
    print("[WARNING] This may cause issues with SHAP visualization")

print(f"\n[TEST] Model loaded: {type(model).__name__}")
print(f"[TEST] Test data shape: {X_test_final.shape}")
print(f"[TEST] Number of classes: {len(model.classes_)}")
print(f"[TEST] Classes: {model.classes_}")

# Initialize SHAP analyzer
print("\n[TEST] Initializing SHAP Analyzer...")
shap_analyzer = SHAPAnalyzer(
    model=model,
    X=X_test_final,
    feature_names=feature_names,
    config=config
)

# Compute SHAP values
print("[TEST] Computing SHAP values (this may take a minute)...")
X_sample, shap_values = shap_analyzer.compute()

print(f"[TEST] SHAP values computed for {X_sample.shape[0]} samples")
print(f"[TEST] SHAP values type: {type(shap_values)}")
if isinstance(shap_values, list):
    print(f"[TEST] SHAP values per class: {[sv.shape for sv in shap_values]}")
else:
    print(f"[TEST] SHAP values shape: {shap_values.shape}")

# Test 1: Global Feature Importance
print("\n" + "="*60)
print("[TEST 1] Generating Global Feature Importance Plot...")
print("="*60)
try:
    shap_analyzer.global_feature_importance(shap_values, X_sample)
    print("[✓] Global importance plot generated successfully")
except Exception as e:
    print(f"[✗] Error: {e}")
    import traceback
    traceback.print_exc()

# Test 2: Class-wise Importance
print("\n" + "="*60)
print("[TEST 2] Generating Class-wise Importance Plots...")
print("="*60)
try:
    shap_analyzer.class_wise_importance(shap_values, X_sample)
    print("[✓] Class-wise plots generated successfully")
except Exception as e:
    print(f"[✗] Error: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Dependency Plot for single feature
print("\n" + "="*60)
print("[TEST 3] Generating Dependency Plot for 'negation_ratio'...")
print("="*60)
try:
    shap_analyzer.dependency_plot(shap_values, X_sample, 'negation_ratio')
    print("[✓] Dependency plot generated successfully")
except Exception as e:
    print(f"[✗] Error: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Check if other handcrafted features exist
print("\n" + "="*60)
print("[TEST 4] Testing Other Handcrafted Features...")
print("="*60)
handcrafted_features = [
    'word_count',
    'lexical_diversity',
    'first_person_ratio',
    'absolutist_ratio',
    'negation_ratio',
    'vader_sentiment',
    'topic_2',
    'topic_4',
    'topic_5'
]

available_features = [f for f in handcrafted_features if f in feature_names]
missing_features = [f for f in handcrafted_features if f not in feature_names]

print(f"[TEST] Available handcrafted features: {available_features}")
if missing_features:
    print(f"[TEST] Missing features: {missing_features}")

# Optional: Generate dependency plots for all available handcrafted features
print("\n" + "="*60)
print("[TEST 5] Generating Dependency Plots for All Handcrafted Features...")
print("="*60)
if available_features:
    try:
        shap_analyzer.multiple_dependency_plots(
            shap_values,
            X_sample,
            feature_list=available_features[:3]  # Test first 3 to save time
        )
        print(f"[✓] Generated dependency plots for {min(3, len(available_features))} features")
    except Exception as e:
        print(f"[✗] Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print("[!] No handcrafted features found in model")

print("\n" + "="*60)
print("[TEST] SHAP Analysis Test Complete!")
print("="*60)
print(f"\nCheck outputs in: {config.get('output.shap_outputs_dir', 'src/shap_outputs/')}")
