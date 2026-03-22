# =======================================
#   FEATURE IMPORTANCE ANALYSIS SCRIPT
# =======================================

"""
Standalone script to analyze feature importance after training.
Run this after main.py to validate which features are contributing most.

Usage:
    python src/feature_importance_analysis.py
"""

import pandas as pd
import numpy as np
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from config_loader import load_config
from model_training import ModelTrainer
from feature_validation import FeatureValidator
from text_preprocessing import TextPreprocessor
from feature_extraction import FeatureExtractor
from text_vectorization import TextVectorizer


def main():
    print("="*80)
    print(" FEATURE IMPORTANCE ANALYSIS")
    print("="*80)

    # Load config
    config = load_config()

    # Load dataset
    print(f"\n[1] Loading dataset from: {config.dataset_path}")
    df = pd.read_csv(config.dataset_path)
    print(f"    Dataset shape: {df.shape}")

    # Prepare data (same as training pipeline)
    print("\n[2] Preprocessing and feature extraction...")
    text_col = config.text_column
    target_col = config.target_column

    pre = TextPreprocessor(df, text_col=text_col)
    df_clean = pre.preprocess()

    extractor = FeatureExtractor(df_clean, config=config)
    df_features = extractor.run()

    # Vectorization
    vec = TextVectorizer(df_features, config=config)
    vec.vectorize_text()
    X = vec.add_extra_features()
    y = df_features[target_col]

    # Get ALL feature names (TF-IDF + extra features)
    tfidf_features = vec.vectorizer.get_feature_names_out().tolist()
    extra_feature_names = config.extra_features
    feature_names = tfidf_features + extra_feature_names

    print(f"    Total features: {X.shape[1]}")
    print(f"    TF-IDF features: {len(tfidf_features)}")
    print(f"    Extra features: {len(extra_feature_names)}")
    print(f"    Feature names length: {len(feature_names)}")

    # Verify lengths match
    if X.shape[1] != len(feature_names):
        print(f"\n⚠ ERROR: Feature mismatch!")
        print(f"   Matrix columns: {X.shape[1]}")
        print(f"   Feature names: {len(feature_names)}")
        return

    # Run feature validation (FAST version for large datasets)
    print("\n[3] Running Feature Validation Tests (Fast Mode)...")
    print("-"*80)

    validator = FeatureValidator(X, y, feature_names, config=config)

    # Only run fast tests (skip expensive ones)
    print("\n[Fast Test 1: Model-based Importance]")
    print("This is the fastest test - using small sample...")

    # Sample for speed (use only 10k samples)
    sample_size = min(10000, X.shape[0])
    indices = np.random.choice(X.shape[0], sample_size, replace=False)

    # Convert sparse matrix to CSR for efficient indexing
    from scipy.sparse import issparse
    if issparse(X):
        X = X.tocsr()  # Convert to CSR format for row indexing

    X_sample = X[indices]
    y_sample = y.iloc[indices] if hasattr(y, 'iloc') else y[indices]

    validator_fast = FeatureValidator(X_sample, y_sample, feature_names, config)
    model_results = validator_fast.model_based_importance(top_k=30)

    # Test 2: ANOVA (also on sample)
    print("\n[Fast Test 2: ANOVA F-test]")
    anova_results = validator_fast.univariate_statistical_test(test_type='anova', top_k=30)

    # Skip expensive tests for large datasets
    print("\n[Skipping expensive tests: Mutual Information, Ablation, Incremental]")
    print("These tests take too long on 53k samples. Use model-based importance instead.")

    # Store results
    validator.results['model_importance'] = model_results
    validator.results['univariate_anova'] = anova_results

    # Generate comprehensive report
    print("\n[7] Generating Reports...")
    print("-"*80)
    validator.generate_report(output_dir='outputs/feature_validation')

    # ===== SUMMARY ANALYSIS =====
    print("\n" + "="*80)
    print(" SUMMARY: FEATURE UTILITY ASSESSMENT (Fast Mode)")
    print("="*80)

    # Top 10 features by model importance
    print("\n✓ Top 10 Features (Model Coefficients):")
    for idx, row in model_results.head(10).iterrows():
        print(f"   {idx+1:2d}. {row['feature']:40s} Importance: {row['importance']:.4f}")

    # Top 10 by ANOVA
    print("\n✓ Top 10 Features (ANOVA F-score):")
    for idx, row in anova_results.head(10).iterrows():
        print(f"   {idx+1:2d}. {row['feature']:40s} F-score: {row['score']:.4f}")

    # Identify handcrafted features in top performers
    print("\n✓ Handcrafted Features in Top 30 (by Model Importance):")
    top_30_features = set(model_results.head(30)['feature'].tolist())
    handcrafted_in_top = [f for f in config.extra_features if f in top_30_features]

    if handcrafted_in_top:
        for feat in handcrafted_in_top:
            rank = model_results[model_results['feature'] == feat].index[0] + 1
            importance = model_results[model_results['feature'] == feat]['importance'].values[0]
            print(f"   #{rank:3d}. {feat:30s} (Importance: {importance:.4f})")
    else:
        print("   None found in top 30")

    # Recommendations
    print("\n" + "="*80)
    print(" RECOMMENDATIONS")
    print("="*80)

    # Check if new features are useful
    new_features = ['word_count', 'vader_sentiment', 'negation_ratio'] + \
               [f'topic_{i}' for i in [2, 4, 5]]


    useful_new = []
    for feat in new_features:
        if feat in top_30_features:
            useful_new.append(feat)

    if useful_new:
        print(f"\n✓ {len(useful_new)}/{len(new_features)} new features are in top 30:")
        for feat in useful_new:
            print(f"   - {feat}")
    else:
        print(f"\n✗ None of the {len(new_features)} new features made it to top 30")
        print("   Consider removing them to reduce dimensionality.")

    # Overall assessment
    print("\n" + "-"*80)
    if len(useful_new) >= len(new_features) * 0.3:
        print("✓ VERDICT: New features are USEFUL. Keep them.")
    else:
        print("✗ VERDICT: New features provide LIMITED utility. Consider removal.")

    print("\n[✓] Feature importance analysis complete!")
    print(f"    Reports saved to: outputs/feature_validation/")
    print("="*80)


if __name__ == "__main__":
    main()
