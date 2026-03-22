# =======================================
#   MAIN PIPELINE EXECUTION WITH SHAP
# =======================================

import pandas as pd
import os

from model_training import ModelTrainer
from shap_analysis import SHAPAnalyzer
from config_loader import load_config

# Load configuration
config = load_config()
config.print_summary()

# Load dataset from config
df = pd.read_csv(config.dataset_path)

# Initialize trainer with config
trainer = ModelTrainer(df, config=config)

# Pipeline
trainer.prepare_data()
trainer.cross_validate_models()
trainer.train_final()

# Evaluate
results = trainer.evaluate()
print("\n" + "="*60)
print(" FINAL TEST RESULTS")
print("="*60)
print(f"Final Test F1-macro: {results['f1_macro']:.4f}")
print("\nClassification Report:\n", results['report'])

# Display per-class F1 scores
f1_scores = trainer.display_per_class_f1()

# Generate confusion matrix (uses config path)
trainer.plot_confusion_matrix()

# Save Model (uses config path)
trainer.save_model()

# ===========================
#   FEATURE COMPARISON (3-Model Analysis)
# ===========================

if config.get('feature_comparison.enabled', False):
    print("\n[Feature Comparison] Running 3-model comparison for research paper...")
    comparison_results = trainer.compare_feature_sets()

# ===========================
#   SHAP ANALYSIS SECTION
# ===========================

if config.get('shap.enabled', True):
    print("\n[SHAP] Generating Explainability Analysis...")

    shap_analyzer = SHAPAnalyzer(
        model=trainer.best_model,
        X=trainer.X_test,
        feature_names=trainer.feature_names,
        config=config
    )

    X_sample, shap_values = shap_analyzer.compute()

    # Global Explanation (uses config path)
    shap_analyzer.global_feature_importance(shap_values, X_sample)

    # Class-wise Explanation (uses config path)
    if config.get('shap.plots.class_wise_importance', True):
        shap_analyzer.class_wise_importance(shap_values, X_sample)

    # Dependency Plots for Feature Interactions (NEW - for research papers)
    if config.get('shap.plots.dependency_plots', True):
        print("\n[SHAP] Generating dependency plots for key features...")

        # Generate dependency plot for negation_ratio (crucial for research)
        shap_analyzer.dependency_plot(shap_values, X_sample, 'negation_ratio')

        # Optional: Generate for all handcrafted features
        # shap_analyzer.multiple_dependency_plots(shap_values, X_sample)

    print("\n[SHAP] Explainability visualizations saved in shap_outputs/")

# ===========================
#   CHECK F1 THRESHOLDS
# ===========================

print("\n" + "="*60)
print(" F1 SCORE VALIDATION")
print("="*60)

# Get thresholds from config
f1_thresholds = config.f1_thresholds
default_threshold = f1_thresholds.get('default', 0.70)

threshold_met = True
for class_name, f1 in f1_scores.items():
    # Check if there's a specific threshold for this class
    target = f1_thresholds.get(class_name, default_threshold)
    status = "✓" if f1 >= target else "✗"
    if f1 < target:
        threshold_met = False

    print(f" [{status}] {class_name:25s} : {f1:.4f} (target: {target:.2f})")

print("="*60)
if threshold_met:
    print(" [✓] All F1 thresholds met!")
else:
    print(" [!] Some classes below target F1 - continue tuning")
print("="*60)

print("\n[✓] Pipeline Completed.")

# ===========================
#   EXAMPLE: PREDICT NEW TEXT
# ===========================

print("\n" + "="*60)
print(" INFERENCE EXAMPLE")
print("="*60)

test_texts = [
    "I feel so hopeless and empty inside, nothing matters anymore",
    "Just finished a great workout! Feeling amazing today",
    "I'm so worried about everything, can't stop thinking about what might go wrong"
]

for text in test_texts:
    result = ModelTrainer.predict_new_text(text, config=config)
    print(f"\nText: {text[:60]}...")
    print(f" Predicted: {result['predicted_class']}")
    if result['confidence']:
        print(f" Confidence: {result['confidence']:.2%}")

print("="*60)
