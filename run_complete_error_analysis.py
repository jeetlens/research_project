"""
Complete Error Analysis Suite
Runs all error analysis modules: confusion matrix, misclassified samples, SHAP, and error categories.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.error_analysis.confusion_matrix_analysis import analyze_from_saved_model as analyze_confusion
from src.error_analysis.misclassified_samples import analyze_misclassified_from_model
from src.error_analysis.shap_misclassified import analyze_shap_misclassified_from_model
from src.error_analysis.error_categories import analyze_error_categories_from_model

if __name__ == "__main__":
    print("="*80)
    print("COMPLETE ERROR ANALYSIS SUITE")
    print("="*80)
    print()

    # Run confusion matrix analysis
    print("\n[1/4] Running Confusion Matrix Analysis...")
    print("-"*80)
    analyzer1 = analyze_confusion()

    # Run misclassified samples analysis
    print("\n[2/4] Running Misclassified Samples Analysis...")
    print("-"*80)
    analyzer2 = analyze_misclassified_from_model()

    # Run SHAP analysis on misclassified samples
    print("\n[3/4] Running SHAP Analysis on Misclassified Samples...")
    print("-"*80)
    analyzer3 = analyze_shap_misclassified_from_model(n_force_plots=15)

    # Run error category analysis
    print("\n[4/4] Running Error Category Analysis...")
    print("-"*80)
    analyzer4 = analyze_error_categories_from_model()

    print("\n" + "="*80)
    print("✓ COMPLETE ERROR ANALYSIS FINISHED")
    print("="*80)
    print("\nAll outputs saved to: src/outputs/error_analysis/")
    print("\nGenerated Artifacts:")
    print("\n  1. Confusion Matrix Analysis:")
    print("    • confusion_matrix_counts.png")
    print("    • confusion_matrix_normalized.png")
    print("    • top_misclassifications.png")
    print("    • per_class_metrics.csv")
    print("    • misclassification_pairs.csv")
    print("    • error_analysis_summary.txt")
    print("\n  2. Misclassified Samples:")
    print("    • misclassified_samples.csv (full with TF-IDF)")
    print("    • misclassified_samples_compact.csv")
    print("    • error_patterns_report.txt")
    print("    • confusion_examples/*.csv (per-pair examples)")
    print("\n  3. SHAP Analysis (Misclassified):")
    print("    • shap_summary_misclassified.png")
    print("    • shap_handcrafted_features.png")
    print("    • force_plots/*.png (15 waterfall plots)")
    print("    • feature_contribution_analysis.csv")
    print("    • feature_insights_report.txt")
    print("\n  4. Error Category Analysis:")
    print("    • error_categories.csv")
    print("    • error_category_distribution.png")
    print("    • error_category_report.txt")
    print("    • errors_short_text.csv")
    print("    • errors_negation.csv")
    print("    • errors_topic_misalignment.csv")
    print("    • errors_class_overlap.csv")
    print()


