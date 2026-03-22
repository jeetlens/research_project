"""
Quick script to run confusion matrix analysis on trained model.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.error_analysis.confusion_matrix_analysis import analyze_from_saved_model

if __name__ == "__main__":
    print("="*80)
    print("CONFUSION MATRIX ANALYSIS")
    print("="*80)

    analyzer = analyze_from_saved_model()

    print("\n✓ Analysis complete!")
    print("\nGenerated files:")
    print("  • confusion_matrix_counts.png - Raw counts")
    print("  • confusion_matrix_normalized.png - Percentages")
    print("  • top_misclassifications.png - Bar chart of top errors")
    print("  • per_class_metrics.csv - Detailed metrics per class")
    print("  • misclassification_pairs.csv - All misclassification pairs")
    print("  • error_analysis_summary.txt - Text summary")
