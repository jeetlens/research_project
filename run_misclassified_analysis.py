"""
Quick script to extract and analyze misclassified samples.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.error_analysis.misclassified_samples import analyze_misclassified_from_model

if __name__ == "__main__":
    print("="*80)
    print("MISCLASSIFIED SAMPLES ANALYSIS")
    print("="*80)

    analyzer = analyze_misclassified_from_model()

    print("\n✓ Analysis complete!")
    print("\nGenerated files:")
    print("  • misclassified_samples.csv - Full dataset with TF-IDF words")
    print("  • misclassified_samples_compact.csv - Compact version")
    print("  • error_patterns_report.txt - Statistical analysis")
    print("  • confusion_examples/ - Per-confusion-pair examples")
