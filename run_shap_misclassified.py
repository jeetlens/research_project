"""
SHAP Analysis on Misclassified Samples
Analyzes which features drive classification errors.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.error_analysis.shap_misclassified import analyze_shap_misclassified_from_model

if __name__ == "__main__":
    print("="*80)
    print("SHAP ANALYSIS: MISCLASSIFIED SAMPLES")
    print("="*80)

    analyzer = analyze_shap_misclassified_from_model(n_force_plots=15)

    print("\n✓ Analysis complete!")
    print("\nGenerated files:")
    print("  • shap_summary_misclassified.png - SHAP summary (all features)")
    print("  • shap_handcrafted_features.png - 6 handcrafted features only")
    print("  • force_plots/*.png - Individual waterfall plots (15 samples)")
    print("  • feature_contribution_analysis.csv - Feature impact metrics")
    print("  • feature_insights_report.txt - Detailed insights")
