"""
Error Category Analysis
Automatically categorizes errors into scientific failure modes.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.error_analysis.error_categories import analyze_error_categories_from_model

if __name__ == "__main__":
    print("="*80)
    print("ERROR CATEGORY ANALYSIS")
    print("="*80)

    analyzer = analyze_error_categories_from_model()

    print("\n✓ Analysis complete!")
    print("\nGenerated files:")
    print("  • error_categories.csv - All errors with categories")
    print("  • error_category_distribution.png - Visual breakdown")
    print("  • error_category_report.txt - Detailed statistics")
    print("  • errors_short_text.csv - Short text failures")
    print("  • errors_negation.csv - Negation confusion errors")
    print("  • errors_topic_misalignment.csv - Topic-based errors")
    print("  • errors_class_overlap.csv - Overlapping class errors")
