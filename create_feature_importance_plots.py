#!/usr/bin/env python3
"""
Generate Feature Importance Visualizations
- Plot 1: Top 30 SVM Coefficients (Model Importance)
- Plot 2: Top 30 ANOVA F-scores (Univariate Selection)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

# File paths
MODEL_IMPORTANCE_CSV = "src/outputs/feature_validation/model_importance_results.csv"
ANOVA_CSV = "src/outputs/feature_validation/univariate_anova_results.csv"
OUTPUT_DIR = "outputs/feature_importance_plots"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def identify_feature_type(feature_name):
    """
    Classify feature as TF-IDF or Handcrafted

    Handcrafted features:
    - word_count, vader_sentiment, negation_ratio
    - topic_*, punct_*, modal_ratio, social_ratio, etc.

    TF-IDF features: everything else (unigrams, bigrams)
    """
    handcrafted_keywords = [
        'word_count', 'vader_sentiment', 'negation_ratio',
        'topic_', 'punct_', 'modal_ratio', 'social_ratio',
        'lexical_diversity', 'first_person_ratio',
        'absolutist_ratio', 'neg_emotion_ratio'
    ]

    for keyword in handcrafted_keywords:
        if keyword in feature_name:
            return 'Handcrafted'

    return 'TF-IDF'

def plot_model_importance(top_k=30):
    """
    Plot 1: Top 30 Model Importance (SVM Coefficients)
    - Horizontal bar chart
    - Color-coded: TF-IDF (blue) vs Handcrafted (orange)
    """
    print("\n[Generating Plot 1: Model Importance - Top 30 Coefficients]")

    # Load data
    df = pd.read_csv(MODEL_IMPORTANCE_CSV)

    # Get top 30
    top_df = df.head(top_k).copy()

    # Classify features
    top_df['type'] = top_df['feature'].apply(identify_feature_type)

    # Color mapping
    colors = top_df['type'].map({'TF-IDF': '#3498db', 'Handcrafted': '#e74c3c'})

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 12))

    # Horizontal bar plot (reversed so #1 is at top)
    bars = ax.barh(range(len(top_df)), top_df['importance'].values, color=colors)

    # Set labels
    ax.set_yticks(range(len(top_df)))
    ax.set_yticklabels(top_df['feature'].values, fontsize=9)
    ax.set_xlabel('Absolute SVM Coefficient Magnitude', fontsize=11, fontweight='bold')
    ax.set_title('Feature Importance (Top 30 Coefficients)\nLinear SVM - Multi-Class Average',
                 fontsize=13, fontweight='bold', pad=15)

    # Invert y-axis so rank 1 is at top
    ax.invert_yaxis()

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3498db', label='TF-IDF Features'),
        Patch(facecolor='#e74c3c', label='Handcrafted Features')
    ]
    ax.legend(handles=legend_elements, loc='lower right', frameon=True,
              fontsize=10, title='Feature Type', title_fontsize=10)

    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, top_df['importance'].values)):
        ax.text(val + 0.02, i, f'{val:.2f}',
                va='center', fontsize=7, color='black')

    plt.tight_layout()

    # Save
    output_path = os.path.join(OUTPUT_DIR, 'model_importance_top30.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f" ✓ Saved: {output_path}")

    # Stats
    tfidf_count = (top_df['type'] == 'TF-IDF').sum()
    handcrafted_count = (top_df['type'] == 'Handcrafted').sum()
    print(f"   - TF-IDF features: {tfidf_count}/{top_k}")
    print(f"   - Handcrafted features: {handcrafted_count}/{top_k}")

    plt.close()


def plot_anova_scores(top_k=30):
    """
    Plot 2: Top 30 ANOVA F-scores
    - Horizontal bar chart
    - Color-coded: TF-IDF (blue) vs Handcrafted (orange)
    - Shows which features have strongest univariate relationship with target
    """
    print("\n[Generating Plot 2: ANOVA F-score Ranking - Top 30 Features]")

    # Load data
    df = pd.read_csv(ANOVA_CSV)

    # Get top 30
    top_df = df.head(top_k).copy()

    # Classify features
    top_df['type'] = top_df['feature'].apply(identify_feature_type)

    # Color mapping
    colors = top_df['type'].map({'TF-IDF': '#3498db', 'Handcrafted': '#e74c3c'})

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 12))

    # Horizontal bar plot
    bars = ax.barh(range(len(top_df)), top_df['score'].values, color=colors)

    # Set labels
    ax.set_yticks(range(len(top_df)))
    ax.set_yticklabels(top_df['feature'].values, fontsize=9)
    ax.set_xlabel('ANOVA F-score', fontsize=11, fontweight='bold')
    ax.set_title('Univariate Feature Selection (Top 30 Features)\nANOVA F-test for Classification',
                 fontsize=13, fontweight='bold', pad=15)

    # Invert y-axis
    ax.invert_yaxis()

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3498db', label='TF-IDF Features'),
        Patch(facecolor='#e74c3c', label='Handcrafted Features')
    ]
    ax.legend(handles=legend_elements, loc='lower right', frameon=True,
              fontsize=10, title='Feature Type', title_fontsize=10)

    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, top_df['score'].values)):
        ax.text(val + 5, i, f'{val:.1f}',
                va='center', fontsize=7, color='black')

    plt.tight_layout()

    # Save
    output_path = os.path.join(OUTPUT_DIR, 'anova_f_score_top30.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f" ✓ Saved: {output_path}")

    # Stats
    tfidf_count = (top_df['type'] == 'TF-IDF').sum()
    handcrafted_count = (top_df['type'] == 'Handcrafted').sum()
    print(f"   - TF-IDF features: {tfidf_count}/{top_k}")
    print(f"   - Handcrafted features: {handcrafted_count}/{top_k}")

    # Print handcrafted features in top 30
    handcrafted_feats = top_df[top_df['type'] == 'Handcrafted']['feature'].tolist()
    if handcrafted_feats:
        print(f"   - Handcrafted features present: {', '.join(handcrafted_feats)}")
    else:
        print("   - No handcrafted features in top 30 (TF-IDF dominates)")

    plt.close()


def main():
    """Generate both plots"""
    print("="*70)
    print(" Feature Importance Visualization Generator")
    print("="*70)

    # Check if files exist
    if not os.path.exists(MODEL_IMPORTANCE_CSV):
        print(f"\n✗ Error: {MODEL_IMPORTANCE_CSV} not found!")
        print("  Run feature validation first to generate this file.")
        return

    if not os.path.exists(ANOVA_CSV):
        print(f"\n✗ Error: {ANOVA_CSV} not found!")
        print("  Run feature validation first to generate this file.")
        return

    # Generate plots
    plot_model_importance(top_k=30)
    plot_anova_scores(top_k=30)

    print("\n" + "="*70)
    print(" ✓ All plots generated successfully!")
    print(f" Output directory: {OUTPUT_DIR}/")
    print("="*70)
    print("\nGenerated files:")
    print(f"  1. {OUTPUT_DIR}/model_importance_top30.png")
    print(f"  2. {OUTPUT_DIR}/anova_f_score_top30.png")
    print("\nThese plots show:")
    print("  • Blue bars = TF-IDF features (words/bigrams)")
    print("  • Orange bars = Handcrafted features (linguistic)")
    print("="*70)


if __name__ == "__main__":
    main()
