"""
Error Category Analysis for Mental Health Classification
Automatically categorizes and quantifies different types of classification errors.
Provides scientific breakdown of model failure modes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import joblib
import pickle
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config_loader import load_config


class ErrorCategoryAnalyzer:
    """
    Analyze and categorize classification errors into distinct failure modes.
    """

    def __init__(self, X_original, X_clean, y_true, y_pred, feature_df=None, config=None):
        """
        Initialize error category analyzer.

        Args:
            X_original: Original text before preprocessing
            X_clean: Cleaned text after preprocessing
            y_true: True labels
            y_pred: Predicted labels
            feature_df: DataFrame with extracted features
            config: Configuration object
        """
        self.X_original = np.array(X_original)
        self.X_clean = np.array(X_clean)
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.feature_df = feature_df
        self.config = config if config else load_config()

        # Identify misclassified samples
        self.misclassified_mask = self.y_true != self.y_pred
        self.misclassified_indices = np.where(self.misclassified_mask)[0]

        print(f"[ERROR-CAT] Total samples: {len(self.y_true)}")
        print(f"[ERROR-CAT] Misclassified: {len(self.misclassified_indices)}")

        # Define overlapping class groups
        self.overlapping_classes = {
            'Stress-Anxiety': ['Stress', 'Anxiety'],
            'Bipolar-Manic': ['Bipolar', 'Manic'],
            'Depression-Suicidal': ['Depression', 'Suicidal'],
            'Depression-Normal': ['Depression', 'Normal']
        }

        # Define negation words
        self.negation_words = [
            'not', 'no', 'never', 'neither', 'nobody', 'nothing',
            'nowhere', "n't", "dont", "wont", "cant", "didnt"
        ]

    def detect_short_text_errors(self, word_threshold=4):
        """
        Detect errors caused by short text (low word count).

        Args:
            word_threshold: Texts with <= this many words are considered short

        Returns:
            DataFrame with short text errors
        """
        short_text_errors = []

        for idx in self.misclassified_indices:
            text = str(self.X_clean[idx])
            word_count = len(text.split())

            if word_count <= word_threshold:
                short_text_errors.append({
                    'sample_id': idx,
                    'original_text': self.X_original[idx],
                    'clean_text': text,
                    'word_count': word_count,
                    'true_label': self.y_true[idx],
                    'predicted_label': self.y_pred[idx],
                    'error_category': 'Short Text Failure'
                })

        return pd.DataFrame(short_text_errors)

    def detect_negation_errors(self):
        """
        Detect errors involving negation confusion.

        Returns:
            DataFrame with negation-related errors
        """
        negation_errors = []

        for idx in self.misclassified_indices:
            text = str(self.X_clean[idx]).lower()

            # Check if text contains negation
            has_negation = any(neg_word in text.split() for neg_word in self.negation_words)

            if has_negation:
                # Get negation ratio if available
                negation_ratio = None
                if self.feature_df is not None and 'negation_ratio' in self.feature_df.columns:
                    try:
                        negation_ratio = self.feature_df.iloc[idx]['negation_ratio']
                    except (KeyError, IndexError):
                        pass

                negation_errors.append({
                    'sample_id': idx,
                    'original_text': self.X_original[idx],
                    'clean_text': self.X_clean[idx],
                    'true_label': self.y_true[idx],
                    'predicted_label': self.y_pred[idx],
                    'negation_ratio': negation_ratio,
                    'error_category': 'Negation Confusion'
                })

        return pd.DataFrame(negation_errors)

    def detect_semantic_ambiguity_errors(self, ambiguous_phrases=None):
        """
        Detect errors caused by semantically ambiguous phrases.

        Args:
            ambiguous_phrases: List of ambiguous phrases to check

        Returns:
            DataFrame with semantic ambiguity errors
        """
        if ambiguous_phrases is None:
            ambiguous_phrases = [
                'tired', 'exhausted', 'overwhelmed', 'done',
                'cant take it', 'too much', 'give up',
                'nothing matters', 'whats the point'
            ]

        semantic_errors = []

        for idx in self.misclassified_indices:
            text = str(self.X_clean[idx]).lower()

            # Check if text contains ambiguous phrases
            matched_phrases = [phrase for phrase in ambiguous_phrases if phrase in text]

            if matched_phrases:
                semantic_errors.append({
                    'sample_id': idx,
                    'original_text': self.X_original[idx],
                    'clean_text': self.X_clean[idx],
                    'true_label': self.y_true[idx],
                    'predicted_label': self.y_pred[idx],
                    'ambiguous_phrases': ', '.join(matched_phrases),
                    'error_category': 'Semantic Ambiguity'
                })

        return pd.DataFrame(semantic_errors)

    def detect_topic_misalignment_errors(self, topic_threshold=0.3):
        """
        Detect errors caused by topic feature misalignment.

        Args:
            topic_threshold: Minimum topic score to consider significant

        Returns:
            DataFrame with topic misalignment errors
        """
        if self.feature_df is None:
            print("[ERROR-CAT] Warning: No feature data available for topic analysis")
            return pd.DataFrame()

        # Find topic columns
        topic_cols = [col for col in self.feature_df.columns if col.startswith('topic_')]

        if not topic_cols:
            print("[ERROR-CAT] Warning: No topic features found")
            return pd.DataFrame()

        topic_errors = []

        for idx in self.misclassified_indices:
            try:
                # Get topic values for this sample
                topic_values = {}
                dominant_topic = None
                max_topic_score = 0

                for topic_col in topic_cols:
                    score = self.feature_df.iloc[idx][topic_col]
                    topic_values[topic_col] = score

                    if score > max_topic_score:
                        max_topic_score = score
                        dominant_topic = topic_col

                # If dominant topic is significant, record as potential topic error
                if max_topic_score > topic_threshold:
                    topic_errors.append({
                        'sample_id': idx,
                        'original_text': self.X_original[idx],
                        'clean_text': self.X_clean[idx],
                        'true_label': self.y_true[idx],
                        'predicted_label': self.y_pred[idx],
                        'dominant_topic': dominant_topic,
                        'topic_score': max_topic_score,
                        'error_category': 'Topic Misalignment'
                    })

            except (KeyError, IndexError):
                continue

        return pd.DataFrame(topic_errors)

    def detect_class_overlap_errors(self):
        """
        Detect errors caused by confusion between semantically overlapping classes.

        Returns:
            DataFrame with class overlap errors
        """
        overlap_errors = []

        for idx in self.misclassified_indices:
            true_label = self.y_true[idx]
            pred_label = self.y_pred[idx]

            # Check if this confusion falls into an overlapping group
            for group_name, classes in self.overlapping_classes.items():
                if true_label in classes and pred_label in classes:
                    overlap_errors.append({
                        'sample_id': idx,
                        'original_text': self.X_original[idx],
                        'clean_text': self.X_clean[idx],
                        'true_label': true_label,
                        'predicted_label': pred_label,
                        'overlap_group': group_name,
                        'error_category': 'Class Overlap'
                    })
                    break  # Only count once per sample

        return pd.DataFrame(overlap_errors)

    def categorize_all_errors(self):
        """
        Categorize all misclassified samples into error types.

        Returns:
            DataFrame with all errors categorized
        """
        print("\n[ERROR-CAT] Categorizing errors...")

        # Detect each error category
        short_text_df = self.detect_short_text_errors()
        negation_df = self.detect_negation_errors()
        semantic_df = self.detect_semantic_ambiguity_errors()
        topic_df = self.detect_topic_misalignment_errors()
        overlap_df = self.detect_class_overlap_errors()

        # Track which samples belong to which categories
        error_categories = {}

        for idx in self.misclassified_indices:
            categories = []

            if idx in short_text_df['sample_id'].values:
                categories.append('Short Text Failure')

            if idx in negation_df['sample_id'].values:
                categories.append('Negation Confusion')

            if idx in semantic_df['sample_id'].values:
                categories.append('Semantic Ambiguity')

            if idx in topic_df['sample_id'].values:
                categories.append('Topic Misalignment')

            if idx in overlap_df['sample_id'].values:
                categories.append('Class Overlap')

            # If no specific category, mark as "Other"
            if not categories:
                categories.append('Other/Complex')

            error_categories[idx] = categories

        # Create summary DataFrame
        summary_data = []
        for idx, categories in error_categories.items():
            summary_data.append({
                'sample_id': idx,
                'original_text': self.X_original[idx],
                'clean_text': self.X_clean[idx],
                'true_label': self.y_true[idx],
                'predicted_label': self.y_pred[idx],
                'error_categories': ', '.join(categories),
                'num_categories': len(categories)
            })

        return pd.DataFrame(summary_data)

    def generate_error_statistics(self, categorized_df):
        """
        Generate statistics about error categories.

        Args:
            categorized_df: DataFrame from categorize_all_errors()

        Returns:
            Dictionary with error statistics
        """
        total_errors = len(self.misclassified_indices)

        # Count samples in each category (samples can be in multiple categories)
        category_counts = {
            'Short Text Failure': 0,
            'Negation Confusion': 0,
            'Semantic Ambiguity': 0,
            'Topic Misalignment': 0,
            'Class Overlap': 0,
            'Other/Complex': 0
        }

        for _, row in categorized_df.iterrows():
            categories = row['error_categories'].split(', ')
            for cat in categories:
                if cat in category_counts:
                    category_counts[cat] += 1

        # Calculate percentages
        category_percentages = {
            cat: (count / total_errors) * 100
            for cat, count in category_counts.items()
        }

        stats = {
            'total_errors': total_errors,
            'category_counts': category_counts,
            'category_percentages': category_percentages
        }

        return stats

    def plot_error_category_distribution(self, stats, save_path=None):
        """
        Visualize error category distribution.

        Args:
            stats: Statistics from generate_error_statistics()
            save_path: Path to save figure
        """
        category_percentages = stats['category_percentages']

        # Sort by percentage
        sorted_categories = sorted(category_percentages.items(), key=lambda x: x[1], reverse=True)
        categories = [cat for cat, _ in sorted_categories]
        percentages = [pct for _, pct in sorted_categories]

        plt.figure(figsize=(12, 6))

        colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
        bars = plt.barh(categories, percentages, color=colors)

        # Add percentage labels
        for i, (bar, pct) in enumerate(zip(bars, percentages)):
            plt.text(pct + 1, i, f'{pct:.1f}%', va='center', fontweight='bold')

        plt.xlabel('Percentage of Errors (%)', fontsize=12, fontweight='bold')
        plt.ylabel('Error Category', fontsize=12, fontweight='bold')
        plt.title('Error Category Distribution', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[ERROR-CAT] Saved distribution plot → {save_path}")

        plt.close()

    def generate_error_category_report(self, categorized_df, stats):
        """
        Generate comprehensive text report of error categories.

        Args:
            categorized_df: DataFrame from categorize_all_errors()
            stats: Statistics from generate_error_statistics()

        Returns:
            String with detailed report
        """
        report = []
        report.append("="*80)
        report.append("ERROR CATEGORY ANALYSIS")
        report.append("="*80)
        report.append("")

        total_errors = stats['total_errors']
        report.append(f"Total Misclassified Samples: {total_errors}")
        report.append("")

        # Category breakdown
        report.append("ERROR CATEGORY BREAKDOWN:")
        report.append("-"*80)

        category_percentages = stats['category_percentages']
        category_counts = stats['category_counts']

        # Sort by percentage
        sorted_categories = sorted(category_percentages.items(), key=lambda x: x[1], reverse=True)

        for category, percentage in sorted_categories:
            count = category_counts[category]
            report.append(f"  {category:<30s}: {count:>4d} errors ({percentage:>5.1f}%)")

        report.append("")

        # Key insights
        report.append("KEY INSIGHTS:")
        report.append("-"*80)

        # Find dominant error types
        dominant_category = sorted_categories[0]
        report.append(f"• {dominant_category[1]:.1f}% of errors involve {dominant_category[0]}")

        # Class overlap insight
        overlap_pct = category_percentages.get('Class Overlap', 0)
        report.append(f"• {overlap_pct:.1f}% involve semantically overlapping classes")
        report.append("  (e.g., Stress↔Anxiety, Bipolar↔Manic, Depression↔Suicidal)")

        # Negation insight
        negation_pct = category_percentages.get('Negation Confusion', 0)
        if negation_pct > 0:
            report.append(f"• {negation_pct:.1f}% caused by negation handling mistakes")

        # Topic insight
        topic_pct = category_percentages.get('Topic Misalignment', 0)
        if topic_pct > 0:
            report.append(f"• {topic_pct:.1f}% caused by topic feature misalignment")

        # Short text insight
        short_text_pct = category_percentages.get('Short Text Failure', 0)
        if short_text_pct > 0:
            report.append(f"• {short_text_pct:.1f}% involve very short texts (≤4 words)")

        report.append("")

        # Multi-category errors
        multi_category_errors = categorized_df[categorized_df['num_categories'] > 1]
        multi_pct = (len(multi_category_errors) / total_errors) * 100

        report.append("OVERLAPPING CATEGORIES:")
        report.append("-"*80)
        report.append(f"• {len(multi_category_errors)} errors ({multi_pct:.1f}%) fall into multiple categories")
        report.append("  These represent complex failure cases requiring multiple fixes")
        report.append("")

        # Example errors per category
        report.append("EXAMPLE ERRORS BY CATEGORY:")
        report.append("-"*80)

        for category in ['Short Text Failure', 'Negation Confusion', 'Semantic Ambiguity',
                        'Topic Misalignment', 'Class Overlap']:
            examples = categorized_df[categorized_df['error_categories'].str.contains(category)].head(2)

            if not examples.empty:
                report.append(f"\n{category}:")
                for _, row in examples.iterrows():
                    text = row['clean_text'][:60] + "..." if len(row['clean_text']) > 60 else row['clean_text']
                    report.append(f"  • \"{text}\"")
                    report.append(f"    True: {row['true_label']}, Predicted: {row['predicted_label']}")

        report.append("")
        report.append("="*80)

        return "\n".join(report)

    def save_analysis(self, output_dir=None):
        """
        Generate and save complete error category analysis.

        Args:
            output_dir: Directory to save outputs
        """
        if output_dir is None:
            output_dir = os.path.join(
                self.config.get('output.outputs_dir', 'src/outputs'),
                'error_analysis'
            )

        os.makedirs(output_dir, exist_ok=True)

        print("\n[ERROR-CAT] Generating error category analysis...")

        # 1. Categorize all errors
        categorized_df = self.categorize_all_errors()
        categorized_path = os.path.join(output_dir, 'error_categories.csv')
        categorized_df.to_csv(categorized_path, index=False, encoding='utf-8')
        print(f"[ERROR-CAT] Saved categorized errors → {categorized_path}")

        # 2. Generate statistics
        stats = self.generate_error_statistics(categorized_df)

        # 3. Save individual category DataFrames
        short_text_df = self.detect_short_text_errors()
        if not short_text_df.empty:
            short_text_df.to_csv(
                os.path.join(output_dir, 'errors_short_text.csv'),
                index=False, encoding='utf-8'
            )

        negation_df = self.detect_negation_errors()
        if not negation_df.empty:
            negation_df.to_csv(
                os.path.join(output_dir, 'errors_negation.csv'),
                index=False, encoding='utf-8'
            )

        topic_df = self.detect_topic_misalignment_errors()
        if not topic_df.empty:
            topic_df.to_csv(
                os.path.join(output_dir, 'errors_topic_misalignment.csv'),
                index=False, encoding='utf-8'
            )

        overlap_df = self.detect_class_overlap_errors()
        if not overlap_df.empty:
            overlap_df.to_csv(
                os.path.join(output_dir, 'errors_class_overlap.csv'),
                index=False, encoding='utf-8'
            )

        print(f"[ERROR-CAT] Saved individual category files")

        # 4. Plot distribution
        self.plot_error_category_distribution(
            stats,
            save_path=os.path.join(output_dir, 'error_category_distribution.png')
        )

        # 5. Generate and save report
        report = self.generate_error_category_report(categorized_df, stats)
        report_path = os.path.join(output_dir, 'error_category_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"[ERROR-CAT] Saved category report → {report_path}")

        # Print report to console
        print("\n" + report)

        print(f"\n[ERROR-CAT] ✓ Error category analysis complete: {output_dir}")


def analyze_error_categories_from_model(model_path=None, output_dir=None):
    """
    Load saved model and perform error category analysis.

    Args:
        model_path: Path to saved model directory
        output_dir: Directory to save analysis outputs
    """
    config = load_config()

    # Find model directory
    if model_path is None:
        model_path = config.get('output.model_dir', 'src/saved_models')

        possible_paths = [
            model_path,
            'src/saved_models',
            '../../src/saved_models',
            os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'saved_models'),
            os.path.join(os.path.dirname(__file__), '..', 'saved_models'),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break

    print(f"[ERROR-CAT] Loading model from {model_path}...")

    # Load model and artifacts
    if os.path.exists(os.path.join(model_path, 'svm_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'svm_model.pkl'))
        print(f"[ERROR-CAT] Loaded SVM model")
    elif os.path.exists(os.path.join(model_path, 'logistic_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'logistic_model.pkl'))
        print(f"[ERROR-CAT] Loaded Logistic Regression model")
    else:
        raise FileNotFoundError("No model file found")

    with open(os.path.join(model_path, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)

    with open(os.path.join(model_path, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)

    with open(os.path.join(model_path, 'artifacts.pkl'), 'rb') as f:
        artifacts = pickle.load(f)

    # Regenerate test data
    from src.text_preprocessing import TextPreprocessor
    from src.feature_extraction import FeatureExtractor
    from sklearn.model_selection import train_test_split
    from scipy.sparse import hstack, csr_matrix

    print("[ERROR-CAT] Loading dataset and regenerating test set...")
    df = pd.read_csv(config.dataset_path)

    X_original = df[config.text_column].copy()

    preprocessor = TextPreprocessor(df, text_col=config.text_column)
    df = preprocessor.preprocess()

    X_clean = df['clean_text']
    y = df[config.target_column]

    X_orig_train, X_orig_test, X_clean_train, X_clean_test, _, y_test = train_test_split(
        X_original, X_clean, y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y if config.get('split.stratify', True) else None
    )

    # Extract features
    X_test_df = X_clean_test.to_frame(name='clean_text').reset_index(drop=True)
    feature_extractor = FeatureExtractor(X_test_df, config=config)
    X_test_with_features = feature_extractor.run()

    extra_feature_cols = [col for col in X_test_with_features.columns
                          if col not in ['statement', 'clean_text', 'status']]
    X_test_extra = X_test_with_features[extra_feature_cols]

    extra_features_used = artifacts.get('extra_features', [])
    if extra_features_used:
        available_features = [f for f in extra_features_used if f in X_test_extra.columns]
        X_test_extra = X_test_extra[available_features]

    # Vectorize and combine
    X_test_tfidf = vectorizer.transform(X_clean_test)

    if X_test_extra.shape[1] > 0:
        X_test_combined = hstack([X_test_tfidf, csr_matrix(X_test_extra.values)])
    else:
        X_test_combined = X_test_tfidf

    # Scale
    X_test_final = scaler.transform(X_test_combined)

    # Generate predictions
    print(f"[ERROR-CAT] Generating predictions...")
    y_pred = model.predict(X_test_final)

    # Create analyzer
    analyzer = ErrorCategoryAnalyzer(
        X_original=X_orig_test.values,
        X_clean=X_clean_test.values,
        y_true=y_test.values,
        y_pred=y_pred,
        feature_df=X_test_with_features,
        config=config
    )

    analyzer.save_analysis(output_dir=output_dir)

    return analyzer


if __name__ == "__main__":
    """
    Run error category analysis from command line.

    Usage:
        python src/error_analysis/error_categories.py
    """
    import argparse

    parser = argparse.ArgumentParser(description='Categorize and analyze classification errors')
    parser.add_argument('--model-dir', type=str, default=None,
                       help='Path to saved model directory')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory to save analysis outputs')

    args = parser.parse_args()

    analyzer = analyze_error_categories_from_model(
        model_path=args.model_dir,
        output_dir=args.output_dir
    )
