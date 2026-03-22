"""
Misclassified Samples Extractor for Mental Health Classification
Extracts and analyzes samples where the model made incorrect predictions.
Useful for understanding model limitations and improving feature engineering.
"""

import numpy as np
import pandas as pd
import joblib
import pickle
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config_loader import load_config


class MisclassifiedSamplesAnalyzer:
    """
    Extract and analyze misclassified samples with detailed feature information.
    """

    def __init__(self, X_original, X_clean, y_true, y_pred, feature_df=None,
                 vectorizer=None, X_tfidf=None, config=None):
        """
        Initialize analyzer with test data and predictions.

        Args:
            X_original: Original text before preprocessing
            X_clean: Cleaned text after preprocessing
            y_true: True labels
            y_pred: Predicted labels
            feature_df: DataFrame with extracted features (negation_ratio, word_count, etc.)
            vectorizer: Fitted TF-IDF vectorizer
            X_tfidf: TF-IDF transformed data (sparse matrix)
            config: Configuration object
        """
        self.X_original = np.array(X_original) if not isinstance(X_original, np.ndarray) else X_original
        self.X_clean = np.array(X_clean) if not isinstance(X_clean, np.ndarray) else X_clean
        self.y_true = np.array(y_true) if not isinstance(y_true, np.ndarray) else y_true
        self.y_pred = np.array(y_pred) if not isinstance(y_pred, np.ndarray) else y_pred
        self.feature_df = feature_df
        self.vectorizer = vectorizer
        self.X_tfidf = X_tfidf
        self.config = config if config else load_config()

        # Identify misclassified indices
        self.misclassified_mask = self.y_true != self.y_pred
        self.misclassified_indices = np.where(self.misclassified_mask)[0]

        print(f"[MISC] Total samples: {len(self.y_true)}")
        print(f"[MISC] Misclassified: {len(self.misclassified_indices)} ({len(self.misclassified_indices)/len(self.y_true)*100:.1f}%)")

    def extract_top_tfidf_words(self, sample_idx, top_n=10):
        """
        Extract top N TF-IDF words for a given sample.

        Args:
            sample_idx: Index of the sample
            top_n: Number of top words to extract

        Returns:
            String of comma-separated top words with scores
        """
        if self.vectorizer is None or self.X_tfidf is None:
            return "N/A"

        try:
            # Get TF-IDF vector for this sample
            tfidf_vector = self.X_tfidf[sample_idx].toarray().flatten()

            # Get feature names
            feature_names = self.vectorizer.get_feature_names_out()

            # Get top N indices
            top_indices = tfidf_vector.argsort()[-top_n:][::-1]

            # Filter out zero values
            top_words = []
            for idx in top_indices:
                score = tfidf_vector[idx]
                if score > 0:
                    word = feature_names[idx]
                    top_words.append(f"{word}({score:.3f})")

            return ", ".join(top_words) if top_words else "N/A"

        except Exception as e:
            return f"Error: {str(e)}"

    def create_misclassified_dataframe(self, include_tfidf=True, top_n_words=10):
        """
        Create a comprehensive DataFrame of misclassified samples.

        Args:
            include_tfidf: Whether to include top TF-IDF words
            top_n_words: Number of top TF-IDF words per sample

        Returns:
            DataFrame with misclassified samples and their features
        """
        data = []

        for idx in self.misclassified_indices:
            sample_data = {
                'sample_id': idx,
                'original_text': self.X_original[idx],
                'clean_text': self.X_clean[idx],
                'true_label': self.y_true[idx],
                'predicted_label': self.y_pred[idx],
                'text_length': len(str(self.X_original[idx])),
                'clean_text_length': len(str(self.X_clean[idx])),
            }

            # Add extracted features if available
            if self.feature_df is not None:
                # Get features for this sample
                feature_cols = [col for col in self.feature_df.columns
                              if col not in ['statement', 'clean_text', 'status']]

                for col in feature_cols:
                    try:
                        sample_data[col] = self.feature_df.iloc[idx][col]
                    except (KeyError, IndexError):
                        sample_data[col] = np.nan

            # Add top TF-IDF words if requested
            if include_tfidf:
                sample_data['top_tfidf_words'] = self.extract_top_tfidf_words(idx, top_n_words)

            data.append(sample_data)

        df = pd.DataFrame(data)

        # Sort by true_label, then predicted_label for easier analysis
        df = df.sort_values(['true_label', 'predicted_label'])

        return df

    def get_confusion_specific_samples(self, true_class, predicted_class, max_samples=10):
        """
        Get samples for a specific confusion pair (e.g., Anxiety misclassified as Stress).

        Args:
            true_class: The true class label
            predicted_class: The predicted class label
            max_samples: Maximum number of samples to return

        Returns:
            DataFrame with samples for this specific confusion
        """
        # Filter misclassified samples for this specific pair
        mask = (self.y_true == true_class) & (self.y_pred == predicted_class)
        indices = np.where(mask)[0]

        if len(indices) == 0:
            print(f"[MISC] No samples found for {true_class} → {predicted_class}")
            return pd.DataFrame()

        print(f"[MISC] Found {len(indices)} samples for {true_class} → {predicted_class}")

        # Limit to max_samples
        if len(indices) > max_samples:
            indices = np.random.choice(indices, max_samples, replace=False)

        # Create DataFrame for these samples
        data = []
        for idx in indices:
            sample_data = {
                'sample_id': idx,
                'original_text': self.X_original[idx],
                'clean_text': self.X_clean[idx],
                'true_label': self.y_true[idx],
                'predicted_label': self.y_pred[idx],
            }

            # Add features if available
            if self.feature_df is not None:
                feature_cols = ['word_count', 'negation_ratio', 'vader_sentiment',
                              'topic_2', 'topic_4', 'topic_5']
                for col in feature_cols:
                    if col in self.feature_df.columns:
                        try:
                            sample_data[col] = self.feature_df.iloc[idx][col]
                        except (KeyError, IndexError):
                            sample_data[col] = np.nan

            # Add top TF-IDF words
            if self.vectorizer is not None:
                sample_data['top_tfidf_words'] = self.extract_top_tfidf_words(idx, 5)

            data.append(sample_data)

        return pd.DataFrame(data)

    def generate_error_patterns_report(self):
        """
        Generate a text report highlighting common patterns in misclassified samples.

        Returns:
            String with error pattern analysis
        """
        df = self.create_misclassified_dataframe(include_tfidf=False)

        report = []
        report.append("="*80)
        report.append("MISCLASSIFIED SAMPLES - ERROR PATTERN ANALYSIS")
        report.append("="*80)
        report.append("")

        # Overall statistics
        report.append(f"Total misclassified: {len(df)} samples")
        report.append("")

        # Per-confusion-pair statistics
        report.append("MISCLASSIFICATION BREAKDOWN:")
        report.append("-"*80)

        confusion_pairs = df.groupby(['true_label', 'predicted_label']).size().sort_values(ascending=False)

        for (true_label, pred_label), count in confusion_pairs.items():
            pct = (count / len(df)) * 100
            report.append(f"  {true_label:15s} → {pred_label:15s} : {count:4d} samples ({pct:5.1f}%)")

        report.append("")

        # Feature statistics for misclassified samples (if available)
        if self.feature_df is not None:
            report.append("FEATURE STATISTICS (Misclassified Samples Only):")
            report.append("-"*80)

            numeric_features = ['word_count', 'negation_ratio', 'vader_sentiment']
            available_features = [f for f in numeric_features if f in df.columns]

            if available_features:
                for feature in available_features:
                    if feature in df.columns:
                        mean_val = df[feature].mean()
                        std_val = df[feature].std()
                        report.append(f"  {feature:20s}: mean={mean_val:8.4f}, std={std_val:8.4f}")
            else:
                report.append("  No numeric features available")

            report.append("")

        # Text length analysis
        if 'text_length' in df.columns:
            report.append("TEXT LENGTH ANALYSIS:")
            report.append("-"*80)
            report.append(f"  Original text - Mean: {df['text_length'].mean():.1f}, "
                         f"Median: {df['text_length'].median():.1f}")
            report.append(f"  Clean text    - Mean: {df['clean_text_length'].mean():.1f}, "
                         f"Median: {df['clean_text_length'].median():.1f}")
            report.append("")

        report.append("="*80)

        return "\n".join(report)

    def save_analysis(self, output_dir=None):
        """
        Save all misclassified samples and analysis to files.

        Args:
            output_dir: Directory to save outputs
        """
        if output_dir is None:
            output_dir = self.config.get('output.outputs_dir', 'src/outputs')
            output_dir = os.path.join(output_dir, 'error_analysis')

        os.makedirs(output_dir, exist_ok=True)

        print("\n[MISC] Generating misclassified samples analysis...")

        # 1. Save full misclassified samples CSV
        df_full = self.create_misclassified_dataframe(include_tfidf=True, top_n_words=10)
        full_path = os.path.join(output_dir, 'misclassified_samples.csv')
        df_full.to_csv(full_path, index=False, encoding='utf-8')
        print(f"[MISC] Saved misclassified samples → {full_path}")

        # 2. Save compact version (without TF-IDF for easier viewing)
        df_compact = self.create_misclassified_dataframe(include_tfidf=False)
        compact_path = os.path.join(output_dir, 'misclassified_samples_compact.csv')
        df_compact.to_csv(compact_path, index=False, encoding='utf-8')
        print(f"[MISC] Saved compact samples → {compact_path}")

        # 3. Save error patterns report
        report = self.generate_error_patterns_report()
        report_path = os.path.join(output_dir, 'error_patterns_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"[MISC] Saved error patterns report → {report_path}")

        # 4. Save per-confusion-pair examples (top confusions only)
        confusion_pairs = df_full.groupby(['true_label', 'predicted_label']).size().sort_values(ascending=False).head(5)

        examples_dir = os.path.join(output_dir, 'confusion_examples')
        os.makedirs(examples_dir, exist_ok=True)

        for (true_label, pred_label), count in confusion_pairs.items():
            examples_df = self.get_confusion_specific_samples(true_label, pred_label, max_samples=10)
            if not examples_df.empty:
                filename = f"{true_label}_to_{pred_label}.csv"
                filepath = os.path.join(examples_dir, filename)
                examples_df.to_csv(filepath, index=False, encoding='utf-8')
                print(f"[MISC] Saved examples → {filepath}")

        # Print report to console
        print("\n" + report)

        print(f"\n[MISC] ✓ All misclassified samples saved to: {output_dir}")


def analyze_misclassified_from_model(model_path=None, output_dir=None):
    """
    Load a saved model and generate misclassified samples analysis.

    Args:
        model_path: Path to saved model directory
        output_dir: Directory to save analysis outputs
    """
    config = load_config()

    # Determine model directory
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

    print(f"[MISC] Loading model from {model_path}...")

    # Load model and artifacts
    if os.path.exists(os.path.join(model_path, 'svm_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'svm_model.pkl'))
        print(f"[MISC] Loaded SVM model")
    elif os.path.exists(os.path.join(model_path, 'logistic_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'logistic_model.pkl'))
        print(f"[MISC] Loaded Logistic Regression model")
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

    print("[MISC] Loading dataset and regenerating test set...")
    df = pd.read_csv(config.dataset_path)

    # Keep original text
    X_original = df[config.text_column].copy()
    y_all = df[config.target_column].copy()

    # Preprocess
    preprocessor = TextPreprocessor(df, text_col=config.text_column)
    df = preprocessor.preprocess()

    X_clean = df['clean_text']
    y = df[config.target_column]

    # Split to get test set
    X_orig_train, X_orig_test, X_clean_train, X_clean_test, _, y_test = train_test_split(
        X_original, X_clean, y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y if config.get('split.stratify', True) else None
    )

    print(f"[MISC] Test set: {len(X_clean_test)} samples")

    # Extract features
    X_test_df = X_clean_test.to_frame(name='clean_text').reset_index(drop=True)
    feature_extractor = FeatureExtractor(X_test_df, config=config)
    X_test_with_features = feature_extractor.run()

    # Get feature columns
    extra_feature_cols = [col for col in X_test_with_features.columns
                          if col not in ['statement', 'clean_text', 'status']]
    X_test_extra = X_test_with_features[extra_feature_cols]

    # Filter to features used during training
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

    print(f"[MISC] Generating predictions...")
    y_pred = model.predict(X_test_final)

    # Create analyzer
    analyzer = MisclassifiedSamplesAnalyzer(
        X_original=X_orig_test.values,
        X_clean=X_clean_test.values,
        y_true=y_test.values,
        y_pred=y_pred,
        feature_df=X_test_with_features,
        vectorizer=vectorizer,
        X_tfidf=X_test_tfidf,
        config=config
    )

    analyzer.save_analysis(output_dir=output_dir)

    return analyzer


if __name__ == "__main__":
    """
    Run misclassified samples analysis from command line.

    Usage:
        python src/error_analysis/misclassified_samples.py
    """
    import argparse

    parser = argparse.ArgumentParser(description='Extract and analyze misclassified samples')
    parser.add_argument('--model-dir', type=str, default=None,
                       help='Path to saved model directory')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory to save analysis outputs')

    args = parser.parse_args()

    analyzer = analyze_misclassified_from_model(
        model_path=args.model_dir,
        output_dir=args.output_dir
    )
