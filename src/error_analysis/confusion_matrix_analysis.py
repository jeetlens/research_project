"""
Detailed Confusion Matrix Analysis for Mental Health Classification
Analyzes classification errors, identifies hardest classes, and dominant misclassifications.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import pickle
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config_loader import load_config


class ConfusionMatrixAnalyzer:
    """
    Comprehensive confusion matrix analysis for multi-class mental health classification.
    """

    def __init__(self, model, y_true, y_pred, class_names, config=None):
        """
        Initialize analyzer with predictions and ground truth.

        Args:
            model: Trained classifier
            y_true: True labels (array-like)
            y_pred: Predicted labels (array-like)
            class_names: List of class names in order
            config: Configuration object (optional)
        """
        self.model = model
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.class_names = class_names
        self.config = config if config else load_config()

        # Compute confusion matrices
        self.cm = confusion_matrix(y_true, y_pred, labels=class_names)
        self.cm_normalized = confusion_matrix(y_true, y_pred, labels=class_names, normalize='true')

    def plot_confusion_matrix(self, normalize=False, save_path=None, figsize=(12, 10)):
        """
        Generate and save detailed confusion matrix visualization.

        Args:
            normalize: If True, show normalized (percentage) values
            save_path: Path to save figure
            figsize: Figure size (width, height)
        """
        cm_to_plot = self.cm_normalized if normalize else self.cm

        plt.figure(figsize=figsize)

        # Create heatmap
        sns.heatmap(
            cm_to_plot,
            annot=True,
            fmt='.2%' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Percentage' if normalize else 'Count'},
            linewidths=0.5,
            linecolor='gray'
        )

        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        title = 'Normalized Confusion Matrix (%)' if normalize else 'Confusion Matrix (Counts)'
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[CM] Saved confusion matrix → {save_path}")

        plt.close()

    def compute_per_class_metrics(self):
        """
        Compute per-class error rates, precision, recall, F1.

        Returns:
            DataFrame with per-class metrics
        """
        from sklearn.metrics import precision_recall_fscore_support

        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, labels=self.class_names, zero_division=0
        )

        # Calculate error rate (1 - recall)
        error_rate = 1 - recall

        # Calculate correct predictions per class
        correct = np.diag(self.cm)
        total = self.cm.sum(axis=1)
        accuracy_per_class = correct / total

        metrics_df = pd.DataFrame({
            'Class': self.class_names,
            'Support': support,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Accuracy': accuracy_per_class,
            'Error_Rate': error_rate
        })

        # Sort by error rate (hardest classes first)
        metrics_df = metrics_df.sort_values('Error_Rate', ascending=False)

        return metrics_df

    def identify_dominant_misclassifications(self, top_k=10):
        """
        Identify the most common misclassification pairs.

        Args:
            top_k: Number of top misclassification pairs to return

        Returns:
            DataFrame with dominant misclassification pairs
        """
        misclassifications = []

        for i, true_class in enumerate(self.class_names):
            for j, pred_class in enumerate(self.class_names):
                if i != j:  # Exclude diagonal (correct predictions)
                    count = self.cm[i, j]
                    if count > 0:
                        # Percentage of true_class misclassified as pred_class
                        total_true = self.cm[i, :].sum()
                        percentage = (count / total_true) * 100

                        misclassifications.append({
                            'True_Class': true_class,
                            'Predicted_As': pred_class,
                            'Count': count,
                            'Percentage': percentage,
                            'Description': f"{true_class} → {pred_class}"
                        })

        # Create DataFrame and sort by count
        misc_df = pd.DataFrame(misclassifications)
        misc_df = misc_df.sort_values('Count', ascending=False).head(top_k)

        return misc_df

    def plot_misclassification_pairs(self, top_k=10, save_path=None):
        """
        Visualize top misclassification pairs as a bar chart.

        Args:
            top_k: Number of top pairs to show
            save_path: Path to save figure
        """
        misc_df = self.identify_dominant_misclassifications(top_k)

        plt.figure(figsize=(12, 6))

        # Create color map based on percentage
        colors = plt.cm.Reds(misc_df['Percentage'] / misc_df['Percentage'].max())

        bars = plt.barh(misc_df['Description'], misc_df['Count'], color=colors)

        # Add percentage labels on bars
        for i, (idx, row) in enumerate(misc_df.iterrows()):
            plt.text(
                row['Count'] + 5,
                i,
                f"{row['Percentage']:.1f}%",
                va='center',
                fontsize=9
            )

        plt.xlabel('Number of Misclassifications', fontsize=12, fontweight='bold')
        plt.ylabel('Misclassification Pair', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_k} Misclassification Pairs', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[CM] Saved misclassification pairs → {save_path}")

        plt.close()

    def generate_error_summary(self):
        """
        Generate a comprehensive text summary of classification errors.

        Returns:
            String with detailed error analysis
        """
        metrics_df = self.compute_per_class_metrics()
        misc_df = self.identify_dominant_misclassifications(top_k=10)

        summary = []
        summary.append("="*80)
        summary.append("CONFUSION MATRIX ERROR ANALYSIS")
        summary.append("="*80)
        summary.append("")

        # Overall accuracy
        overall_acc = np.diag(self.cm).sum() / self.cm.sum()
        summary.append(f"Overall Accuracy: {overall_acc:.2%}")
        summary.append("")

        # Hardest class to classify
        hardest_class = metrics_df.iloc[0]
        summary.append("HARDEST CLASS TO CLASSIFY:")
        summary.append(f"  → {hardest_class['Class']}")
        summary.append(f"     Error Rate: {hardest_class['Error_Rate']:.2%}")
        summary.append(f"     F1-Score: {hardest_class['F1-Score']:.4f}")
        summary.append(f"     Support: {int(hardest_class['Support'])} samples")
        summary.append("")

        # Easiest class to classify
        easiest_class = metrics_df.iloc[-1]
        summary.append("EASIEST CLASS TO CLASSIFY:")
        summary.append(f"  → {easiest_class['Class']}")
        summary.append(f"     Error Rate: {easiest_class['Error_Rate']:.2%}")
        summary.append(f"     F1-Score: {easiest_class['F1-Score']:.4f}")
        summary.append(f"     Support: {int(easiest_class['Support'])} samples")
        summary.append("")

        # Per-class breakdown
        summary.append("PER-CLASS PERFORMANCE (sorted by error rate):")
        summary.append("-"*80)
        for _, row in metrics_df.iterrows():
            summary.append(f"  {row['Class']:20s} | Error: {row['Error_Rate']:6.2%} | "
                          f"F1: {row['F1-Score']:.4f} | Support: {int(row['Support']):5d}")
        summary.append("")

        # Dominant misclassifications
        summary.append("TOP 10 MISCLASSIFICATION PAIRS:")
        summary.append("-"*80)
        for i, (_, row) in enumerate(misc_df.iterrows(), 1):
            summary.append(f"  {i:2d}. {row['True_Class']:15s} → {row['Predicted_As']:15s} | "
                          f"{row['Count']:4d} errors ({row['Percentage']:5.1f}%)")
        summary.append("")

        # Class confusion insights
        summary.append("CLASS CONFUSION INSIGHTS:")
        summary.append("-"*80)

        # Find classes that are most commonly confused with each other (bidirectional)
        confusion_pairs = {}
        for _, row in misc_df.iterrows():
            pair = tuple(sorted([row['True_Class'], row['Predicted_As']]))
            if pair not in confusion_pairs:
                confusion_pairs[pair] = 0
            confusion_pairs[pair] += row['Count']

        # Sort by total confusion
        sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:5]

        summary.append("  Most confused class pairs (bidirectional):")
        for i, (pair, count) in enumerate(sorted_pairs, 1):
            summary.append(f"    {i}. {pair[0]} ↔ {pair[1]}: {count} total confusions")

        summary.append("")
        summary.append("="*80)

        return "\n".join(summary)

    def save_analysis_report(self, output_dir=None):
        """
        Generate and save all analysis artifacts.

        Args:
            output_dir: Directory to save all outputs
        """
        if output_dir is None:
            output_dir = self.config.get('output.outputs_dir', 'src/outputs')
            output_dir = os.path.join(output_dir, 'error_analysis')

        os.makedirs(output_dir, exist_ok=True)

        print("\n[CM] Generating confusion matrix analysis...")

        # 1. Plot raw confusion matrix
        self.plot_confusion_matrix(
            normalize=False,
            save_path=os.path.join(output_dir, 'confusion_matrix_counts.png')
        )

        # 2. Plot normalized confusion matrix
        self.plot_confusion_matrix(
            normalize=True,
            save_path=os.path.join(output_dir, 'confusion_matrix_normalized.png')
        )

        # 3. Plot misclassification pairs
        self.plot_misclassification_pairs(
            top_k=10,
            save_path=os.path.join(output_dir, 'top_misclassifications.png')
        )

        # 4. Save per-class metrics CSV
        metrics_df = self.compute_per_class_metrics()
        metrics_path = os.path.join(output_dir, 'per_class_metrics.csv')
        metrics_df.to_csv(metrics_path, index=False)
        print(f"[CM] Saved per-class metrics → {metrics_path}")

        # 5. Save misclassification pairs CSV
        misc_df = self.identify_dominant_misclassifications(top_k=20)
        misc_path = os.path.join(output_dir, 'misclassification_pairs.csv')
        misc_df.to_csv(misc_path, index=False)
        print(f"[CM] Saved misclassification pairs → {misc_path}")

        # 6. Save text summary
        summary = self.generate_error_summary()
        summary_path = os.path.join(output_dir, 'error_analysis_summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"[CM] Saved error summary → {summary_path}")

        # Print summary to console
        print("\n" + summary)

        print(f"\n[CM] ✓ All analysis artifacts saved to: {output_dir}")


def analyze_from_saved_model(model_path=None, output_dir=None):
    """
    Load a saved model and generate confusion matrix analysis.

    Args:
        model_path: Path to saved model directory
        output_dir: Directory to save analysis outputs
    """
    config = load_config()

    # Determine model directory
    if model_path is None:
        model_path = config.get('output.model_dir', 'src/saved_models')

        # Try multiple path options to find the model
        possible_paths = [
            model_path,
            'src/saved_models',
            '../../src/saved_models',  # From error_analysis dir
            os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'saved_models'),
            os.path.join(os.path.dirname(__file__), '..', 'saved_models'),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break
        else:
            # Last resort: find from project root
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(script_dir))
            model_path = os.path.join(project_root, 'src', 'saved_models')

    print(f"[CM] Loading model from {model_path}...")

    # Load model
    if os.path.exists(os.path.join(model_path, 'svm_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'svm_model.pkl'))
        print(f"[CM] Loaded SVM model")
    elif os.path.exists(os.path.join(model_path, 'logistic_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'logistic_model.pkl'))
        print(f"[CM] Loaded Logistic Regression model")
    else:
        raise FileNotFoundError("No model file found")

    # Load preprocessing artifacts
    with open(os.path.join(model_path, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)

    with open(os.path.join(model_path, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)

    with open(os.path.join(model_path, 'artifacts.pkl'), 'rb') as f:
        artifacts = pickle.load(f)

    print(f"[CM] Model classes: {model.classes_}")

    # Need to regenerate test data - similar to test_shap.py
    from src.text_preprocessing import TextPreprocessor
    from src.feature_extraction import FeatureExtractor
    from sklearn.model_selection import train_test_split
    from scipy.sparse import hstack, csr_matrix

    print("[CM] Loading dataset and regenerating test set...")
    df = pd.read_csv(config.dataset_path)

    # Preprocess
    preprocessor = TextPreprocessor(df, text_col=config.text_column)
    df = preprocessor.preprocess()

    # Split data
    X = df['clean_text']
    y = df[config.target_column]

    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y if config.get('split.stratify', True) else None
    )

    print(f"[CM] Test set: {len(X_test)} samples")

    # Extract features
    X_test_df = X_test.to_frame(name='clean_text').reset_index(drop=True)
    feature_extractor = FeatureExtractor(X_test_df, config=config)
    X_test_with_features = feature_extractor.run()

    extra_feature_cols = [col for col in X_test_with_features.columns
                          if col not in ['statement', 'clean_text', 'status']]
    X_test_extra = X_test_with_features[extra_feature_cols]

    # Filter to features used during training
    extra_features_used = artifacts.get('extra_features', [])
    if extra_features_used:
        available_features = [f for f in extra_features_used if f in X_test_extra.columns]
        X_test_extra = X_test_extra[available_features]

    # Vectorize and combine
    X_test_tfidf = vectorizer.transform(X_test)

    if X_test_extra.shape[1] > 0:
        X_test_combined = hstack([X_test_tfidf, csr_matrix(X_test_extra.values)])
    else:
        X_test_combined = X_test_tfidf

    # Scale
    X_test_final = scaler.transform(X_test_combined)

    print(f"[CM] Generating predictions...")
    y_pred = model.predict(X_test_final)

    print(f"[CM] Predictions generated: {len(y_pred)} samples")

    # Create analyzer and generate report
    analyzer = ConfusionMatrixAnalyzer(
        model=model,
        y_true=y_test,
        y_pred=y_pred,
        class_names=model.classes_,
        config=config
    )

    analyzer.save_analysis_report(output_dir=output_dir)

    return analyzer


if __name__ == "__main__":
    """
    Run confusion matrix analysis from command line.

    Usage:
        python src/error_analysis/confusion_matrix_analysis.py
    """
    import argparse

    parser = argparse.ArgumentParser(description='Generate detailed confusion matrix analysis')
    parser.add_argument('--model-dir', type=str, default=None,
                       help='Path to saved model directory')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory to save analysis outputs')

    args = parser.parse_args()

    analyzer = analyze_from_saved_model(
        model_path=args.model_dir,
        output_dir=args.output_dir
    )
