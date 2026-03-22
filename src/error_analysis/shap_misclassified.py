"""
SHAP Analysis on Misclassified Samples
Analyzes which features contribute to misclassification errors.
Provides insights into why the model makes mistakes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import pickle
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config_loader import load_config


class SHAPMisclassifiedAnalyzer:
    """
    SHAP analysis focused on misclassified samples to understand error patterns.
    """

    def __init__(self, model, X_test, y_true, y_pred, feature_names,
                 X_original=None, X_clean=None, config=None):
        """
        Initialize SHAP analyzer for misclassified samples.

        Args:
            model: Trained classifier
            X_test: Test features (scaled, sparse or dense)
            y_true: True labels
            y_pred: Predicted labels
            feature_names: List of feature names
            X_original: Original text (optional, for visualization)
            X_clean: Clean text (optional, for visualization)
            config: Configuration object
        """
        self.model = model
        self.X_test = X_test
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.feature_names = feature_names
        self.X_original = X_original
        self.X_clean = X_clean
        self.config = config if config else load_config()

        # Identify misclassified samples
        self.misclassified_mask = self.y_true != self.y_pred
        self.misclassified_indices = np.where(self.misclassified_mask)[0]

        # Get misclassified subset
        self.X_misclassified = self.X_test[self.misclassified_indices]

        print(f"[SHAP-MISC] Total samples: {len(self.y_true)}")
        print(f"[SHAP-MISC] Misclassified: {len(self.misclassified_indices)} samples")

        # Compute SHAP values for misclassified samples
        self.shap_values = None
        self.X_sample = None

    def compute_shap_values(self, sample_size=None):
        """
        Compute SHAP values for misclassified samples.

        Args:
            sample_size: Number of samples to use (None = use all misclassified)

        Returns:
            X_sample, shap_values
        """
        if sample_size is None:
            sample_size = min(len(self.misclassified_indices), 500)  # Limit for performance

        # Sample from misclassified if needed
        if sample_size < len(self.misclassified_indices):
            sampled_indices = np.random.choice(
                len(self.misclassified_indices),
                size=sample_size,
                replace=False
            )
            X_to_explain = self.X_misclassified[sampled_indices]
            self.sampled_misc_indices = self.misclassified_indices[sampled_indices]
        else:
            X_to_explain = self.X_misclassified
            self.sampled_misc_indices = self.misclassified_indices

        # Convert to dense if needed
        if hasattr(X_to_explain, 'toarray'):
            X_to_explain = X_to_explain.toarray()

        self.X_sample = X_to_explain

        print(f"[SHAP-MISC] Computing SHAP values for {len(X_to_explain)} misclassified samples...")

        # Use LinearExplainer for linear models
        explainer = shap.LinearExplainer(self.model, X_to_explain)
        self.shap_values = explainer.shap_values(X_to_explain)

        print(f"[SHAP-MISC] SHAP computation complete")

        return self.X_sample, self.shap_values

    def plot_shap_summary(self, save_path=None):
        """
        Generate SHAP summary plot for misclassified samples.

        Args:
            save_path: Path to save figure
        """
        if self.shap_values is None:
            self.compute_shap_values()

        plt.figure(figsize=(12, 8))

        shap.summary_plot(
            self.shap_values,
            self.X_sample,
            feature_names=self.feature_names,
            show=False,
            max_display=20
        )

        plt.title("SHAP Feature Importance (Misclassified Samples Only)",
                 fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[SHAP-MISC] Saved summary plot → {save_path}")

        plt.close()

    def plot_handcrafted_features_only(self, save_path=None):
        """
        Generate SHAP summary plot showing ONLY the 6 handcrafted features.

        Args:
            save_path: Path to save figure
        """
        if self.shap_values is None:
            self.compute_shap_values()

        # Find indices of handcrafted features
        handcrafted_features = [
            'word_count',
            'vader_sentiment',
            'negation_ratio',
            'topic_2',
            'topic_4',
            'topic_5'
        ]

        # Get indices of features that exist
        feature_indices = []
        feature_names_subset = []

        for feat in handcrafted_features:
            if feat in self.feature_names:
                idx = self.feature_names.index(feat)
                feature_indices.append(idx)
                feature_names_subset.append(feat)

        if not feature_indices:
            print("[SHAP-MISC] Warning: No handcrafted features found")
            return

        print(f"[SHAP-MISC] Plotting {len(feature_indices)} handcrafted features")

        # Extract SHAP values for handcrafted features only
        # Handle both 2D (binary) and 3D (multiclass) SHAP values
        if isinstance(self.shap_values, list):
            # List of arrays for multiclass - average across classes
            shap_values_subset = np.mean([sv[:, feature_indices] for sv in self.shap_values], axis=0)
        elif len(self.shap_values.shape) == 3:
            # 3D array (n_samples, n_features, n_classes)
            # Average across classes (axis=2) then select features
            shap_values_subset = np.mean(self.shap_values, axis=2)[:, feature_indices]
        else:
            # 2D array (n_samples, n_features)
            shap_values_subset = self.shap_values[:, feature_indices]

        X_subset = self.X_sample[:, feature_indices]

        plt.figure(figsize=(10, 6))

        shap.summary_plot(
            shap_values_subset,
            X_subset,
            feature_names=feature_names_subset,
            show=False
        )

        plt.title("SHAP Analysis: Handcrafted Features (Misclassified Samples)",
                 fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[SHAP-MISC] Saved handcrafted features plot → {save_path}")

        plt.close()

    def plot_force_plots(self, n_samples=10, save_dir=None):
        """
        Generate SHAP waterfall plots for individual misclassified samples.
        (Waterfall plots work better than force plots for multiclass models)

        Args:
            n_samples: Number of waterfall plots to generate
            save_dir: Directory to save plots
        """
        if self.shap_values is None:
            self.compute_shap_values()

        if save_dir is None:
            save_dir = os.path.join(
                self.config.get('output.outputs_dir', 'src/outputs'),
                'error_analysis',
                'shap_force_plots'
            )

        os.makedirs(save_dir, exist_ok=True)

        # Select random samples
        n_samples = min(n_samples, len(self.X_sample))
        sample_indices = np.random.choice(len(self.X_sample), n_samples, replace=False)

        print(f"[SHAP-MISC] Generating {n_samples} waterfall plots...")

        # Handle multiclass vs binary
        if isinstance(self.shap_values, list):
            # List format - use first class
            shap_vals = self.shap_values[0]
            base_value = 0  # Linear models centered at 0
            print("[SHAP-MISC] Using first class for waterfall plots (multiclass model)")
        elif len(self.shap_values.shape) == 3:
            # 3D array - use first class
            shap_vals = self.shap_values[:, :, 0]
            base_value = 0
            print("[SHAP-MISC] Using first class for waterfall plots (multiclass model)")
        else:
            # 2D array
            shap_vals = self.shap_values
            base_value = 0

        for i, sample_idx in enumerate(sample_indices):
            try:
                # Get original index
                orig_idx = self.sampled_misc_indices[sample_idx]
                true_label = self.y_true[orig_idx]
                pred_label = self.y_pred[orig_idx]

                # Create waterfall plot using SHAP
                plt.figure(figsize=(10, 6))

                # Create explanation object for waterfall plot
                shap_explanation = shap.Explanation(
                    values=shap_vals[sample_idx],
                    base_values=base_value,
                    data=self.X_sample[sample_idx],
                    feature_names=self.feature_names
                )

                # Generate waterfall plot
                shap.plots.waterfall(shap_explanation, show=False, max_display=15)

                # Add title with true/predicted labels
                plt.title(f"Sample {orig_idx}: True={true_label}, Predicted={pred_label}",
                         fontsize=12, fontweight='bold')

                # Save
                save_path = os.path.join(save_dir, f"waterfall_sample_{orig_idx}.png")
                plt.tight_layout()
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()

                print(f"[SHAP-MISC] Saved waterfall plot {i+1}/{n_samples} → {save_path}")

            except Exception as e:
                print(f"[SHAP-MISC] Error generating waterfall plot for sample {sample_idx}: {e}")
                plt.close()
                continue

    def analyze_feature_contribution_to_errors(self):
        """
        Analyze how each handcrafted feature contributes to misclassifications.

        Returns:
            DataFrame with feature error analysis
        """
        if self.shap_values is None:
            self.compute_shap_values()

        # Focus on handcrafted features
        handcrafted_features = [
            'word_count',
            'vader_sentiment',
            'negation_ratio',
            'topic_2',
            'topic_4',
            'topic_5'
        ]

        results = []

        for feat in handcrafted_features:
            if feat not in self.feature_names:
                continue

            feat_idx = self.feature_names.index(feat)

            # Extract SHAP values for this feature
            # Handle both 2D and 3D SHAP values
            if isinstance(self.shap_values, list):
                # List of arrays for multiclass: average absolute impact across classes
                feat_shap = np.mean([np.abs(sv[:, feat_idx]) for sv in self.shap_values], axis=0)
            elif len(self.shap_values.shape) == 3:
                # 3D array (n_samples, n_features, n_classes)
                # Average absolute impact across classes
                feat_shap = np.mean(np.abs(self.shap_values[:, feat_idx, :]), axis=1)
            else:
                # 2D array
                feat_shap = np.abs(self.shap_values[:, feat_idx])

            # Get feature values
            feat_values = self.X_sample[:, feat_idx]

            results.append({
                'Feature': feat,
                'Mean_Abs_SHAP': np.mean(feat_shap),
                'Max_Abs_SHAP': np.max(feat_shap),
                'Mean_Feature_Value': np.mean(feat_values),
                'Std_Feature_Value': np.std(feat_values),
                'High_Impact_Samples': np.sum(feat_shap > np.percentile(feat_shap, 75))
            })

        df = pd.DataFrame(results)
        df = df.sort_values('Mean_Abs_SHAP', ascending=False)

        return df

    def generate_feature_insights_report(self):
        """
        Generate a text report with insights about feature contributions to errors.

        Returns:
            String with detailed insights
        """
        if self.shap_values is None:
            self.compute_shap_values()

        feature_analysis = self.analyze_feature_contribution_to_errors()

        report = []
        report.append("="*80)
        report.append("SHAP ANALYSIS: FEATURE CONTRIBUTIONS TO MISCLASSIFICATION")
        report.append("="*80)
        report.append("")

        report.append(f"Analyzed {len(self.X_sample)} misclassified samples")
        report.append("")

        report.append("HANDCRAFTED FEATURE IMPACT (sorted by mean absolute SHAP):")
        report.append("-"*80)
        report.append(f"{'Feature':<20} {'Mean |SHAP|':<15} {'Max |SHAP|':<15} {'High Impact %':<15}")
        report.append("-"*80)

        for _, row in feature_analysis.iterrows():
            high_impact_pct = (row['High_Impact_Samples'] / len(self.X_sample)) * 100
            report.append(f"{row['Feature']:<20} {row['Mean_Abs_SHAP']:<15.4f} "
                         f"{row['Max_Abs_SHAP']:<15.4f} {high_impact_pct:<15.1f}%")

        report.append("")

        # Key insights
        report.append("KEY INSIGHTS:")
        report.append("-"*80)

        # Most impactful feature
        top_feature = feature_analysis.iloc[0]
        report.append(f"• Most impactful feature: {top_feature['Feature']}")
        report.append(f"  - Average absolute SHAP impact: {top_feature['Mean_Abs_SHAP']:.4f}")
        report.append(f"  - This feature strongly influences {top_feature['High_Impact_Samples']} "
                     f"({top_feature['High_Impact_Samples']/len(self.X_sample)*100:.1f}%) of errors")
        report.append("")

        # Least impactful feature
        least_feature = feature_analysis.iloc[-1]
        report.append(f"• Least impactful feature: {least_feature['Feature']}")
        report.append(f"  - Average absolute SHAP impact: {least_feature['Mean_Abs_SHAP']:.4f}")
        report.append(f"  - May be less useful for classification")
        report.append("")

        # Feature value statistics
        report.append("FEATURE VALUE STATISTICS (Misclassified Samples):")
        report.append("-"*80)
        for _, row in feature_analysis.iterrows():
            report.append(f"• {row['Feature']:<20}: mean={row['Mean_Feature_Value']:>8.4f}, "
                         f"std={row['Std_Feature_Value']:>8.4f}")

        report.append("")
        report.append("="*80)
        report.append("")
        report.append("INTERPRETATION GUIDE:")
        report.append("-"*80)
        report.append("• High Mean |SHAP| = Feature strongly influences predictions")
        report.append("• High Impact % = Feature has strong effect on many misclassifications")
        report.append("• Consider investigating samples where top features have high SHAP values")
        report.append("• Features with low impact may need refinement or removal")
        report.append("="*80)

        return "\n".join(report)

    def save_analysis(self, output_dir=None, n_force_plots=15):
        """
        Generate and save all SHAP analysis artifacts for misclassified samples.

        Args:
            output_dir: Directory to save outputs
            n_force_plots: Number of force plots to generate
        """
        if output_dir is None:
            output_dir = os.path.join(
                self.config.get('output.outputs_dir', 'src/outputs'),
                'error_analysis',
                'shap_misclassified'
            )

        os.makedirs(output_dir, exist_ok=True)

        print("\n[SHAP-MISC] Generating SHAP analysis for misclassified samples...")

        # Compute SHAP values if not already done
        if self.shap_values is None:
            self.compute_shap_values()

        # 1. SHAP summary plot (all features)
        self.plot_shap_summary(
            save_path=os.path.join(output_dir, 'shap_summary_misclassified.png')
        )

        # 2. SHAP summary plot (handcrafted features only)
        self.plot_handcrafted_features_only(
            save_path=os.path.join(output_dir, 'shap_handcrafted_features.png')
        )

        # 3. Force plots
        self.plot_force_plots(
            n_samples=n_force_plots,
            save_dir=os.path.join(output_dir, 'force_plots')
        )

        # 4. Feature contribution analysis (CSV)
        feature_analysis = self.analyze_feature_contribution_to_errors()
        feature_path = os.path.join(output_dir, 'feature_contribution_analysis.csv')
        feature_analysis.to_csv(feature_path, index=False)
        print(f"[SHAP-MISC] Saved feature analysis → {feature_path}")

        # 5. Insights report (TXT)
        insights = self.generate_feature_insights_report()
        insights_path = os.path.join(output_dir, 'feature_insights_report.txt')
        with open(insights_path, 'w', encoding='utf-8') as f:
            f.write(insights)
        print(f"[SHAP-MISC] Saved insights report → {insights_path}")

        # Print insights to console
        print("\n" + insights)

        print(f"\n[SHAP-MISC] ✓ All SHAP analysis saved to: {output_dir}")


def analyze_shap_misclassified_from_model(model_path=None, output_dir=None, n_force_plots=15):
    """
    Load saved model and perform SHAP analysis on misclassified samples.

    Args:
        model_path: Path to saved model directory
        output_dir: Directory to save analysis outputs
        n_force_plots: Number of force plots to generate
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

    print(f"[SHAP-MISC] Loading model from {model_path}...")

    # Load model and artifacts
    if os.path.exists(os.path.join(model_path, 'svm_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'svm_model.pkl'))
        print(f"[SHAP-MISC] Loaded SVM model")
    elif os.path.exists(os.path.join(model_path, 'logistic_model.pkl')):
        model = joblib.load(os.path.join(model_path, 'logistic_model.pkl'))
        print(f"[SHAP-MISC] Loaded Logistic Regression model")
    else:
        raise FileNotFoundError("No model file found")

    with open(os.path.join(model_path, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)

    with open(os.path.join(model_path, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)

    with open(os.path.join(model_path, 'artifacts.pkl'), 'rb') as f:
        artifacts = pickle.load(f)

    feature_names = artifacts['feature_names']

    # Regenerate test data
    from src.text_preprocessing import TextPreprocessor
    from src.feature_extraction import FeatureExtractor
    from sklearn.model_selection import train_test_split
    from scipy.sparse import hstack, csr_matrix

    print("[SHAP-MISC] Loading dataset and regenerating test set...")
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
    print(f"[SHAP-MISC] Generating predictions...")
    y_pred = model.predict(X_test_final)

    # Create SHAP analyzer
    analyzer = SHAPMisclassifiedAnalyzer(
        model=model,
        X_test=X_test_final,
        y_true=y_test.values,
        y_pred=y_pred,
        feature_names=feature_names,
        X_original=X_orig_test.values,
        X_clean=X_clean_test.values,
        config=config
    )

    analyzer.save_analysis(output_dir=output_dir, n_force_plots=n_force_plots)

    return analyzer


if __name__ == "__main__":
    """
    Run SHAP misclassified analysis from command line.

    Usage:
        python src/error_analysis/shap_misclassified.py
    """
    import argparse

    parser = argparse.ArgumentParser(description='SHAP analysis on misclassified samples')
    parser.add_argument('--model-dir', type=str, default=None,
                       help='Path to saved model directory')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory to save analysis outputs')
    parser.add_argument('--n-force-plots', type=int, default=15,
                       help='Number of force plots to generate')

    args = parser.parse_args()

    analyzer = analyze_shap_misclassified_from_model(
        model_path=args.model_dir,
        output_dir=args.output_dir,
        n_force_plots=args.n_force_plots
    )
