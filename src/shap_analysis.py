# =======================================
#   SHAP INTERPRETATION MODULE (FIXED)
# =======================================

import shap
import numpy as np
import matplotlib.pyplot as plt
import os

try:
    from src.config_loader import get_config
except ModuleNotFoundError:
    from config_loader import get_config


class SHAPAnalyzer:
    """
    Generates SHAP explanations for linear text models (Logistic / Linear SVM)
    Configuration-driven via config.yaml.
    """

    def __init__(self, model, X, feature_names, config=None):
        """
        model: trained classifier
        X: TF-IDF + feature matrix (sparse)
        feature_names: list of column names
        config: Config instance (loads default if None)
        """
        self.model = model
        self.X = X
        self.feature_names = feature_names
        self.config = config if config else get_config()

    def sample_data(self, n=None):
        """Safely sample + convert to dense using config sample size."""
        if n is None:
            n = self.config.shap_sample_size
        n = min(n, self.X.shape[0])
        return self.X[:n].toarray()

    def compute(self, sample_size=None):
        """
        Compute SHAP values using LinearExplainer with config parameters.

        Args:
            sample_size: Override config sample size if provided

        Returns:
            X_sample (dense array)
            shap_values (list for multiclass, ndarray for binary)
        """
        if sample_size is None:
            sample_size = self.config.shap_sample_size

        X_sample = self.sample_data(sample_size)

        feature_perturbation = self.config.get('shap.feature_perturbation', 'interventional')
        explainer = shap.LinearExplainer(
            self.model,
            X_sample,
            feature_perturbation=feature_perturbation
        )
        shap_values = explainer.shap_values(X_sample)

        return X_sample, shap_values

    def global_feature_importance(self, shap_values, X_sample, save_path=None):
        """Global Feature Importance Plot using config paths"""
        if save_path is None:
            save_path = self.config.shap_global_path

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        dpi = self.config.get('shap.plots.dpi', 300)

        shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close()

        print(f"[SHAP] Saved global importance plot → {save_path}")

    def class_wise_importance(self, shap_values, X_sample, output_dir=None):
        """
        Per-class shap importance (multiclass only) using config paths
        """
        if output_dir is None:
            output_dir = self.config.shap_classwise_dir

        os.makedirs(output_dir, exist_ok=True)

        # Check if multiclass - LinearExplainer returns list for multiclass, ndarray for binary
        # For SVM/LR with >2 classes, shap_values should be a list
        if not isinstance(shap_values, list):
            # Check if model has more than 2 classes
            n_classes = len(self.model.classes_)
            if n_classes <= 2:
                print("[SHAP] Binary classification detected — skipping class-wise plots.")
                return
            else:
                # Multiclass but not a list - this can happen with some models
                # Try to reshape or convert
                print(f"[SHAP] Multiclass detected ({n_classes} classes) but SHAP values not in list format.")
                print("[SHAP] Converting to class-wise format...")
                # For multiclass LinearSVC/LogisticRegression, shap_values shape is (n_samples, n_classes)
                if len(shap_values.shape) == 2 and shap_values.shape[1] == n_classes:
                    # Split into per-class arrays
                    shap_values = [shap_values[:, i] for i in range(n_classes)]
                else:
                    print("[SHAP] Unable to convert - skipping class-wise plots.")
                    return

        dpi = self.config.get('shap.plots.dpi', 300)

        for class_index, class_label in enumerate(self.model.classes_):
            shap.summary_plot(
                shap_values[class_index],
                X_sample,
                feature_names=self.feature_names,
                show=False
            )

            save_path = os.path.join(output_dir, f"shap_class_{class_label}.png")
            plt.tight_layout()
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            plt.close()

            print(f"[SHAP] Saved class-wise importance → {save_path}")

    def dependency_plot(self, shap_values, X_sample, feature_name, interaction_feature='auto', output_dir=None):
        """
        Generate SHAP dependence plot showing how a feature affects predictions.
        Shows feature interactions and marginal effects - critical for research papers.

        Args:
            shap_values: SHAP values from compute()
            X_sample: Sample data used for SHAP computation
            feature_name: Name of feature to analyze (e.g., 'negation_ratio')
            interaction_feature: Feature to color by ('auto' for automatic selection, or specific feature name)
            output_dir: Directory to save plots (uses config if None)
        """
        if output_dir is None:
            output_dir = self.config.shap_classwise_dir

        os.makedirs(output_dir, exist_ok=True)

        # Find feature index
        try:
            feature_idx = self.feature_names.index(feature_name)
        except ValueError:
            print(f"[SHAP] Warning: Feature '{feature_name}' not found in feature_names")
            print(f"[SHAP] Available features containing '{feature_name}': {[f for f in self.feature_names if feature_name.lower() in f.lower()]}")
            return

        dpi = self.config.get('shap.plots.dpi', 300)

        # Handle multiclass vs binary
        # SHAP values can be:
        # - 2D array (n_samples, n_features) for binary
        # - 3D array (n_samples, n_features, n_classes) for multiclass
        # - list of 2D arrays for multiclass

        if not isinstance(shap_values, list):
            n_classes = len(self.model.classes_)

            # Check if 3D array (n_samples, n_features, n_classes)
            if len(shap_values.shape) == 3 and shap_values.shape[2] == n_classes:
                # Convert 3D to list of 2D arrays
                shap_values = [shap_values[:, :, i] for i in range(n_classes)]
            # Check if 2D multiclass (n_samples, n_classes) - less common
            elif len(shap_values.shape) == 2 and shap_values.shape[1] == n_classes and n_classes > 2:
                # This shouldn't happen for dependency plots but handle it
                print(f"[SHAP] Warning: Unexpected 2D shape for multiclass: {shap_values.shape}")
                shap_values = [shap_values[:, i] for i in range(n_classes)]

        if isinstance(shap_values, list):
            # Multiclass: create dependency plot for each class
            for class_index, class_label in enumerate(self.model.classes_):
                plt.figure(figsize=(10, 6))

                # Disable auto-interaction for multiclass to avoid dimension mismatch
                interaction_idx = None if interaction_feature == 'auto' else interaction_feature

                try:
                    shap.dependence_plot(
                        feature_idx,
                        shap_values[class_index],
                        X_sample,
                        feature_names=self.feature_names,
                        interaction_index=interaction_idx,
                        show=False
                    )
                except (ValueError, IndexError) as e:
                    print(f"[SHAP] Warning: Could not generate dependency plot for {feature_name} (class {class_label}): {e}")
                    plt.close()
                    continue

                save_path = os.path.join(output_dir, f"dependence_{feature_name}_class_{class_label}.png")
                plt.title(f"SHAP Dependence: {feature_name} (Class: {class_label})")
                plt.tight_layout()
                plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
                plt.close()

                print(f"[SHAP] Saved dependency plot → {save_path}")
        else:
            # Binary classification or 2D array
            plt.figure(figsize=(10, 6))

            # Disable auto-interaction to avoid dimension mismatch
            interaction_idx = None if interaction_feature == 'auto' else interaction_feature

            try:
                shap.dependence_plot(
                    feature_idx,
                    shap_values,
                    X_sample,
                    feature_names=self.feature_names,
                    interaction_index=interaction_idx,
                    show=False
                )
            except (ValueError, IndexError) as e:
                print(f"[SHAP] Warning: Could not generate dependency plot for {feature_name}: {e}")
                plt.close()
                return

            save_path = os.path.join(output_dir, f"dependence_{feature_name}.png")
            plt.title(f"SHAP Dependence: {feature_name}")
            plt.tight_layout()
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            plt.close()

            print(f"[SHAP] Saved dependency plot → {save_path}")

    def multiple_dependency_plots(self, shap_values, X_sample, feature_list=None, output_dir=None):
        """
        Generate dependency plots for multiple features at once.
        Useful for analyzing engineered features like negation_ratio, topics, TF-IDF terms.

        Args:
            shap_values: SHAP values from compute()
            X_sample: Sample data used for SHAP computation
            feature_list: List of feature names to analyze (uses config if None)
            output_dir: Directory to save plots
        """
        if feature_list is None:
            # Default to handcrafted features from config
            feature_list = self.config.get('features.extra_features',
                                          ['negation_ratio', 'word_count', 'vader_sentiment'])

        print(f"\n[SHAP] Generating dependency plots for {len(feature_list)} features...")

        for feature in feature_list:
            self.dependency_plot(shap_values, X_sample, feature, output_dir=output_dir)
