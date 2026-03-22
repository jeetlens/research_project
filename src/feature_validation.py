# =======================================
#   FEATURE VALIDATION UTILITY
# =======================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif, chi2, f_classif
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr, pearsonr
import warnings
warnings.filterwarnings('ignore')

try:
    from src.config_loader import get_config
except ModuleNotFoundError:
    from config_loader import get_config


class FeatureValidator:
    """
    Validates feature utility through multiple methods:
    1. Statistical significance tests
    2. Feature importance from models
    3. Correlation analysis
    4. Ablation studies
    5. Incremental feature addition
    """

    def __init__(self, X, y, feature_names, config=None):
        """
        Args:
            X: Feature matrix (numpy array or sparse matrix)
            y: Target labels
            feature_names: List of feature names
            config: Config instance
        """
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.config = config if config else get_config()
        self.results = {}

    def mutual_information_test(self, top_k=20):
        """
        Test 1: Mutual Information
        Measures dependency between features and target.
        Higher = more informative feature.
        """
        print("\n[Test 1: Mutual Information Analysis]")

        # Convert sparse to dense if needed
        X_dense = self.X.toarray() if hasattr(self.X, 'toarray') else self.X

        mi_scores = mutual_info_classif(X_dense, self.y, random_state=42)

        mi_df = pd.DataFrame({
            'feature': self.feature_names,
            'mi_score': mi_scores
        }).sort_values('mi_score', ascending=False)

        self.results['mutual_information'] = mi_df

        print(f"\nTop {top_k} features by Mutual Information:")
        print(mi_df.head(top_k).to_string(index=False))

        return mi_df

    def univariate_statistical_test(self, test_type='anova', top_k=20):
        """
        Test 2: Univariate Statistical Tests
        - ANOVA F-test: For continuous features vs categorical target
        - Chi-squared: For categorical features (requires non-negative values)
        """
        print(f"\n[Test 2: Univariate Statistical Test - {test_type.upper()}]")

        X_dense = self.X.toarray() if hasattr(self.X, 'toarray') else self.X

        if test_type == 'anova':
            scores, pvalues = f_classif(X_dense, self.y)
        elif test_type == 'chi2':
            # Scale to non-negative for chi2
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X_dense)
            scores, pvalues = chi2(X_scaled, self.y)
        else:
            raise ValueError("test_type must be 'anova' or 'chi2'")

        stat_df = pd.DataFrame({
            'feature': self.feature_names,
            'score': scores,
            'p_value': pvalues,
            'significant': pvalues < 0.05
        }).sort_values('score', ascending=False)

        self.results[f'univariate_{test_type}'] = stat_df

        print(f"\nTop {top_k} features by {test_type.upper()} F-score:")
        print(stat_df.head(top_k)[['feature', 'score', 'p_value', 'significant']].to_string(index=False))

        sig_count = stat_df['significant'].sum()
        print(f"\n✓ {sig_count}/{len(self.feature_names)} features are statistically significant (p < 0.05)")

        return stat_df

    def model_based_importance(self, model=None, top_k=20):
        """
        Test 3: Model-based Feature Importance
        Uses Logistic Regression coefficients as importance proxy.
        """
        print("\n[Test 3: Model-based Feature Importance]")

        if model is None:
            model = LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=42
            )

        # Train model
        model.fit(self.X, self.y)

        # Extract coefficients
        if hasattr(model, 'coef_'):
            # For binary: shape (1, n_features) or multi: (n_classes, n_features)
            coefs = np.abs(model.coef_)
            if coefs.ndim == 2 and coefs.shape[0] > 1:
                # Multi-class: average across classes
                importance = np.mean(coefs, axis=0)
            else:
                importance = coefs.flatten()

            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)

            self.results['model_importance'] = importance_df

            print(f"\nTop {top_k} features by Logistic Regression coefficients:")
            print(importance_df.head(top_k).to_string(index=False))

            return importance_df
        else:
            print("Model does not have feature importance/coefficients.")
            return None

    def ablation_study(self, feature_groups=None):
        """
        Test 4: Ablation Study
        Removes feature groups one at a time and measures performance drop.
        Large drop = important feature group.
        """
        print("\n[Test 4: Ablation Study]")

        if feature_groups is None:
            # Auto-detect feature groups
            feature_groups = self._auto_detect_feature_groups()

        # Baseline: All features
        baseline_score = self._cross_val_f1(self.X, self.y)
        print(f"\nBaseline F1 (all features): {baseline_score:.4f}")

        ablation_results = []

        for group_name, group_features in feature_groups.items():
            # Get indices of features NOT in this group
            keep_indices = [i for i, f in enumerate(self.feature_names) if f not in group_features]

            if len(keep_indices) == 0:
                continue

            # Evaluate without this group
            X_ablated = self.X[:, keep_indices]
            score = self._cross_val_f1(X_ablated, self.y)
            drop = baseline_score - score

            ablation_results.append({
                'group': group_name,
                'n_features': len(group_features),
                'f1_without_group': score,
                'f1_drop': drop,
                'percent_drop': (drop / baseline_score) * 100 if baseline_score > 0 else 0
            })

            print(f" - Without {group_name:20s}: F1 = {score:.4f} (drop: {drop:+.4f}, {drop/baseline_score*100:+.2f}%)")

        ablation_df = pd.DataFrame(ablation_results).sort_values('f1_drop', ascending=False)
        self.results['ablation'] = ablation_df

        return ablation_df

    def incremental_addition(self, feature_groups=None):
        """
        Test 5: Incremental Feature Addition
        Adds feature groups incrementally, measures cumulative performance.
        """
        print("\n[Test 5: Incremental Feature Addition]")

        if feature_groups is None:
            feature_groups = self._auto_detect_feature_groups()

        # Sort groups by importance (using ablation results if available)
        if 'ablation' in self.results:
            sorted_groups = self.results['ablation'].sort_values('f1_drop', ascending=False)['group'].tolist()
            feature_groups = {g: feature_groups[g] for g in sorted_groups if g in feature_groups}

        incremental_results = []
        accumulated_features = []

        for group_name, group_features in feature_groups.items():
            accumulated_features.extend(group_features)

            # Get indices
            keep_indices = [i for i, f in enumerate(self.feature_names) if f in accumulated_features]

            if len(keep_indices) == 0:
                continue

            X_incremental = self.X[:, keep_indices]
            score = self._cross_val_f1(X_incremental, self.y)

            incremental_results.append({
                'cumulative_groups': group_name,
                'n_features': len(accumulated_features),
                'f1_score': score
            })

            print(f" + Added {group_name:20s}: {len(accumulated_features):3d} features → F1 = {score:.4f}")

        incremental_df = pd.DataFrame(incremental_results)
        self.results['incremental'] = incremental_df

        return incremental_df

    def correlation_analysis(self, threshold=0.8):
        """
        Test 6: Feature Correlation Analysis
        Identifies highly correlated features (redundancy).
        """
        print("\n[Test 6: Feature Correlation Analysis]")

        X_dense = self.X.toarray() if hasattr(self.X, 'toarray') else self.X

        # Compute correlation matrix
        corr_matrix = np.corrcoef(X_dense.T)

        # Find high correlations
        high_corr_pairs = []
        n_features = len(self.feature_names)

        for i in range(n_features):
            for j in range(i+1, n_features):
                if abs(corr_matrix[i, j]) >= threshold:
                    high_corr_pairs.append({
                        'feature_1': self.feature_names[i],
                        'feature_2': self.feature_names[j],
                        'correlation': corr_matrix[i, j]
                    })

        if high_corr_pairs:
            corr_df = pd.DataFrame(high_corr_pairs).sort_values('correlation', ascending=False, key=abs)
            self.results['high_correlations'] = corr_df

            print(f"\nFound {len(high_corr_pairs)} feature pairs with |correlation| >= {threshold}:")
            print(corr_df.to_string(index=False))
        else:
            print(f"\nNo feature pairs with |correlation| >= {threshold} found.")
            self.results['high_correlations'] = pd.DataFrame()

        return self.results.get('high_correlations', pd.DataFrame())

    # ----- Helper Methods -----

    def _cross_val_f1(self, X, y, cv=3):
        """Cross-validated F1-macro score"""
        model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1_macro')
        return scores.mean()

    def _auto_detect_feature_groups(self):
        """Auto-detect feature groups based on naming patterns"""
        groups = {
            'tfidf': [],
            'topic': [],
            'punctuation': [],
            'linguistic': [],
            'sentiment': [],
            'basic': []
        }

        for feat in self.feature_names:
            if feat.startswith('topic_'):
                groups['topic'].append(feat)
            elif feat.startswith('punct_'):
                groups['punctuation'].append(feat)
            elif any(x in feat for x in ['ratio', 'modal', 'negation', 'social']):
                groups['linguistic'].append(feat)
            elif 'sentiment' in feat:
                groups['sentiment'].append(feat)
            elif feat in ['word_count', 'char_count', 'avg_word_length', 'lexical_diversity']:
                groups['basic'].append(feat)
            else:
                groups['tfidf'].append(feat)

        # Remove empty groups
        return {k: v for k, v in groups.items() if v}

    def generate_report(self, output_dir='outputs/feature_validation'):
        """Generate comprehensive feature validation report"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n[Generating Feature Validation Report]")

        # Save all results
        for test_name, df in self.results.items():
            if not df.empty:
                filepath = os.path.join(output_dir, f'{test_name}_results.csv')
                df.to_csv(filepath, index=False)
                print(f" → Saved {test_name} results to {filepath}")

        # Generate visualization
        self._plot_feature_importance_comparison(output_dir)

        print(f"\n✓ Feature validation report saved to {output_dir}/")

    def _plot_feature_importance_comparison(self, output_dir, top_k=20):
        """Plot comparison of feature importance across different methods"""
        if not self.results:
            return

        fig, axes = plt.subplots(1, len(self.results), figsize=(6*len(self.results), 8))
        if len(self.results) == 1:
            axes = [axes]

        for ax, (method, df) in zip(axes, self.results.items()):
            if method in ['ablation', 'incremental', 'high_correlations']:
                continue

            # Get top features
            if 'importance' in df.columns:
                top_df = df.nlargest(top_k, 'importance')
                x_col, y_col = 'feature', 'importance'
            elif 'mi_score' in df.columns:
                top_df = df.nlargest(top_k, 'mi_score')
                x_col, y_col = 'feature', 'mi_score'
            elif 'score' in df.columns:
                top_df = df.nlargest(top_k, 'score')
                x_col, y_col = 'feature', 'score'
            else:
                continue

            ax.barh(range(len(top_df)), top_df[y_col].values)
            ax.set_yticks(range(len(top_df)))
            ax.set_yticklabels(top_df[x_col].values)
            ax.set_xlabel('Score')
            ax.set_title(f'Top {top_k} Features: {method.replace("_", " ").title()}')
            ax.invert_yaxis()

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()


# =======================================
#   CONVENIENCE FUNCTION
# =======================================

def validate_features(X, y, feature_names, config=None, quick=False):
    """
    Quick feature validation wrapper.

    Args:
        X: Feature matrix
        y: Target labels
        feature_names: List of feature names
        config: Config instance
        quick: If True, runs only fast tests

    Returns:
        FeatureValidator instance with results
    """
    validator = FeatureValidator(X, y, feature_names, config)

    # Run tests
    validator.mutual_information_test()
    validator.univariate_statistical_test(test_type='anova')
    validator.model_based_importance()

    if not quick:
        validator.ablation_study()
        validator.incremental_addition()
        validator.correlation_analysis()

    # Generate report
    validator.generate_report()

    return validator


if __name__ == "__main__":
    print("Feature Validation Utility")
    print("=" * 60)
    print("Import this module and use FeatureValidator class or validate_features() function")
    print("\nExample:")
    print("  from feature_validation import validate_features")
    print("  validator = validate_features(X, y, feature_names)")
