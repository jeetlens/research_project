# =======================================
#   MODEL TRAINING MODULE (CLASS-BASED + SAVE + SHAP READY)
# =======================================

import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from src.feature_extraction import FeatureExtractor
    from src.text_preprocessing import TextPreprocessor
    from src.text_vectorization import TextVectorizer
    from src.config_loader import get_config
except ModuleNotFoundError:
    from feature_extraction import FeatureExtractor
    from text_preprocessing import TextPreprocessor
    from text_vectorization import TextVectorizer
    from config_loader import get_config

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


class ModelTrainer:

    def __init__(self, df: pd.DataFrame, config=None):
        self.df = df
        self.config = config if config else get_config()
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.best_model = None
        self.model_name = None
        self.feature_names = None
        self.X_train_vectorized = None  # needed for SHAP
        self.X_test_vectorized = None   # SHAP optional
        self.best_params = None
        self.preprocessor = None
        self.vectorizer_obj = None

    def prepare_data(self):
        """Prepare data using configuration parameters with feature scaling"""
        # Get config values
        text_col = self.config.text_column
        target_col = self.config.target_column
        test_size = self.config.test_size
        val_size = self.config.validation_size
        random_state = self.config.random_state

        # Preprocessing
        pre = TextPreprocessor(self.df, text_col=text_col)
        df_clean = pre.preprocess()
        df_clean = FeatureExtractor(df_clean, config=self.config).run()

        # Vectorization using config
        self.vec = TextVectorizer(df_clean, config=self.config)
        self.vec.vectorize_text()  # Uses config values

        # Add extra features from config
        X = self.vec.add_extra_features()  # Uses config.extra_features

        y = df_clean[target_col]

        # === Split using config values ===
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=random_state
        )

        print(f"\n[Data Split]")
        print(f" Train: {self.X_train.shape[0]} samples")
        print(f" Val:   {self.X_val.shape[0]} samples")
        print(f" Test:  {self.X_test.shape[0]} samples")

        # === SMOTE from config ===
        if self.config.smote_enabled:
            from imblearn.over_sampling import SMOTE
            from scipy.sparse import csr_matrix, issparse
            print("\n[Applying SMOTE to training set]...")
            smote = SMOTE(
                random_state=self.config.random_state,
                k_neighbors=self.config.smote_k_neighbors
            )
            self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
            # SMOTE returns COO matrix - convert to CSR for compatibility with scalers
            if issparse(self.X_train):
                self.X_train = csr_matrix(self.X_train)
            print(f" Training size after SMOTE: {self.X_train.shape[0]}")

        # === Feature Scaling for Faster Convergence ===
        print("\n[Scaling features for faster convergence]...")
        from sklearn.preprocessing import StandardScaler
        from scipy.sparse import issparse

        # Use StandardScaler with with_mean=False for sparse matrices
        # This avoids the COO matrix bug in MaxAbsScaler
        self.scaler = StandardScaler(with_mean=False)

        # Ensure data is in CSR format before scaling
        if issparse(self.X_train):
            from scipy.sparse import csr_matrix
            self.X_train = csr_matrix(self.X_train)
            self.X_val = csr_matrix(self.X_val)
            self.X_test = csr_matrix(self.X_test)

        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_val = self.scaler.transform(self.X_val)
        self.X_test = self.scaler.transform(self.X_test)

        print(" → Features scaled (StandardScaler with_mean=False)")

        # == Saving feature names for SHAP ==
        # Include both TF-IDF feature names AND handcrafted feature names
        tfidf_feature_names = self.vec.vectorizer.get_feature_names_out().tolist()
        handcrafted_feature_names = self.config.extra_features
        self.feature_names = tfidf_feature_names + handcrafted_feature_names

        print(f" Total features: {len(self.feature_names)} ({len(tfidf_feature_names)} TF-IDF + {len(handcrafted_feature_names)} handcrafted)")

        # Store for predict_new_text
        self.preprocessor = pre
        self.vectorizer_obj = self.vec


    def compute_class_weights(self):
        classes = sorted(self.y_train.unique())
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=self.y_train)
        return {c: w for c, w in zip(classes, weights)}

    def cross_validate_models(self):
        """
        Hyperparameter tuning with GridSearchCV on validation set.
        Selects best model based on validation F1-macro.
        Uses parameters from config.yaml.
        """
        class_weights = self.compute_class_weights()
        lr_params = self.config.lr_params
        svm_params = self.config.svm_params
        grid_params = self.config.grid_search_params

        # === Logistic Regression Hyperparameter Grid ===
        print("\n[Hyperparameter Tuning: Logistic Regression]")
        lr_param_grid = {
            'C': lr_params['C'],
            'max_iter': [lr_params['max_iter']],
            'solver': [lr_params['solver']]
        }

        lr_base = LogisticRegression(
            class_weight=class_weights,
            n_jobs=lr_params['n_jobs'],
            random_state=lr_params['random_state']
        )
        lr_grid = GridSearchCV(
            lr_base, lr_param_grid,
            cv=grid_params['cv'],
            scoring=grid_params['scoring'],
            verbose=grid_params['verbose'],
            n_jobs=grid_params['n_jobs']
        )
        lr_grid.fit(self.X_train, self.y_train)

        print(f" Best LR params: {lr_grid.best_params_}")
        print(f" Best LR CV F1-macro: {lr_grid.best_score_:.4f}")

        # Validate on validation set
        lr_val_f1 = f1_score(self.y_val, lr_grid.best_estimator_.predict(self.X_val), average='macro')
        print(f" LR Validation F1-macro: {lr_val_f1:.4f}")

        # === SVM Hyperparameter Grid ===
        print("\n[Hyperparameter Tuning: Linear SVM]")
        svm_param_grid = {
            'C': svm_params['C'],
            'max_iter': [svm_params['max_iter']]
        }

        svm_base = LinearSVC(
            class_weight=class_weights,
            random_state=svm_params['random_state'],
            dual=svm_params.get('dual', 'auto')  # Suppress FutureWarning
        )
        svm_grid = GridSearchCV(
            svm_base, svm_param_grid,
            cv=grid_params['cv'],
            scoring=grid_params['scoring'],
            verbose=grid_params['verbose'],
            n_jobs=grid_params['n_jobs']
        )
        svm_grid.fit(self.X_train, self.y_train)

        print(f" Best SVM params: {svm_grid.best_params_}")
        print(f" Best SVM CV F1-macro: {svm_grid.best_score_:.4f}")

        # Validate on validation set
        svm_val_f1 = f1_score(self.y_val, svm_grid.best_estimator_.predict(self.X_val), average='macro')
        print(f" SVM Validation F1-macro: {svm_val_f1:.4f}")

        # === Select Best Model ===
        if svm_val_f1 > lr_val_f1:
            self.best_model = svm_grid.best_estimator_
            self.model_name = "svm_model.pkl"
            self.best_params = svm_grid.best_params_
            print(f"\n[Selected Model: SVM with F1={svm_val_f1:.4f}]")
        else:
            self.best_model = lr_grid.best_estimator_
            self.model_name = "logistic_model.pkl"
            self.best_params = lr_grid.best_params_
            print(f"\n[Selected Model: Logistic Regression with F1={lr_val_f1:.4f}]")

    def train_final(self):
        """
        Final model fitting on entire training data.
        """
        self.best_model.fit(self.X_train, self.y_train)

        # Store matrix for SHAP
        self.X_train_vectorized = self.X_train
        self.X_test_vectorized = self.X_test

    def evaluate(self):
        preds = self.best_model.predict(self.X_test)
        report = classification_report(self.y_test, preds, output_dict=True)

        return {
            "f1_macro": f1_score(self.y_test, preds, average='macro'),
            "report": classification_report(self.y_test, preds),
            "predictions": preds,
            "report_dict": report
        }

    def plot_confusion_matrix(self, save_path=None):
        """Generate and save confusion matrix visualization using config"""
        import os

        if save_path is None:
            save_path = self.config.confusion_matrix_path

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        preds = self.best_model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, preds)

        figsize = self.config.get('evaluation.confusion_matrix.figsize', [10, 8])
        cmap = self.config.get('evaluation.confusion_matrix.cmap', 'Blues')
        dpi = self.config.get('evaluation.confusion_matrix.dpi', 300)

        plt.figure(figsize=figsize)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap=cmap,
            xticklabels=self.best_model.classes_,
            yticklabels=self.best_model.classes_
        )
        plt.title('Confusion Matrix - Mental Health Classification')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()

        print(f"[✓] Confusion matrix saved to {save_path}")

    def display_per_class_f1(self):
        """Display per-class F1 scores"""
        preds = self.best_model.predict(self.X_test)
        report = classification_report(self.y_test, preds, output_dict=True)

        print("\n" + "="*60)
        print(" PER-CLASS F1 SCORES")
        print("="*60)

        f1_scores = {}
        for class_name in self.best_model.classes_:
            f1 = report[class_name]['f1-score']
            f1_scores[class_name] = f1
            print(f" {class_name:25s} : {f1:.4f}")

        print("="*60)
        print(f" Macro Average             : {report['macro avg']['f1-score']:.4f}")
        print(f" Weighted Average          : {report['weighted avg']['f1-score']:.4f}")
        print("="*60)

        return f1_scores

    def save_model(self, path=None):
        """Save model, vectorizer, scaler, and artifacts using config paths"""
        import os, joblib, pickle

        if path is None:
            path = self.config.model_dir

        os.makedirs(path, exist_ok=True)

        # Save model
        model_path = os.path.join(path, self.model_name)
        joblib.dump(self.best_model, model_path)

        # Save vectorizer
        vec_path = os.path.join(path, "vectorizer.pkl")
        pickle.dump(self.vec.vectorizer, open(vec_path, "wb"))

        # Save scaler
        scaler_path = os.path.join(path, "scaler.pkl")
        pickle.dump(self.scaler, open(scaler_path, "wb"))

        # Save preprocessing artifacts + config reference
        artifacts = {
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'model_name': self.model_name,
            'extra_features': self.config.extra_features,
            'text_column': self.config.text_column
        }
        artifacts_path = os.path.join(path, "artifacts.pkl")
        pickle.dump(artifacts, open(artifacts_path, "wb"))

        print(f"[+] Model saved to {model_path}")
        print(f"[+] Vectorizer saved to {vec_path}")
        print(f"[+] Scaler saved to {scaler_path}")
        print(f"[+] Artifacts saved to {artifacts_path}")

    @staticmethod
    def load_model(model_dir="saved_models"):
        """
        Load trained model, vectorizer, and scaler.
        """
        import os, pickle, joblib

        # Load artifacts
        artifacts_path = os.path.join(model_dir, "artifacts.pkl")
        with open(artifacts_path, 'rb') as f:
            artifacts = pickle.load(f)

        # Load model
        model_path = os.path.join(model_dir, artifacts['model_name'])
        model = joblib.load(model_path)

        # Load vectorizer
        vec_path = os.path.join(model_dir, "vectorizer.pkl")
        with open(vec_path, 'rb') as f:
            vectorizer = pickle.load(f)

        # Load scaler
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        scaler = None
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)

        print(f"[✓] Loaded model from {model_path}")

        return {
            'model': model,
            'vectorizer': vectorizer,
            'scaler': scaler,
            'artifacts': artifacts
        }

    @staticmethod
    def predict_new_text(text: str, model_dir=None, config=None):
        """
        Predict mental health status from new text input.

        Args:
            text (str): Input text to classify
            model_dir (str): Directory containing saved model files (uses config if None)
            config: Config instance (loads default if None)

        Returns:
            dict: {
                'predicted_class': str,
                'confidence': float,
                'probabilities': dict (if available)
            }
        """
        import numpy as np
        from scipy.sparse import hstack

        # Load config if not provided
        if config is None:
            config = get_config()

        # Use config model_dir if not specified
        if model_dir is None:
            model_dir = config.model_dir

        # Load model artifacts
        loaded = ModelTrainer.load_model(model_dir)
        model = loaded['model']
        vectorizer = loaded['vectorizer']
        scaler = loaded['scaler']
        artifacts = loaded['artifacts']

        # Get text column and extra features from artifacts
        text_col = artifacts.get('text_column', 'statement')
        extra_features = artifacts.get('extra_features', config.extra_features)

        # Preprocess text
        preprocessor = TextPreprocessor(
            pd.DataFrame({text_col: [text]}),
            text_col=text_col
        )
        df_clean = preprocessor.preprocess()

        # Extract features
        df_with_features = FeatureExtractor(df_clean, config=config).run()

        # Vectorize text
        X_text = vectorizer.transform(df_with_features['clean_text'])

        # Add extra features
        X_extra = df_with_features[extra_features].fillna(0).values
        X_combined = hstack([X_text, X_extra])

        # Scale features if scaler exists
        if scaler is not None:
            X_combined = scaler.transform(X_combined)

        # Predict
        prediction = model.predict(X_combined)[0]

        # Get probabilities if available
        result = {
            'predicted_class': prediction,
            'confidence': None,
            'probabilities': None
        }

        if hasattr(model, 'decision_function'):
            # For SVM
            decision = model.decision_function(X_combined)[0]
            # Convert to pseudo-probabilities using softmax
            exp_scores = np.exp(decision - np.max(decision))
            probabilities = exp_scores / exp_scores.sum()

            result['probabilities'] = {
                class_name: float(prob)
                for class_name, prob in zip(model.classes_, probabilities)
            }
            result['confidence'] = float(probabilities[list(model.classes_).index(prediction)])

        elif hasattr(model, 'predict_proba'):
            # For Logistic Regression
            probabilities = model.predict_proba(X_combined)[0]
            result['probabilities'] = {
                class_name: float(prob)
                for class_name, prob in zip(model.classes_, probabilities)
            }
            result['confidence'] = float(probabilities[list(model.classes_).index(prediction)])

        return result

    def compare_feature_sets(self):
        """
        Compare 3 models with different feature sets for research paper:
        - Model A: TF-IDF only (baseline)
        - Model B: TF-IDF + ALL handcrafted features (noise analysis)
        - Model C: TF-IDF + SELECTED handcrafted features (novelty)

        Returns:
            dict: Comparison results with metrics and plots
        """
        import os
        import json
        from scipy.sparse import hstack, csr_matrix, issparse

        if not self.config.get('feature_comparison.enabled', False):
            print("\n[Feature Comparison] Disabled in config. Skipping...")
            return None

        print("\n" + "="*80)
        print(" FEATURE SET COMPARISON (A vs B vs C)")
        print("="*80)

        # Get feature configurations
        model_a_features = self.config.get('feature_comparison.model_a_features', [])
        model_b_features = self.config.get('feature_comparison.model_b_features', [])
        model_c_features = self.config.get('feature_comparison.model_c_features', [])

        # Rebuild the full dataset with preprocessing (use the same pipeline as prepare_data)
        from text_preprocessing import TextPreprocessor
        from feature_extraction import FeatureExtractor

        print("\n[Rebuilding dataset for fair comparison...]")
        pre = TextPreprocessor(self.df, text_col=self.config.text_column)
        df_clean = pre.preprocess()
        df_clean = FeatureExtractor(df_clean, config=self.config).run()

        # Vectorize using the already fitted vectorizer
        X_tfidf_full = self.vec.vectorizer.transform(df_clean['clean_text'])
        y_full = df_clean[self.config.target_column]

        # Split data consistently (same random state as main pipeline)
        from sklearn.model_selection import train_test_split

        # First split: train+val vs test
        X_tfidf_temp, X_tfidf_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
            X_tfidf_full, y_full, df_clean.index,
            test_size=self.config.test_size,
            stratify=y_full,
            random_state=self.config.random_state
        )

        # Second split: train vs val (only using temp data)
        X_tfidf_train, X_tfidf_val, y_train, y_val, idx_train, idx_val = train_test_split(
            X_tfidf_temp, y_temp, idx_temp,
            test_size=self.config.validation_size,
            stratify=y_temp,
            random_state=self.config.random_state
        )

        # Apply SMOTE if enabled (on training set only - SMOTE TF-IDF and features separately for each model)
        df_features_test = df_clean.loc[idx_test]

        # === Model A: TF-IDF Only ===
        print("\n[Model A] TF-IDF Only (Baseline)")

        X_a_train = X_tfidf_train.copy()
        X_a_test = X_tfidf_test.copy()
        y_a_train = y_train.copy()

        if self.config.smote_enabled:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=self.config.random_state, k_neighbors=self.config.smote_k_neighbors)
            X_a_train, y_a_train = smote.fit_resample(X_a_train, y_a_train)
            if issparse(X_a_train):
                X_a_train = csr_matrix(X_a_train)

        print(f"  Features: {X_a_train.shape[1]} TF-IDF terms")
        print(f"  Training samples: {X_a_train.shape[0]}")

        # Scale
        from sklearn.preprocessing import StandardScaler
        scaler_a = StandardScaler(with_mean=False)
        X_a_train = scaler_a.fit_transform(X_a_train)
        X_a_test = scaler_a.transform(X_a_test)

        # Train (use best model type from main pipeline)
        model_a = LogisticRegression(
            class_weight='balanced',
            C=self.best_params.get('C', 1.0) if self.best_params else 1.0,
            max_iter=self.config.lr_params['max_iter'],
            solver=self.config.lr_params['solver'],
            random_state=self.config.random_state
        )
        model_a.fit(X_a_train, y_a_train)
        preds_a = model_a.predict(X_a_test)
        f1_a = f1_score(y_test, preds_a, average='macro')
        report_a = classification_report(y_test, preds_a, output_dict=True)

        print(f"  Test F1-macro: {f1_a:.4f}")

        # === Model B: TF-IDF + ALL Features ===
        print("\n[Model B] TF-IDF + ALL Handcrafted Features (Noise Analysis)")
        print(f"  TF-IDF: {X_tfidf_train.shape[1]} features")
        print(f"  Handcrafted: {len(model_b_features)} features")
        print(f"  Features: {model_b_features}")

        # Extract features for model B (before SMOTE)
        X_b_extra_train = df_clean.loc[idx_train][model_b_features].fillna(0).values
        X_b_extra_test = df_features_test[model_b_features].fillna(0).values

        # Combine TF-IDF with handcrafted features
        X_b_train = hstack([X_tfidf_train, X_b_extra_train])
        X_b_test = hstack([X_tfidf_test, X_b_extra_test])
        y_b_train = y_train.copy()

        # Apply SMOTE to combined features
        if self.config.smote_enabled:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=self.config.random_state, k_neighbors=self.config.smote_k_neighbors)
            X_b_train, y_b_train = smote.fit_resample(X_b_train, y_b_train)
            if issparse(X_b_train):
                X_b_train = csr_matrix(X_b_train)

        print(f"  Total Features: {X_b_train.shape[1]}")
        print(f"  Training samples: {X_b_train.shape[0]}")

        # Scale
        scaler_b = StandardScaler(with_mean=False)
        X_b_train = scaler_b.fit_transform(X_b_train)
        X_b_test = scaler_b.transform(X_b_test)

        # Train
        model_b = LogisticRegression(
            class_weight='balanced',
            C=self.best_params.get('C', 1.0) if self.best_params else 1.0,
            max_iter=self.config.lr_params['max_iter'],
            solver=self.config.lr_params['solver'],
            random_state=self.config.random_state
        )
        model_b.fit(X_b_train, y_b_train)
        preds_b = model_b.predict(X_b_test)
        f1_b = f1_score(y_test, preds_b, average='macro')
        report_b = classification_report(y_test, preds_b, output_dict=True)

        print(f"  Test F1-macro: {f1_b:.4f}")

        # === Model C: TF-IDF + SELECTED Features ===
        print("\n[Model C] TF-IDF + SELECTED Features (Your Novelty)")
        print(f"  TF-IDF: {X_tfidf_train.shape[1]} features")
        print(f"  Handcrafted: {len(model_c_features)} features")
        print(f"  Features: {model_c_features}")

        # Extract features for model C
        X_c_extra_train = df_clean.loc[idx_train][model_c_features].fillna(0).values
        X_c_extra_test = df_features_test[model_c_features].fillna(0).values

        X_c_train = hstack([X_tfidf_train, X_c_extra_train])
        X_c_test = hstack([X_tfidf_test, X_c_extra_test])
        y_c_train = y_train.copy()

        # Apply SMOTE
        if self.config.smote_enabled:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=self.config.random_state, k_neighbors=self.config.smote_k_neighbors)
            X_c_train, y_c_train = smote.fit_resample(X_c_train, y_c_train)
            if issparse(X_c_train):
                X_c_train = csr_matrix(X_c_train)

        print(f"  Total Features: {X_c_train.shape[1]}")
        print(f"  Training samples: {X_c_train.shape[0]}")

        # Scale
        scaler_c = StandardScaler(with_mean=False)
        X_c_train = scaler_c.fit_transform(X_c_train)
        X_c_test = scaler_c.transform(X_c_test)

        # Train
        model_c = LogisticRegression(
            class_weight='balanced',
            C=self.best_params.get('C', 1.0) if self.best_params else 1.0,
            max_iter=self.config.lr_params['max_iter'],
            solver=self.config.lr_params['solver'],
            random_state=self.config.random_state
        )
        model_c.fit(X_c_train, y_c_train)
        preds_c = model_c.predict(X_c_test)
        f1_c = f1_score(y_test, preds_c, average='macro')
        report_c = classification_report(y_test, preds_c, output_dict=True)

        print(f"  Test F1-macro: {f1_c:.4f}")

        # === Summary ===
        print("\n" + "="*80)
        print(" COMPARISON SUMMARY")
        print("="*80)
        print(f"  Model A (TF-IDF only):            F1 = {f1_a:.4f}")
        print(f"  Model B (TF-IDF + ALL features):  F1 = {f1_b:.4f}  (Δ = {f1_b - f1_a:+.4f})")
        print(f"  Model C (TF-IDF + SELECTED):      F1 = {f1_c:.4f}  (Δ = {f1_c - f1_a:+.4f})")
        print("="*80)

        # === Save Results ===
        results = {
            'model_a': {
                'name': 'TF-IDF Only (Baseline)',
                'features': f"{X_tfidf_train.shape[1]} TF-IDF",
                'f1_macro': float(f1_a),
                'classification_report': report_a
            },
            'model_b': {
                'name': 'TF-IDF + ALL Features',
                'features': f"{X_tfidf_train.shape[1]} TF-IDF + {len(model_b_features)} handcrafted",
                'feature_list': model_b_features,
                'f1_macro': float(f1_b),
                'classification_report': report_b
            },
            'model_c': {
                'name': 'TF-IDF + SELECTED Features (Novelty)',
                'features': f"{X_tfidf_train.shape[1]} TF-IDF + {len(model_c_features)} handcrafted",
                'feature_list': model_c_features,
                'f1_macro': float(f1_c),
                'classification_report': report_c
            }
        }

        # Save JSON
        results_path = self.config.get('feature_comparison.comparison_results_path', 'outputs/model_comparison_results.json')
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[✓] Results saved to {results_path}")

        # === Generate Comparison Plot ===
        self._plot_comparison(f1_a, f1_b, f1_c, report_a, report_b, report_c)

        return results

    def _plot_comparison(self, f1_a, f1_b, f1_c, report_a, report_b, report_c):
        """Generate comparison visualization"""
        import os
        import matplotlib.pyplot as plt
        import numpy as np

        plot_path = self.config.get('feature_comparison.comparison_plot_path', 'outputs/model_comparison.png')
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        # Create figure with 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # === Subplot 1: Macro F1 Comparison ===
        models = ['Model A\n(TF-IDF only)', 'Model B\n(TF-IDF + ALL)', 'Model C\n(TF-IDF + SELECTED)']
        f1_scores = [f1_a, f1_b, f1_c]
        colors = ['#3498db', '#e74c3c', '#2ecc71']

        bars = ax1.bar(models, f1_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax1.set_ylabel('Macro F1-Score', fontsize=12, fontweight='bold')
        ax1.set_title('Feature Set Comparison: Macro F1-Score', fontsize=14, fontweight='bold')
        ax1.set_ylim([min(f1_scores) - 0.05, max(f1_scores) + 0.05])
        ax1.grid(axis='y', alpha=0.3, linestyle='--')

        # Add value labels on bars
        for bar, score in zip(bars, f1_scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.4f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Add delta annotations
        ax1.annotate(f'Δ = {f1_b - f1_a:+.4f}', xy=(1, f1_b), xytext=(1.3, f1_b),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1.5),
                    fontsize=10, color='gray')
        ax1.annotate(f'Δ = {f1_c - f1_a:+.4f}', xy=(2, f1_c), xytext=(2.3, f1_c),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1.5),
                    fontsize=10, color='gray')

        # === Subplot 2: Per-Class F1 Comparison ===
        class_names = [k for k in report_a.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        x = np.arange(len(class_names))
        width = 0.25

        f1_a_per_class = [report_a[c]['f1-score'] for c in class_names]
        f1_b_per_class = [report_b[c]['f1-score'] for c in class_names]
        f1_c_per_class = [report_c[c]['f1-score'] for c in class_names]

        ax2.bar(x - width, f1_a_per_class, width, label='Model A', color=colors[0], alpha=0.8)
        ax2.bar(x, f1_b_per_class, width, label='Model B', color=colors[1], alpha=0.8)
        ax2.bar(x + width, f1_c_per_class, width, label='Model C', color=colors[2], alpha=0.8)

        ax2.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
        ax2.set_title('Per-Class F1 Comparison', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(class_names, rotation=45, ha='right')
        ax2.legend(fontsize=10)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[✓] Comparison plot saved to {plot_path}")
