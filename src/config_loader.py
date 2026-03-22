# =======================================
#   CONFIGURATION LOADER MODULE
# =======================================

import yaml
import os
from pathlib import Path
from typing import Dict, Any, List


class Config:
    """
    Configuration loader and accessor for the Mental Health Classification project.
    Loads settings from config.yaml and provides easy access to all parameters.
    """

    def __init__(self, config_path: str = None):
        """
        Initialize configuration from YAML file.

        Args:
            config_path: Path to config.yaml. If None, looks in project root.
        """
        if config_path is None:
            # Try to find config.yaml in project root
            current_dir = Path(__file__).parent
            config_path = current_dir.parent / "config.yaml"

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")

        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)

        print(f"[✓] Configuration loaded from: {config_path}")

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.

        Args:
            key_path: Dot-separated path (e.g., 'data.dataset_path')
            default: Default value if key not found

        Returns:
            Configuration value

        Example:
            >>> config.get('features.tfidf.max_features')
            2000
        """
        keys = key_path.split('.')
        value = self._config

        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

    # === PROPERTY ACCESSORS FOR COMMON CONFIGS ===

    @property
    def dataset_path(self) -> str:
        return self.get('data.dataset_path')

    @property
    def text_column(self) -> str:
        return self.get('data.text_column', 'statement')

    @property
    def target_column(self) -> str:
        return self.get('data.target_column', 'status')

    @property
    def random_state(self) -> int:
        return self.get('split.random_state', 42)

    @property
    def test_size(self) -> float:
        return self.get('split.test_size', 0.15)

    @property
    def validation_size(self) -> float:
        return self.get('split.validation_size', 0.176)

    @property
    def max_features(self) -> int:
        return self.get('features.tfidf.max_features', 2000)

    @property
    def ngram_range(self) -> tuple:
        ngram = self.get('features.tfidf.ngram_range', [1, 2])
        return tuple(ngram)

    @property
    def extra_features(self) -> List[str]:
        return self.get('features.extra_features', [])

    @property
    def model_dir(self) -> str:
        return self.get('output.model_dir', 'saved_models/')

    @property
    def outputs_dir(self) -> str:
        return self.get('output.outputs_dir', 'outputs/')

    @property
    def shap_outputs_dir(self) -> str:
        return self.get('output.shap_outputs_dir', 'shap_outputs/')

    @property
    def confusion_matrix_path(self) -> str:
        return self.get('output.confusion_matrix_path', 'outputs/confusion_matrix.png')

    @property
    def shap_global_path(self) -> str:
        return self.get('output.shap_global_path', 'shap_outputs/shap_global_importance.png')

    @property
    def shap_classwise_dir(self) -> str:
        return self.get('output.shap_classwise_dir', 'shap_outputs/classwise')

    @property
    def shap_sample_size(self) -> int:
        return self.get('shap.sample_size', 600)

    @property
    def smote_enabled(self) -> bool:
        return self.get('smote.enabled', True)

    @property
    def smote_k_neighbors(self) -> int:
        return self.get('smote.k_neighbors', 5)

    @property
    def class_weight(self) -> str:
        return self.get('models.class_weight', 'balanced')

    @property
    def lr_params(self) -> Dict[str, Any]:
        """Get Logistic Regression parameters"""
        return {
            'C': self.get('models.logistic_regression.C', [0.1, 1, 10]),
            'max_iter': self.get('models.logistic_regression.max_iter', 3000),
            'solver': self.get('models.logistic_regression.solver', 'lbfgs'),
            'n_jobs': self.get('models.logistic_regression.n_jobs', -1),
            'random_state': self.get('models.logistic_regression.random_state', 42)
        }

    @property
    def svm_params(self) -> Dict[str, Any]:
        """Get Linear SVM parameters"""
        return {
            'C': self.get('models.linear_svm.C', [0.1, 1]),
            'max_iter': self.get('models.linear_svm.max_iter', 3000),
            'random_state': self.get('models.linear_svm.random_state', 42)
        }

    @property
    def grid_search_params(self) -> Dict[str, Any]:
        """Get GridSearchCV parameters"""
        return {
            'cv': self.get('models.grid_search.cv_folds', 3),
            'scoring': self.get('models.grid_search.scoring', 'f1_macro'),
            'verbose': self.get('models.grid_search.verbose', 2),
            'n_jobs': self.get('models.grid_search.n_jobs', -1)
        }

    @property
    def f1_thresholds(self) -> Dict[str, float]:
        """Get F1 thresholds for each class"""
        return self.get('evaluation.f1_thresholds', {'default': 0.70, 'Suicidal': 0.63})

    def print_summary(self):
        """Print configuration summary"""
        print("\n" + "="*60)
        print(" CONFIGURATION SUMMARY")
        print("="*60)
        print(f" Dataset: {self.dataset_path}")
        print(f" TF-IDF Max Features: {self.max_features}")
        print(f" N-gram Range: {self.ngram_range}")
        print(f" Extra Features: {len(self.extra_features)}")
        print(f" Test Size: {self.test_size}")
        print(f" Random State: {self.random_state}")
        print(f" SMOTE Enabled: {self.smote_enabled}")
        print(f" Model Directory: {self.model_dir}")
        print(f" SHAP Sample Size: {self.shap_sample_size}")
        print("="*60 + "\n")


# === GLOBAL CONFIG INSTANCE ===
# Import this in other modules: from config_loader import config
config = None

def load_config(config_path: str = None) -> Config:
    """
    Load configuration and set global config instance.

    Args:
        config_path: Path to config.yaml

    Returns:
        Config instance
    """
    global config
    config = Config(config_path)
    return config


def get_config() -> Config:
    """
    Get the global config instance. Loads default if not already loaded.

    Returns:
        Config instance
    """
    global config
    if config is None:
        config = Config()
    return config


# === CONVENIENCE FUNCTION ===
def update_config_value(key_path: str, value: Any, config_path: str = None):
    """
    Update a configuration value in the YAML file.

    Args:
        key_path: Dot-separated path (e.g., 'features.tfidf.max_features')
        value: New value to set
        config_path: Path to config.yaml
    """
    if config_path is None:
        current_dir = Path(__file__).parent
        config_path = current_dir.parent / "config.yaml"

    with open(config_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    keys = key_path.split('.')
    current = data
    for key in keys[:-1]:
        current = current[key]
    current[keys[-1]] = value

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"[✓] Updated {key_path} = {value}")


if __name__ == "__main__":
    # Test configuration loading
    cfg = load_config()
    cfg.print_summary()

    # Test accessor methods
    print("\n[Testing Config Accessors]")
    print(f"Dataset Path: {cfg.dataset_path}")
    print(f"Max Features: {cfg.max_features}")
    print(f"N-gram Range: {cfg.ngram_range}")
    print(f"Extra Features: {cfg.extra_features}")
    print(f"LR Params: {cfg.lr_params}")
    print(f"SVM Params: {cfg.svm_params}")
