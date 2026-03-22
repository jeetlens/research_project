# Configuration Management Guide

## Overview

The project now uses a centralized configuration system via `config.yaml`. All hardcoded values (paths, hyperparameters, feature settings) are now configurable through this single file.

## Files Modified

### New Files
- **`config.yaml`**: Central configuration file
- **`src/config_loader.py`**: Configuration loader utility

### Updated Files
- **`src/text_vectorization.py`**: Now uses config for TF-IDF parameters
- **`src/model_training.py`**: Now uses config for model hyperparameters, paths, and data splits
- **`src/shap_analysis.py`**: Now uses config for SHAP parameters and output paths
- **`src/main.py`**: Now loads and uses config throughout the pipeline
- **`requirements.txt`**: Added PyYAML dependency

---

## Quick Start

### 1. Install Dependencies

```bash
pip install PyYAML>=6.0
```

Or install all requirements:
```bash
pip install -r requirements.txt
```

### 2. Configure Your Project

Edit `config.yaml` to set your parameters:

```yaml
# Example: Change dataset path
data:
  dataset_path: "path/to/your/dataset.csv"

# Example: Change TF-IDF parameters
features:
  tfidf:
    max_features: 3000  # Changed from 2000
    ngram_range: [1, 3]  # Changed from [1, 2]
```

### 3. Run the Pipeline

```bash
python src/main.py
```

The pipeline will automatically load configuration from `config.yaml`.

---

## Configuration Structure

### Data Paths
```yaml
data:
  dataset_path: "C:\\Users\\jeetr\\Desktop\\Project\\..."
  text_column: "statement"
  target_column: "status"
```

### Output Paths
```yaml
output:
  model_dir: "saved_models/"
  outputs_dir: "outputs/"
  shap_outputs_dir: "shap_outputs/"
  confusion_matrix_path: "outputs/confusion_matrix.png"
```

### Data Splitting
```yaml
split:
  test_size: 0.15
  validation_size: 0.176
  random_state: 42
  stratify: true
```

### SMOTE Configuration
```yaml
smote:
  enabled: true
  k_neighbors: 5
  random_state: 42
```

### TF-IDF Parameters
```yaml
features:
  tfidf:
    max_features: 2000
    ngram_range: [1, 2]
    min_df: 1
    max_df: 1.0
```

### Extra Features
```yaml
features:
  extra_features:
    - word_count
    - lexical_diversity
    - first_person_ratio
    - absolutist_ratio
    - neg_emotion_ratio
    - vader_sentiment
```

### Model Hyperparameters
```yaml
models:
  logistic_regression:
    C: [0.1, 1, 10]
    max_iter: 3000
    solver: lbfgs
    n_jobs: -1
    random_state: 42

  linear_svm:
    C: [0.1, 1]
    max_iter: 3000
    random_state: 42

  grid_search:
    cv_folds: 3
    scoring: "f1_macro"
    verbose: 2
    n_jobs: -1
```

### Evaluation Settings
```yaml
evaluation:
  f1_thresholds:
    Suicidal: 0.63
    default: 0.70

  confusion_matrix:
    figsize: [10, 8]
    cmap: "Blues"
    dpi: 300
```

### SHAP Configuration
```yaml
shap:
  enabled: true
  sample_size: 600
  explainer_type: "linear"
  feature_perturbation: "interventional"

  plots:
    global_importance: true
    class_wise_importance: true
    dpi: 300
```

---

## Usage Examples

### Using Config Programmatically

```python
from config_loader import load_config

# Load configuration
config = load_config()

# Access configuration values
dataset_path = config.dataset_path
max_features = config.max_features
test_size = config.test_size

# Or use get() for nested values
ngram_range = config.get('features.tfidf.ngram_range')
```

### Override Config Values

```python
# Load default config
config = load_config()

# Use custom values (overrides config)
trainer = ModelTrainer(df, config=config)
trainer.prepare_data()

# Or override during method calls
vectorizer.vectorize_text(max_features=5000)  # Override config value
```

### Update Config Programmatically

```python
from config_loader import update_config_value

# Update a specific value in config.yaml
update_config_value('features.tfidf.max_features', 3000)
```

### Load Custom Config File

```python
from config_loader import Config

# Load from custom path
config = Config(config_path='/path/to/custom_config.yaml')
```

---

## Benefits of Configuration Management

### 1. **Centralized Control**
- All parameters in one place
- Easy to track changes
- Version control friendly

### 2. **Reproducibility**
- Save config.yaml with each experiment
- Recreate exact experiment setup
- Share configurations with team

### 3. **Experimentation**
- Quick parameter tuning
- A/B testing different configurations
- Easy to revert changes

### 4. **Documentation**
- Self-documenting parameters
- Clear parameter descriptions
- Default values visible

### 5. **Flexibility**
- Override config values when needed
- Multiple config files for different experiments
- Programmatic config updates

---

## Example Workflows

### Experiment 1: Increase Feature Count
```yaml
# config.yaml
features:
  tfidf:
    max_features: 5000  # Increased from 2000
    ngram_range: [1, 3]  # Try trigrams
```

Run: `python src/main.py`

### Experiment 2: Disable SMOTE
```yaml
# config.yaml
smote:
  enabled: false  # Test without SMOTE
```

Run: `python src/main.py`

### Experiment 3: Adjust Model Hyperparameters
```yaml
# config.yaml
models:
  logistic_regression:
    C: [0.01, 0.1, 1, 10, 100]  # Wider search range
```

Run: `python src/main.py`

### Experiment 4: Change F1 Thresholds
```yaml
# config.yaml
evaluation:
  f1_thresholds:
    Suicidal: 0.70  # Increase threshold
    Anxiety: 0.75   # Add class-specific threshold
    default: 0.70
```

Run: `python src/main.py`

---

## Best Practices

### 1. **Version Your Config**
```bash
# Save config with each experiment
cp config.yaml experiments/exp_001_config.yaml
python src/main.py
```

### 2. **Use Descriptive Experiment Names**
```yaml
experiment:
  name: "exp_001_increased_features"
  version: "1.0"
```

### 3. **Document Changes**
```yaml
# config.yaml
# Experiment: Testing impact of increased n-gram range
# Date: 2025-01-15
# Hypothesis: Trigrams will improve F1 for mental health detection
features:
  tfidf:
    ngram_range: [1, 3]  # Changed from [1, 2]
```

### 4. **Create Config Templates**
```bash
# Save baseline config
cp config.yaml config_baseline.yaml

# Create experiment configs
cp config_baseline.yaml config_experiment_1.yaml
# Edit config_experiment_1.yaml
```

### 5. **Validate Config Before Running**
```python
# Test config loading
config = load_config()
config.print_summary()
```

---

## Troubleshooting

### Config File Not Found
```python
# Error: Configuration file not found at: config.yaml
# Solution: Specify path explicitly
config = Config(config_path='/full/path/to/config.yaml')
```

### Invalid YAML Syntax
```yaml
# Bad (causes error)
features:
  tfidf:
    ngram_range: [1, 2  # Missing closing bracket

# Good
features:
  tfidf:
    ngram_range: [1, 2]
```

### Missing Config Value
```python
# Use get() with default value
value = config.get('some.missing.key', default_value=100)
```

---

## Migration Notes

### Before (Hardcoded Values)
```python
# Old code
self.vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
X_train, X_test = train_test_split(X, y, test_size=0.15, random_state=42)
```

### After (Config-Driven)
```python
# New code
self.vectorizer = TfidfVectorizer(
    max_features=self.config.max_features,
    ngram_range=self.config.ngram_range
)
X_train, X_test = train_test_split(
    X, y,
    test_size=self.config.test_size,
    random_state=self.config.random_state
)
```

---

## Additional Resources

- **config.yaml**: Main configuration file
- **src/config_loader.py**: Configuration loader implementation
- **PyYAML Documentation**: https://pyyaml.org/wiki/PyYAMLDocumentation

---

## Support

For questions or issues with configuration:
1. Check `config.yaml` for correct syntax
2. Review `src/config_loader.py` for available properties
3. Run `python src/config_loader.py` to test configuration loading
