# Mental Health Classification Project

This project implements a comprehensive Mental Health Classification pipeline using traditional NLP and specialized linguistic/psychological feature engineering. It utilizes models like Logistic Regression and SVM, enhanced with SMOTE for class imbalance and SHAP for model interpretability.

## 🚀 Getting Started

Follow these instructions to set up and run the project on your local machine.

### 1. Prerequisites
- Python 3.8 or higher
- `pip` (Python package installer)

### 2. Installation
Clone the repository and install the required dependencies:

```bash
# Clone the repository (if applicable)
# git clone <repository-url>
# cd final-year-project(jeet)

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
The project is configuration-driven via `config.yaml`. Before running, ensure the data paths are correctly set for your environment.

1.  Open `config.yaml` in the root directory.
2.  Update the `data.dataset_path` to point to your local CSV file:
    ```yaml
    data:
      dataset_path: "C:\\path\\to\\your\\dataset\\Combined Data.csv"
    ```
3.  (Optional) Adjust other parameters like `smote`, `features`, or `output` paths as needed.

### 4. Running the Pipeline
The entire process from preprocessing to evaluation and SHAP analysis can be executed via the main entry point:

```bash
python src/main.py
```

### 5. Specialized Analysis
You can also run specific analysis scripts located in the root directory:
- **Complete Error Analysis**: `python run_complete_error_analysis.py`
- **SHAP on Misclassified Samples**: `python run_shap_misclassified.py`
- **Confusion Matrix Analysis**: `python run_confusion_analysis.py`

---

## 🛠 Project Workflow

The system operates in a modular sequence to ensure data integrity and model explainability:

1.  **Data Loading & Preprocessing**:
    - Loads the dataset defined in `config.yaml`.
    - Cleans text by removing URLs/mentions and handling punctuation, while preserving psychologically significant markers (like negations).

2.  **Feature Extraction**:
    - **TF-IDF**: Generates sparse vectors for word/n-gram importance.
    - **Handcrafted Features**: Extracts sentiment (VADER), linguistic ratios (negations, pronouns), and LDA topics.
    - **Feature Fusion**: Combines these disparate feature sets into a unified matrix for the model.

3.  **Model Training**:
    - **SMOTE**: Applies over-sampling to the training set to balance mental health categories.
    - **Grid Search**: Automatically compares Logistic Regression and SVM to find the optimal hyperparameters.
    - **Scaling**: Standardizes features before training.

4.  **Evaluation & Validation**:
    - Generates Classification Reports and Confusion Matrices.
    - Validates per-class F1-scores against thresholds defined in the configuration.

5.  **Interpretability (SHAP)**:
    - Calculates SHAP values to explain global feature importance.
    - Generates class-wise dependency plots to visualize how specific features (like `negation_ratio`) influence different mental health states.

6.  **Error Analysis**:
    - Inspects misclassified samples to identify semantic patterns or model weaknesses (e.g., distinguishing between "Depression" and "Suicidal" markers).

---

## 📂 Project Structure

- `src/`: Core source code (training, extraction, preprocessing, etc.)
- `dataset/`: Storage for the raw CSV data.
- `outputs/`: Model artifacts, plots, and evaluation results.
- `shap_outputs/`: Visualizations from SHAP interpretability analysis.
- `notebooks/`: Exploratory Data Analysis (EDA) and testing phase logs.

---

## 🛑 Version Control (.gitignore)

To keep the repository clean, the following files and directories should be excluded from Git:

```gitignore
# Byte-compiled / optimized / DLL files
__pycache__/
*.py[cod]
*$py.class

# Environments
.venv/
env/
venv/
ENV/

# Data and Large Artifacts
dataset/*.csv
dataset/*.zip
outputs/lda_features.pkl
outputs/lda_metadata.pkl
src/saved_models/*.pkl

# User-specific / Local Configs
.env
.vscode/
.idea/

# Visualizations and Reports
shap_outputs/
outputs/*.png
outputs/*.csv
```
