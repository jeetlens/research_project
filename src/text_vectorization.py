# =======================================
#  TEXT FEATURE EXTRACTION MODULE
# =======================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

try:
    from src.config_loader import get_config
except ModuleNotFoundError:
    from config_loader import get_config


class TextVectorizer:
    """
    Converts cleaned text into numerical features using TF-IDF.
    Optionally fuses handcrafted numerical features for richer representation.
    Configuration-driven via config.yaml.
    """

    def __init__(self, df: pd.DataFrame, text_col: str = None, config=None):
        self.df = df
        self.config = config if config else get_config()
        self.text_col = text_col if text_col else self.config.get('preprocessing.clean_text_column', 'clean_text')
        self.vectorizer = None
        self.X_vectorized = None  # Store TF-IDF matrix for comparison methods
        self.X_text = None
        self.feature_names = []

    def vectorize_text(self, max_features: int = None, ngram_range: tuple = None,
                      min_df: int = None, max_df: float = None):
        """
        Generates TF-IDF vectors from cleaned text using config values.

        Args:
            max_features: Override config value if provided
            ngram_range: Override config value if provided
            min_df: Override config value if provided
            max_df: Override config value if provided
        """
        print(" Creating TF-IDF features...")

        # Get parameters from config or use overrides
        max_features = max_features if max_features is not None else self.config.max_features
        ngram_range = ngram_range if ngram_range is not None else self.config.ngram_range
        min_df = min_df if min_df is not None else self.config.get('features.tfidf.min_df', 1)
        max_df = max_df if max_df is not None else self.config.get('features.tfidf.max_df', 1.0)

        # Initialize vectorizer with config parameters
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )

        # Fit + transform the text
        self.X_text = self.vectorizer.fit_transform(self.df[self.text_col])
        self.X_vectorized = self.X_text  # Store for later use
        self.feature_names = self.vectorizer.get_feature_names_out()

        print(f" TF-IDF complete: {self.X_text.shape[0]} samples × {self.X_text.shape[1]} features.")
        print(f" Parameters: max_features={max_features}, ngram_range={ngram_range}")
        return self.X_text

    def add_extra_features(self, feature_cols=None):
        """
        Concatenates extra numeric features (e.g., sentiment, word_count, lexical_diversity)
        with TF-IDF text features. Uses config.yaml if feature_cols not specified.

        Args:
            feature_cols: List of feature column names. If None, uses config.
        """
        from scipy.sparse import csr_matrix

        if feature_cols is None:
            feature_cols = self.config.extra_features

        print(f" Adding extra features: {feature_cols}")

        # Extract numeric feature values
        X_extra = self.df[feature_cols].fillna(0).values

        # Combine sparse TF-IDF matrix with dense numeric array
        X_combined = hstack([self.X_text, X_extra])

        # Convert to CSR format (hstack returns COO by default, which causes scaler issues)
        X_combined = csr_matrix(X_combined)

        print(f" Combined feature shape: {X_combined.shape}")
        return X_combined
