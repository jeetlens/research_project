# =======================================
#   ENHANCED FEATURE EXTRACTION MODULE
# =======================================

import re
import numpy as np
import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.decomposition import LatentDirichletAllocation

try:
    from src.config_loader import get_config
except ModuleNotFoundError:
    from config_loader import get_config

vader = SentimentIntensityAnalyzer()

# Linguistic feature lexicons
PUNCT_PATTERNS = ["!!!", r"\.\.\.", r"\?\?"]
MODAL_VERBS = {"should", "must", "need", "could", "might", "would"}
NEGATIONS = {"no", "not", "never", "none", "nothing"}
SOCIAL_WORDS = {"friend", "family", "people", "everyone", "they", "someone", "together"}

# Legacy lexicons (kept for backward compatibility)
FIRST_PERSON = {"i", "me", "my", "mine", "myself"}
ABSOLUTIST = {"always", "never", "nothing", "none", "completely", "totally", "absolutely", "entirely", "forever"}
NEG_WORDS = {"sad", "tired", "hurt", "empty", "alone", "worthless", "hopeless", "die", "suicide", "kill"}


# =======================================
#   HELPER FUNCTIONS
# =======================================

def get_nested(config, path, default=None):
    """
    Safely access nested config values using dot notation.

    Args:
        config: Config object or dict
        path: Dot-separated path (e.g., 'advanced_features.include_topic_features')
        default: Default value if path not found

    Returns:
        Value at path or default
    """
    keys = path.split('.')
    current = config._config if hasattr(config, '_config') else config

    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default

    return current


class FeatureExtractor:
    """
    Enhanced feature extraction with linguistic, sentiment, and topic features.
    Supports both legacy and new feature sets.

    Optimizations:
    - Compiled regex patterns for speed
    - LDA sampling for large datasets
    - Feature caching to avoid recomputation
    - Parallel LDA computation
    - Feature sanity validation
    """

    def __init__(self, df, config=None):
        self.df = df
        self.config = config if config else get_config()
        self.feature_groups = {}  # Will store feature group metadata

        # Pre-compile regex patterns for performance
        self.compiled_patterns = [re.compile(p) for p in PUNCT_PATTERNS]

    def run(self):
        """
        Extract all features and return enhanced dataframe.
        """
        df = self.df.copy()

        print("\n[Feature Extraction] Starting...")

        # ----- Base text statistics -----
        print(" Extracting basic text statistics...")
        df['char_count'] = df['clean_text'].apply(len)
        df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))
        df['avg_word_length'] = df['clean_text'].apply(
            lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0
        )

        base_features = ['char_count', 'word_count', 'avg_word_length']

        # ----- Sentiment features -----
        print(" Extracting sentiment features...")
        df['vader_sentiment'] = df['clean_text'].apply(
            lambda x: vader.polarity_scores(x)['compound']
        )

        sentiment_features = ['vader_sentiment']

        # ----- Punctuation pattern counts (optimized with compiled regex) -----
        print(" Extracting punctuation patterns...")
        punct_features = []

        for pattern_obj in self.compiled_patterns:
            pattern_str = pattern_obj.pattern
            col = pattern_str.replace("\\", "").replace(".", "dot").replace("?", "q")
            col_name = f'punct_{col}_count'
            df[col_name] = df['clean_text'].apply(lambda x: len(pattern_obj.findall(x)))
            punct_features.append(col_name)

        # ----- Linguistic ratio features -----
        print(" Extracting linguistic ratios...")

        def count_ratio(words, vocab):
            """Calculate ratio of words from vocabulary"""
            wc = len(words)
            return sum(1 for w in words if w in vocab) / wc if wc else 0

        df['modal_ratio'] = df['clean_text'].apply(
            lambda x: count_ratio(x.lower().split(), MODAL_VERBS)
        )
        df['negation_ratio'] = df['clean_text'].apply(
            lambda x: count_ratio(x.lower().split(), NEGATIONS)
        )
        df['social_ratio'] = df['clean_text'].apply(
            lambda x: count_ratio(x.lower().split(), SOCIAL_WORDS)
        )

        linguistic_features = ['modal_ratio', 'negation_ratio', 'social_ratio']

        # ----- Topic features (LDA with optimization) -----
        topic_features = []

        if get_nested(self.config, 'advanced_features.include_topic_features', True):
            print(" Extracting topic features (LDA)...")
            n_topics = get_nested(self.config, 'advanced_features.n_topics', 10)
            seed = get_nested(self.config, 'experiment.seed', 42)

            # Check for cached LDA features
            cache_path = 'outputs/lda_features.pkl'
            cache_metadata_path = 'outputs/lda_metadata.pkl'
            use_cache = False

            if os.path.exists(cache_path) and os.path.exists(cache_metadata_path):
                try:
                    metadata = pickle.load(open(cache_metadata_path, 'rb'))
                    # Verify cache is valid (same n_topics and dataset size)
                    if (metadata.get('n_topics') == n_topics and
                        metadata.get('n_samples') == len(df)):
                        print(f"  → Loading cached LDA features...")
                        topic_probs = pickle.load(open(cache_path, 'rb'))
                        use_cache = True
                except Exception as e:
                    print(f"  ⚠ Cache load failed: {e}. Recomputing...")
                    use_cache = False

            if not use_cache:
                # Create vectorizer with dynamic min_df
                n_samples = len(df)
                # Use min_df=2 for large datasets, min_df=1 for small samples
                min_df = 2 if n_samples > 100 else 1

                vectorizer = CountVectorizer(
                    max_features=1000,
                    stop_words='english',
                    min_df=min_df
                )
                X_counts = vectorizer.fit_transform(df['clean_text'])

                # Optimized LDA with sampling for large datasets
                n_samples = X_counts.shape[0]
                sample_size = min(20000, n_samples)  # Limit training to 20k samples

                print(f"  → Training LDA on {sample_size}/{n_samples} samples...")

                lda = LatentDirichletAllocation(
                    n_components=n_topics,
                    random_state=seed,
                    max_iter=10,  # Reduced for speed
                    learning_method='online',  # More efficient
                    n_jobs=-1  # Parallel computation
                )

                # Fit on sample, transform on all
                if sample_size < n_samples:
                    lda.fit(X_counts[:sample_size])
                    topic_probs = lda.transform(X_counts)
                else:
                    topic_probs = lda.fit_transform(X_counts)

                # Cache results
                os.makedirs('outputs', exist_ok=True)
                pickle.dump(topic_probs, open(cache_path, 'wb'))
                pickle.dump({
                    'n_topics': n_topics,
                    'n_samples': n_samples,
                    'seed': seed
                }, open(cache_metadata_path, 'wb'))
                print(f"  → Cached LDA features to {cache_path}")

            # Add topic features to dataframe
            topic_df = pd.DataFrame(
                topic_probs,
                columns=[f'topic_{i}' for i in range(n_topics)]
            )
            df = pd.concat([df.reset_index(drop=True), topic_df.reset_index(drop=True)], axis=1)

            topic_features = [f'topic_{i}' for i in range(n_topics)]
            print(f"  → Generated {n_topics} topic features")

        # ----- Feature Sanity Validation -----
        print(" Validating features...")

        nan_count = df.isna().sum().sum()
        if nan_count > 0:
            print(f"  ⚠ Warning: {nan_count} missing values detected. Filling with 0...")
            df = df.fillna(0)

        inf_count = np.isinf(df.select_dtypes(include=[np.number]).values).sum()
        if inf_count > 0:
            print(f"  ⚠ Warning: {inf_count} infinite values detected. Replacing with 0...")
            df = df.replace([np.inf, -np.inf], 0)

        # ----- Store Feature Group Metadata -----
        self.feature_groups = {
            'base': base_features,
            'sentiment': sentiment_features,
            'punctuation': punct_features,
            'linguistic': linguistic_features,
            'topics': topic_features
        }

        # Store as dataframe attribute for downstream use
        df.attrs['feature_groups'] = self.feature_groups

        print(f"[Feature Extraction] Complete. Total features: {df.shape[1]}")
        print(f"  Feature groups:")
        for group, features in self.feature_groups.items():
            print(f"    - {group:15s}: {len(features)} features")

        return df

    # ----- Legacy methods (backward compatibility) -----

    def add_length_features(self):
        """Legacy method: Basic length features"""
        self.df['word_count'] = self.df['clean_text'].apply(lambda x: len(x.split()))
        return self

    def add_lexical_diversity(self):
        """Legacy method: Lexical diversity"""
        def diversity(text):
            words = text.split()
            return len(set(words)) / (len(words) + 1)
        self.df['lexical_diversity'] = self.df['clean_text'].apply(diversity)
        return self

    def add_psycholinguistic_features(self):
        """Legacy method: Psycholinguistic features"""
        def extract(text):
            words = text.split()
            wc = len(words) if len(words) > 0 else 1
            fp = sum(w in FIRST_PERSON for w in words) / wc
            ab = sum(w in ABSOLUTIST for w in words) / wc
            ne = sum(w in NEG_WORDS for w in words) / wc
            return fp, ab, ne

        self.df[['first_person_ratio', 'absolutist_ratio', 'neg_emotion_ratio']] = \
            self.df['clean_text'].apply(lambda x: extract(x)).tolist()

        return self

    def add_sentiment(self):
        """Legacy method: Sentiment"""
        self.df['vader_sentiment'] = self.df['clean_text'].apply(
            lambda x: vader.polarity_scores(x)['compound']
        )
        return self

    def run_legacy(self):
        """Legacy pipeline: Original features only"""
        return (self.add_length_features()
                .add_lexical_diversity()
                .add_psycholinguistic_features()
                .add_sentiment()
                .df)
