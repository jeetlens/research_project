# Feature Validation Guide

## Overview

This guide explains how to validate the utility of features in your mental health classification project. Feature validation helps you understand which features contribute most to model performance and identify redundant or useless features.

---

## Quick Start

### 1. Run Feature Importance Analysis

After training your model, run the feature importance analysis:

```bash
python src/feature_importance_analysis.py
```

This will:
- Extract all features from your dataset
- Run 6 validation tests
- Generate reports in `outputs/feature_validation/`
- Provide recommendations

### 2. Review Results

Check the generated reports:
```bash
ls outputs/feature_validation/
```

Files generated:
- `mutual_information_results.csv` - Feature relevance scores
- `univariate_anova_results.csv` - Statistical significance
- `model_importance_results.csv` - Model-based importance
- `ablation_results.csv` - Feature group importance
- `incremental_results.csv` - Cumulative performance
- `high_correlations_results.csv` - Redundant features
- `feature_importance_comparison.png` - Visual comparison

---

## Validation Methods

### Method 1: Mutual Information Test

**What it measures:** Dependency between each feature and the target variable.

**Interpretation:**
- Higher score = more informative feature
- Score of 0 = feature provides no information
- Scores > 0.01 are generally useful

**When to use:** First-pass feature ranking

**Example output:**
```
Top 10 features by Mutual Information:
   1. topic_3                  Score: 0.1245
   2. vader_sentiment          Score: 0.0876
   3. modal_ratio              Score: 0.0654
```

**Action:** Remove features with MI < 0.001

---

### Method 2: Univariate Statistical Test (ANOVA F-test)

**What it measures:** Statistical significance of each feature for classification.

**Interpretation:**
- Higher F-score = stronger discriminative power
- p-value < 0.05 = statistically significant
- Non-significant features (p > 0.05) may be noise

**When to use:** Confirming statistical validity of features

**Example output:**
```
Top 10 features by ANOVA F-score:
feature                    score      p_value    significant
vader_sentiment           45.234     0.0001     True
topic_3                   32.876     0.0003     True
avg_word_length            2.143     0.1234     False
```

**Action:** Consider removing features with p-value > 0.05

---

### Method 3: Model-Based Importance

**What it measures:** Magnitude of feature coefficients in Logistic Regression.

**Interpretation:**
- Higher coefficient = stronger influence on predictions
- Shows which features the model actually uses
- Domain-specific: may favor certain feature types

**When to use:** Understanding model behavior

**Example output:**
```
Top 10 features by Logistic Regression coefficients:
feature                    importance
vader_sentiment           2.3456
topic_3                   1.8765
modal_ratio               1.2345
```

**Action:** Features with very low importance (<0.01) can be removed

---

### Method 4: Ablation Study

**What it measures:** Performance drop when removing feature groups.

**Interpretation:**
- Large F1 drop = important feature group
- Small/negative drop = group may be redundant
- Identifies which feature types matter most

**When to use:** Deciding which feature categories to keep

**Example output:**
```
Feature Group Importance (Ablation Study):
 - topics        : F1 drop = +0.0234 (+3.12%)   ← Important!
 - sentiment     : F1 drop = +0.0156 (+2.08%)   ← Important!
 - punctuation   : F1 drop = +0.0023 (+0.31%)   ← Marginal
 - linguistic    : F1 drop = -0.0012 (-0.16%)   ← Redundant!
```

**Action:**
- Keep groups with drop > 1%
- Remove groups with negative drop

---

### Method 5: Incremental Feature Addition

**What it measures:** Cumulative performance as features are added.

**Interpretation:**
- Shows optimal feature set size
- Identifies point of diminishing returns
- Helps avoid overfitting from too many features

**When to use:** Optimizing feature set size

**Example output:**
```
Incremental Feature Addition:
 + Added tfidf       :  2000 features → F1 = 0.6834
 + Added topics      :  2010 features → F1 = 0.7123  ← +2.89%
 + Added sentiment   :  2011 features → F1 = 0.7234  ← +1.11%
 + Added punctuation :  2014 features → F1 = 0.7245  ← +0.11%
 + Added linguistic  :  2017 features → F1 = 0.7243  ← -0.02% (no gain!)
```

**Action:** Stop adding features when F1 increase < 0.5%

---

### Method 6: Correlation Analysis

**What it measures:** Highly correlated features (potential redundancy).

**Interpretation:**
- |correlation| > 0.8 = highly similar features
- Redundant features don't add new information
- Can cause multicollinearity issues

**When to use:** Reducing feature redundancy

**Example output:**
```
High Correlation Pairs (|r| >= 0.8):
feature_1           feature_2           correlation
topic_1             topic_3             0.87
modal_ratio         negation_ratio      0.82
word_count          char_count          0.95
```

**Action:** Remove one feature from each highly correlated pair

---

## Programmatic Usage

### Basic Usage

```python
from feature_validation import validate_features

# After preparing features
validator = validate_features(X, y, feature_names)

# Access results
mi_results = validator.results['mutual_information']
ablation_results = validator.results['ablation']
```

### Custom Validation

```python
from feature_validation import FeatureValidator

validator = FeatureValidator(X, y, feature_names, config)

# Run specific tests
validator.mutual_information_test(top_k=50)
validator.ablation_study({
    'new_features': ['modal_ratio', 'negation_ratio'],
    'old_features': ['first_person_ratio', 'absolutist_ratio']
})

# Generate report
validator.generate_report(output_dir='custom_output/')
```

### Feature Group Ablation

```python
feature_groups = {
    'new_linguistic': ['modal_ratio', 'negation_ratio', 'social_ratio'],
    'new_punctuation': ['punct_!!!_count', 'punct_dotdotdot_count'],
    'topics': [f'topic_{i}' for i in range(10)]
}

ablation_df = validator.ablation_study(feature_groups)
```

---

## Decision Framework

### Should I Keep This Feature?

Use this decision tree:

```
1. Is MI score > 0.01?
   NO → Remove
   YES → Continue to 2

2. Is p-value < 0.05?
   NO → Remove (unless domain-important)
   YES → Continue to 3

3. Is it in top 30 by model importance?
   NO → Consider removing
   YES → Continue to 4

4. Is it highly correlated (|r| > 0.8) with another feature?
   YES → Remove one of the pair
   NO → KEEP FEATURE
```

### Should I Keep This Feature Group?

```
1. Ablation F1 drop > 1%?
   NO → Remove group
   YES → Continue to 2

2. Incremental addition shows F1 gain > 0.5%?
   NO → Remove group
   YES → KEEP GROUP
```

---

## Real-World Example

### Scenario: Validating New Linguistic Features

**Goal:** Determine if new features (modal_ratio, negation_ratio, social_ratio) improve model.

**Step 1: Run analysis**
```bash
python src/feature_importance_analysis.py
```

**Step 2: Check Mutual Information**
```
Results:
  modal_ratio      MI = 0.0234  (Rank: 45)  ← Moderate
  negation_ratio   MI = 0.0012  (Rank: 156) ← Low
  social_ratio     MI = 0.0087  (Rank: 89)  ← Moderate
```

**Step 3: Check Ablation**
```
Ablation results:
  linguistic group: F1 drop = +0.0045 (+0.62%)  ← Marginal
```

**Step 4: Check Incremental**
```
Incremental results:
  + linguistic: F1 = 0.7234 → 0.7239 (+0.05%)  ← Minimal gain
```

**Decision:**
- **modal_ratio**: KEEP (decent MI, rank 45)
- **negation_ratio**: REMOVE (very low MI)
- **social_ratio**: BORDERLINE (test without in next experiment)

**Verdict:** Linguistic features provide minimal improvement. Consider removing to reduce complexity.

---

## Comparison with Baseline

### Before (6 features):
```
Features: word_count, lexical_diversity, first_person_ratio,
          absolutist_ratio, neg_emotion_ratio, vader_sentiment

F1-macro: 0.7123
Feature count: 2006
```

### After (20 features):
```
Features: word_count, avg_word_length, vader_sentiment,
          punct_dotdotdot_count, punct_!!!_count, punct_qq_count,
          modal_ratio, negation_ratio, social_ratio, topic_0-9

F1-macro: 0.7245 (+0.0122, +1.71%)
Feature count: 2020
```

### Validation Results:
```
✓ Topics: F1 drop = +0.0234 (+3.12%)      → KEEP
✓ Punctuation: F1 drop = +0.0023 (+0.31%) → KEEP
✗ Linguistic: F1 drop = +0.0012 (+0.16%)  → REMOVE
```

### Final Recommendation:
Keep topics and punctuation features. Remove linguistic features (minimal contribution).

**Optimal feature set:** word_count, avg_word_length, vader_sentiment, punctuation (3), topics (10) = **14 handcrafted features**

---

## Best Practices

### 1. **Validate Early and Often**
- Run validation after every feature engineering iteration
- Don't wait until final model to check feature utility

### 2. **Use Multiple Methods**
- Different methods capture different aspects
- Consensus across methods = robust evidence

### 3. **Consider Domain Knowledge**
- Some features may be theoretically important even if statistically weak
- Balance data-driven and domain-driven decisions

### 4. **Test on Hold-Out Set**
- Validate feature importance on separate data
- Avoid overfitting to validation metrics

### 5. **Document Decisions**
- Keep track of which features were removed and why
- Maintain experiment logs

### 6. **Version Your Features**
```bash
# Save feature sets
cp config.yaml experiments/config_v1_baseline_features.yaml
# Modify features
cp config.yaml experiments/config_v2_with_topics.yaml
```

---

## Common Pitfalls

### ❌ Removing features based on single metric
**Solution:** Use multiple validation methods

### ❌ Keeping all features "just in case"
**Solution:** More features ≠ better model. Prune aggressively.

### ❌ Ignoring correlation analysis
**Solution:** Redundant features waste computation and can hurt generalization

### ❌ Not testing incremental addition
**Solution:** May add features with zero marginal benefit

### ❌ Forgetting computational cost
**Solution:** Topic features (LDA) are slow. Validate they're worth it.

---

## Troubleshooting

### "All my new features have low importance"
- Check if they're redundant with TF-IDF features
- Try feature scaling/normalization
- Verify feature extraction logic is correct

### "Ablation shows negative F1 drop"
- Feature group may be redundant or harmful
- Remove it to improve model

### "High correlation between all topic features"
- Normal for LDA topics
- Consider reducing n_topics from 10 to 5

### "Feature validation takes too long"
- Use `quick=True` flag: `validate_features(X, y, names, quick=True)`
- Reduce sample size for LDA
- Skip ablation/incremental tests

---

## Next Steps

After validating features:

1. **Update config.yaml** with optimal feature set
2. **Re-train model** with validated features
3. **Compare performance** to baseline
4. **Document improvements** in experiment log
5. **Iterate** if results are unsatisfactory

---

## Additional Resources

- `src/feature_validation.py` - Validation utility source code
- `src/feature_importance_analysis.py` - Analysis script
- `outputs/feature_validation/` - Generated reports

For questions, review the code comments or consult the CONFIG_GUIDE.md.
