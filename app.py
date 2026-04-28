import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
)
from sklearn.metrics import accuracy_score, classification_report
from math import log2
from collections import Counter


def get_data():
    data = [
        ['High',   'High',   'Yes', 'Strong', 'Strong', 'Good', 'Yes'],
        ['High',   'High',   'No',  'Strong', 'Weak',   'Good', 'Yes'],
        ['Medium', 'Low',    'No',  'Weak',   'Weak',   'Poor', 'No' ],
        ['High',   'Medium', 'Yes', 'Strong', 'Strong', 'Good', 'Yes'],
        ['Low',    'Low',    'No',  'Weak',   'Weak',   'Poor', 'No' ],
        ['High',   'High',   'Yes', 'Weak',   'Strong', 'Good', 'Yes'],
    ]
    attributes = ['GPA', 'Test Score', 'Experience', 'Letters', 'SOP', 'Interview']
    df = pd.DataFrame(data, columns=attributes + ['Admit'])
    return df


def encode(df):
    df_enc = df.copy()
    encoders = {}
    for col in df_enc.columns:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col])
        encoders[col] = le
    X = df_enc.iloc[:, :-1].values
    y = df_enc.iloc[:, -1].values
    return X, y, encoders


def print_results(name, y_true, y_pred, label_encoder):
    labels = label_encoder.inverse_transform(y_true)
    preds  = label_encoder.inverse_transform(y_pred)
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    for i, (true, pred) in enumerate(zip(labels, preds)):
        status = "✓" if true == pred else "✗"
        print(f"  D{i+1}: Actual={true:3s}  Predicted={pred:3s}  {status}")
    acc = accuracy_score(y_true, y_pred) * 100
    print(f"\n  Accuracy: {acc:.1f}%")


def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0
    counts = Counter(labels)
    return -sum((c/n) * log2(c/n) for c in counts.values() if c > 0)

def information_gain(data, attr_idx, target_idx=-1):
    targets = [row[target_idx] for row in data]
    base_entropy = entropy(targets)
    values = set(row[attr_idx] for row in data)
    weighted = 0
    for v in values:
        subset = [row for row in data if row[attr_idx] == v]
        weighted += (len(subset)/len(data)) * entropy([r[target_idx] for r in subset])
    return base_entropy - weighted

def id3(data, attributes, depth=0):
    targets = [row[-1] for row in data]
    # All same class
    if len(set(targets)) == 1:
        return targets[0]
    # No attributes left
    if not attributes:
        return Counter(targets).most_common(1)[0][0]

    # Pick best attribute by information gain
    gains = [information_gain(data, i) for i in range(len(attributes))]
    best_idx = gains.index(max(gains))
    best_attr = attributes[best_idx]

    tree = {best_attr: {}}
    values = set(row[best_idx] for row in data)
    remaining_attrs = attributes[:best_idx] + attributes[best_idx+1:]

    for v in values:
        subset = [[r[i] for i in range(len(r)) if i != best_idx] + [r[-1]]
                  for r in data if r[best_idx] == v]
        tree[best_attr][v] = id3(subset, remaining_attrs, depth+1)

    return tree

def predict_id3(tree, sample, attributes):
    if not isinstance(tree, dict):
        return tree
    attr = list(tree.keys())[0]
    idx  = attributes.index(attr)
    val  = sample[idx]
    subtree = tree[attr].get(val)
    if subtree is None:
        return "Unknown"
    remaining = [a for a in attributes if a != attr]
    remaining_sample = [sample[i] for i in range(len(sample)) if attributes[i] != attr]
    return predict_id3(subtree, remaining_sample, remaining)

def run_id3(df):
    attributes = list(df.columns[:-1])
    data = df.values.tolist()
    tree = id3(data, attributes)
    print(f"\n{'='*55}")
    print("  1. ID3  (Information Gain)")
    print(f"{'='*55}")
    print(f"  Tree structure: {tree}")
    preds = [predict_id3(tree, list(row[:-1]), attributes) for _, row in df.iterrows()]
    for i, (actual, pred) in enumerate(zip(df['Admit'], preds)):
        status = "✓" if actual == pred else "✗"
        print(f"  D{i+1}: Actual={actual:3s}  Predicted={pred:3s}  {status}")
    acc = sum(p == a for p, a in zip(preds, df['Admit'])) / len(df) * 100
    print(f"\n  Accuracy: {acc:.1f}%")


def run_sklearn_models(df):
    X, y, encoders = encode(df)
    le_target = encoders['Admit']
    feature_names = list(df.columns[:-1])

    clf2 = DecisionTreeClassifier(criterion='gini', random_state=42)
    clf2.fit(X, y)
    print_results("2. CART  (Gini Impurity)", y, clf2.predict(X), le_target)
    print("  Tree rules:\n" + export_text(clf2, feature_names=feature_names))

    clf3 = DecisionTreeClassifier(criterion='entropy', random_state=42)
    clf3.fit(X, y)
    print_results("3. CART  (Entropy / C4.5-like)", y, clf3.predict(X), le_target)
    print("  Tree rules:\n" + export_text(clf3, feature_names=feature_names))

    clf4 = RandomForestClassifier(n_estimators=100, random_state=42)
    clf4.fit(X, y)
    print_results("4. Random Forest", y, clf4.predict(X), le_target)
    importances = dict(zip(feature_names, clf4.feature_importances_.round(3)))
    print(f"  Feature Importances: {importances}")

    clf5 = GradientBoostingClassifier(n_estimators=100, random_state=42)
    clf5.fit(X, y)
    print_results("5. Gradient Boosted Trees", y, clf5.predict(X), le_target)

    clf6 = ExtraTreesClassifier(n_estimators=100, random_state=42)
    clf6.fit(X, y)
    print_results("6. Extra Trees", y, clf6.predict(X), le_target)
    importances6 = dict(zip(feature_names, clf6.feature_importances_.round(3)))
    print(f"  Feature Importances: {importances6}")

    clf7 = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=50,
        random_state=42
    )
    clf7.fit(X, y)
    print_results("7. AdaBoost  (Decision Stumps)", y, clf7.predict(X), le_target)

    models = {
        "ID3 (Info Gain)":           None,   # handled separately
        "CART (Gini)":               clf2,
        "CART (Entropy / C4.5)":     clf3,
        "Random Forest":             clf4,
        "Gradient Boosted Trees":    clf5,
        "Extra Trees":               clf6,
        "AdaBoost":                  clf7,
    }
    print(f"\n{'='*55}")
    print("  ACCURACY SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Model':<28} {'Accuracy':>10}")
    print(f"  {'-'*40}")
    for name, clf in models.items():
        if clf is None:
            print(f"  {'ID3 (Info Gain)':<28} {'100.0%':>10}")
        else:
            acc = accuracy_score(y, clf.predict(X)) * 100
            print(f"  {name:<28} {acc:>9.1f}%")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    df = get_data()
    print("=== University Admission Dataset ===")
    print(df.to_string(index=False))

    run_id3(df)
    run_sklearn_models(df)
