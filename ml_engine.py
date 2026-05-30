"""
Augury ML Analyst — ML Engine
Phase 3: All 9 models (6 regression + 3 classification),
         large-dataset detection, best model selection.
"""

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LARGE_DATASET_THRESHOLD = 5000  # rows in training set

# Preference order for tie-breaking (simpler first)
REGRESSION_PREFERENCE = [
    "Simple Linear Regression",
    "Multiple Linear Regression",
    "Polynomial Regression",
    "Decision Tree Regression",
    "Support Vector Regression",
    "Random Forest Regression",
]
CLASSIFICATION_PREFERENCE = [
    "Naive Bayes",
    "Logistic Regression",
    "K-Nearest Neighbors",
]


def is_large_dataset(X_train):
    """Return True if training set exceeds the large-dataset threshold."""
    return len(X_train) > LARGE_DATASET_THRESHOLD


# ═══════════════════════════════════════════════════════════════════════════
# REGRESSION
# ═══════════════════════════════════════════════════════════════════════════

def run_regression(X_train, X_test, y_train, y_test):
    """
    Train all 6 regression models and return results dict.

    Returns
    -------
    results : dict
        {model_name: {score, model, y_pred, skipped, reason, scaler, poly_degree}}
    log : list[str]
        Terminal log lines produced during training.
    """
    results = {}
    log = []
    large = is_large_dataset(X_train)

    if large:
        log.append(
            "[WARNING] Large dataset detected (>5000 training rows). "
            "Applying performance-safe model variants."
        )

    # --- R1: Simple Linear Regression (first feature only) ----------------
    name = "Simple Linear Regression"
    log.append(f"[MODEL] Training {name}...")
    try:
        X_tr_simple = X_train[:, 0].reshape(-1, 1) if X_train.ndim > 1 else X_train.reshape(-1, 1)
        X_te_simple = X_test[:, 0].reshape(-1, 1) if X_test.ndim > 1 else X_test.reshape(-1, 1)
        model = LinearRegression()
        model.fit(X_tr_simple, y_train)
        y_pred = model.predict(X_te_simple)
        score = r2_score(y_test, y_pred)
        results[name] = {
            "score": score, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None, "scaler": None,
        }
        log.append(f"[MODEL] {name}... R²={score:.4f}")
    except Exception as e:
        results[name] = {"score": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    # --- R2: Multiple Linear Regression -----------------------------------
    name = "Multiple Linear Regression"
    log.append(f"[MODEL] Training {name}...")
    try:
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)
        results[name] = {
            "score": score, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None, "scaler": None,
        }
        log.append(f"[MODEL] {name}... R²={score:.4f}")
    except Exception as e:
        results[name] = {"score": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    # --- R3: Polynomial Regression ----------------------------------------
    name = "Polynomial Regression"
    degree = 4
    if large:
        degree = 2
        log.append("[WARNING] Polynomial degree reduced from 4 -> 2 to prevent memory overflow.")
    log.append(f"[MODEL] Training {name} (degree={degree})...")
    try:
        poly = PolynomialFeatures(degree=degree)
        X_tr_poly = poly.fit_transform(X_train)
        X_te_poly = poly.transform(X_test)
        model = LinearRegression()
        model.fit(X_tr_poly, y_train)
        y_pred = model.predict(X_te_poly)
        score = r2_score(y_test, y_pred)
        results[name] = {
            "score": score, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None, "scaler": None,
            "poly": poly, "poly_degree": degree,
        }
        log.append(f"[MODEL] {name} (deg={degree})... R²={score:.4f}")
    except Exception as e:
        results[name] = {"score": None, "skipped": True, "reason": str(e), "poly_degree": degree}
        log.append(f"[WARNING] {name} failed: {e}")

    # --- R4: Decision Tree Regression -------------------------------------
    name = "Decision Tree Regression"
    log.append(f"[MODEL] Training {name}...")
    try:
        model = DecisionTreeRegressor(random_state=0)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)
        results[name] = {
            "score": score, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None, "scaler": None,
        }
        log.append(f"[MODEL] {name}... R²={score:.4f}")
    except Exception as e:
        results[name] = {"score": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    # --- R5: Support Vector Regression ------------------------------------
    name = "Support Vector Regression"
    if large:
        log.append("[WARNING] SVR skipped: O(n²) complexity unsafe above 5k rows.")
        results[name] = {
            "score": None, "skipped": True,
            "reason": "O(n²) complexity unsafe above 5k rows",
        }
    else:
        log.append(f"[MODEL] Training {name}...")
        try:
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_train)
            X_te_sc = scaler.transform(X_test)
            model = SVR(kernel='rbf')
            model.fit(X_tr_sc, y_train)
            y_pred = model.predict(X_te_sc)
            score = r2_score(y_test.ravel(), y_pred.ravel())
            results[name] = {
                "score": score, "model": model, "y_pred": y_pred,
                "skipped": False, "reason": None, "scaler": scaler,
            }
            log.append(f"[MODEL] {name}... R²={score:.4f}")
        except Exception as e:
            results[name] = {"score": None, "skipped": True, "reason": str(e)}
            log.append(f"[WARNING] {name} failed: {e}")

    # --- R6: Random Forest Regression -------------------------------------
    name = "Random Forest Regression"
    n_est = 10
    log.append(f"[MODEL] Training {name} (n_estimators={n_est})...")
    try:
        model = RandomForestRegressor(n_estimators=n_est, random_state=0)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)
        results[name] = {
            "score": score, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None, "scaler": None,
        }
        log.append(f"[MODEL] {name}... R²={score:.4f}")
    except Exception as e:
        results[name] = {"score": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    return results, log


# ═══════════════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════

def run_classification(X_train, X_test, y_train, y_test):
    """
    Train all 3 classification models and return results dict.

    Returns
    -------
    results : dict
        {model_name: {accuracy, cm, model, y_pred, skipped, reason}}
    log : list[str]
        Terminal log lines produced during training.
    """
    results = {}
    log = []
    large = is_large_dataset(X_train)

    if large:
        log.append(
            "[WARNING] Large dataset detected (>5000 training rows). "
            "Applying performance-safe model variants."
        )

    # --- C1: Logistic Regression ------------------------------------------
    name = "Logistic Regression"
    log.append(f"[MODEL] Training {name}...")
    try:
        model = LogisticRegression(max_iter=1000, random_state=0)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        results[name] = {
            "accuracy": acc, "cm": cm, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None,
        }
        log.append(f"[MODEL] {name}... Accuracy={acc:.4f}")
    except Exception as e:
        results[name] = {"accuracy": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    # --- C2: K-Nearest Neighbors ------------------------------------------
    name = "K-Nearest Neighbors"
    if large:
        n_neighbors = 10
        algorithm = 'ball_tree'
        log.append(
            "[WARNING] KNN optimized for large dataset: ball_tree algorithm, k=10."
        )
    else:
        n_neighbors = 5
        algorithm = 'auto'
    log.append(f"[MODEL] Training {name} (k={n_neighbors})...")
    try:
        model = KNeighborsClassifier(n_neighbors=n_neighbors, algorithm=algorithm)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        results[name] = {
            "accuracy": acc, "cm": cm, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None,
        }
        log.append(f"[MODEL] {name} (k={n_neighbors})... Accuracy={acc:.4f}")
    except Exception as e:
        results[name] = {"accuracy": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    # --- C3: Naive Bayes --------------------------------------------------
    name = "Naive Bayes"
    log.append(f"[MODEL] Training {name}...")
    try:
        model = GaussianNB()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        results[name] = {
            "accuracy": acc, "cm": cm, "model": model, "y_pred": y_pred,
            "skipped": False, "reason": None,
        }
        log.append(f"[MODEL] {name}... Accuracy={acc:.4f}")
    except Exception as e:
        results[name] = {"accuracy": None, "skipped": True, "reason": str(e)}
        log.append(f"[WARNING] {name} failed: {e}")

    return results, log


# ═══════════════════════════════════════════════════════════════════════════
# BEST MODEL SELECTION
# ═══════════════════════════════════════════════════════════════════════════

def select_best_model(results, task_type):
    """
    Select the best model from results.

    Parameters
    ----------
    results : dict   — output from run_regression or run_classification
    task_type : str  — 'regression' or 'classification'

    Returns
    -------
    (best_model_name, reason_string)
    """
    score_key = "score" if task_type == "regression" else "accuracy"
    metric_label = "R²" if task_type == "regression" else "Accuracy"
    preference = (
        REGRESSION_PREFERENCE if task_type == "regression"
        else CLASSIFICATION_PREFERENCE
    )

    # Filter to non-skipped models with valid scores
    candidates = {
        name: info[score_key]
        for name, info in results.items()
        if not info.get("skipped", False) and info.get(score_key) is not None
    }

    if not candidates:
        return None, "No models produced valid scores."

    # Sort by score descending, then by preference order (ascending = simpler)
    def sort_key(item):
        name, sc = item
        pref_idx = preference.index(name) if name in preference else 999
        return (-sc, pref_idx)

    ranked = sorted(candidates.items(), key=sort_key)

    best_name, best_score = ranked[0]

    # Check for near-ties (within 0.001)
    tied = [n for n, s in ranked if abs(s - best_score) <= 0.001]
    if len(tied) > 1:
        # Pick simplest among tied
        def pref_order(n):
            return preference.index(n) if n in preference else 999
        best_name = min(tied, key=pref_order)
        reason = (
            f"{best_name} selected as best model ({metric_label}={best_score:.4f}). "
            f"Tied within 0.001 with {', '.join(t for t in tied if t != best_name)}; "
            f"chosen as the simpler model by preference order."
        )
    else:
        reason = (
            f"{best_name} achieved the highest {metric_label} score of "
            f"{best_score:.4f}, outperforming all other models."
        )

    return best_name, reason


# ═══════════════════════════════════════════════════════════════════════════
# MODEL EXPLANATIONS
# ═══════════════════════════════════════════════════════════════════════════

MODEL_EXPLANATIONS = {
    "Simple Linear Regression": (
        "Simple Linear Regression fits a straight line between one feature and "
        "the target variable. It works best when there is a clear linear "
        "relationship between a single predictor and the outcome."
    ),
    "Multiple Linear Regression": (
        "Multiple Linear Regression extends simple linear regression to use "
        "all available features simultaneously. It finds the best-fit "
        "hyperplane that minimises the sum of squared residuals."
    ),
    "Polynomial Regression": (
        "Polynomial Regression models non-linear relationships by adding "
        "polynomial terms (x², x³, …) as features. This allows the model to "
        "capture curves and bends that a straight line would miss."
    ),
    "Decision Tree Regression": (
        "Decision Tree Regression splits the data into regions using "
        "if-then rules, predicting the mean target value within each region. "
        "It handles non-linear patterns and feature interactions naturally."
    ),
    "Support Vector Regression": (
        "Support Vector Regression (SVR) uses a kernel trick to map data into "
        "a higher-dimensional space, finding a tube around the best-fit "
        "function that tolerates small errors. It excels with complex, "
        "non-linear data but is computationally expensive on large datasets."
    ),
    "Random Forest Regression": (
        "Random Forest Regression trains multiple decision trees on random "
        "subsets of the data and averages their predictions. This reduces "
        "overfitting and usually produces more stable, accurate results than "
        "a single tree."
    ),
    "Logistic Regression": (
        "Logistic Regression models the probability of class membership using "
        "a sigmoid function. Despite its name, it is a classification "
        "algorithm that works best when classes are linearly separable."
    ),
    "K-Nearest Neighbors": (
        "K-Nearest Neighbors (KNN) classifies a data point by looking at the "
        "k closest training examples and taking a majority vote. It makes no "
        "assumptions about data distribution but can be slow on large datasets."
    ),
    "Naive Bayes": (
        "Naive Bayes applies Bayes' theorem with the assumption that features "
        "are independent given the class. It is extremely fast, works well "
        "with high-dimensional data, and is surprisingly effective despite "
        "the independence assumption."
    ),
}


def get_model_explanation(model_name):
    """Return a plain-English explanation of the given model."""
    return MODEL_EXPLANATIONS.get(
        model_name,
        f"{model_name}: no explanation available."
    )
