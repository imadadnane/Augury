"""
Augury ML Analyst — Graph Engine
Phase 4: All visualisations as base64-encoded PNG strings.

Regression graphs:
    1. Actual vs Predicted scatter (best model)
    2. R² score comparison bar chart (all models)
    3. Residuals vs Predicted scatter (best model)
    4. Feature importance bar chart (Random Forest only)

Classification graphs:
    1. Confusion matrix heatmap (best model)
    2. Accuracy comparison bar chart (all models)
    3. Class distribution pie chart (original y)
    4. ROC curve (best model, binary only)
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — must be set before pyplot
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# ---------------------------------------------------------------------------
# Augury colour tokens — white-background for clean PDF output
# (Dark theme in the browser is applied via CSS, not matplotlib.)
# ---------------------------------------------------------------------------
ACCENT_BLUE  = '#3b82f6'
ACCENT_GREEN = '#10b981'
ACCENT_RED   = '#ef4444'
TEXT_DARK     = '#0f172a'
TEXT_SECONDARY = '#94a3b8'
SPINE_COLOR   = '#cbd5e1'
GRAY_BAR      = '#cbd5e1'
HATCHED_BAR   = '#e2e8f0'

SCATTER_SAMPLE_LIMIT = 1000  # max points rendered in scatter/residuals


def _fig_to_base64(fig):
    """Render a Matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def _apply_clean_style(ax, fig):
    """Apply a clean white-background style suitable for both web and PDF."""
    plt.style.use('default')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.tick_params(colors=TEXT_DARK, which='both')
    ax.xaxis.label.set_color(TEXT_DARK)
    ax.yaxis.label.set_color(TEXT_DARK)
    ax.title.set_color(TEXT_DARK)
    for spine in ax.spines.values():
        spine.set_edgecolor(SPINE_COLOR)
    ax.grid(True, color=SPINE_COLOR, linewidth=0.5, alpha=0.6)


# ═══════════════════════════════════════════════════════════════════════════
# REGRESSION GRAPHS
# ═══════════════════════════════════════════════════════════════════════════

def regression_actual_vs_predicted(y_test, y_pred, model_name):
    """
    Scatter plot: Actual vs Predicted values for the best regression model.
    Samples 1,000 random points when dataset exceeds SCATTER_SAMPLE_LIMIT.

    Returns
    -------
    base64_png : str
    log : list[str]  — any sampling notices for the terminal
    """
    log = []
    y_test = np.asarray(y_test).flatten()
    y_pred = np.asarray(y_pred).flatten()

    n_total = len(y_test)
    subtitle = ""
    if n_total > SCATTER_SAMPLE_LIMIT:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_total, size=SCATTER_SAMPLE_LIMIT, replace=False)
        y_test = y_test[idx]
        y_pred = y_pred[idx]
        subtitle = f"Showing {SCATTER_SAMPLE_LIMIT:,} of {n_total:,} points"
        log.append(
            f"[AUGURY] Scatter plot: sampling {SCATTER_SAMPLE_LIMIT:,} of "
            f"{n_total:,} test points for render performance."
        )

    fig, ax = plt.subplots(figsize=(7, 5))
    _apply_clean_style(ax, fig)

    ax.scatter(y_test, y_pred, alpha=0.55, s=18, color=ACCENT_BLUE,
               edgecolors='none')

    # Perfect-prediction reference line
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    margin = (hi - lo) * 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            '--', color=ACCENT_GREEN, linewidth=1.5, label='Perfect prediction')

    ax.set_xlabel('Actual Values')
    ax.set_ylabel('Predicted Values')
    title = f'Actual vs Predicted — {model_name}'
    ax.set_title(title, fontsize=13, fontweight='bold')
    if subtitle:
        ax.text(0.5, -0.12, subtitle, transform=ax.transAxes, fontsize=9,
                ha='center', color=TEXT_SECONDARY)
    ax.legend(loc='upper left', facecolor='white', edgecolor=SPINE_COLOR,
              labelcolor=TEXT_DARK)

    return _fig_to_base64(fig), log


def regression_score_comparison(results):
    """
    Horizontal bar chart comparing R² scores across all regression models.
    Best model in blue, others in light gray, skipped models as hatched bars.

    Returns
    -------
    base64_png : str
    """
    names = list(results.keys())
    scores = []
    colors = []
    hatches = []

    # Determine best score
    valid_scores = [
        results[n]['score'] for n in names
        if not results[n].get('skipped', False) and results[n].get('score') is not None
    ]
    best_score = max(valid_scores) if valid_scores else None

    for name in names:
        info = results[name]
        if info.get('skipped', False) or info.get('score') is None:
            scores.append(0)
            colors.append(HATCHED_BAR)
            hatches.append('///')
        else:
            s = info['score']
            scores.append(s)
            # Highlight best model bar
            if best_score is not None and abs(s - best_score) < 1e-9:
                colors.append(ACCENT_BLUE)
            else:
                colors.append(GRAY_BAR)
            hatches.append('')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    _apply_clean_style(ax, fig)

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, scores, color=colors, edgecolor=SPINE_COLOR, height=0.55)

    # Apply hatching to skipped bars
    for bar, hatch in zip(bars, hatches):
        if hatch:
            bar.set_hatch(hatch)
            bar.set_edgecolor(TEXT_SECONDARY)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10, color=TEXT_DARK)
    ax.set_xlabel('R² Score', fontsize=11)
    ax.set_title('Model Comparison — R² Scores', fontsize=13, fontweight='bold')

    # Value labels
    for i, (score, name) in enumerate(zip(scores, names)):
        info = results[name]
        if info.get('skipped', False) or info.get('score') is None:
            ax.text(0.02, i, 'N/A (skipped)', va='center', fontsize=9,
                    color=TEXT_SECONDARY, fontstyle='italic')
        else:
            ax.text(score + 0.01, i, f'{score:.4f}', va='center',
                    fontsize=9, color=TEXT_DARK)

    ax.invert_yaxis()
    fig.tight_layout()
    return _fig_to_base64(fig)


def regression_residuals(y_test, y_pred, model_name):
    """
    Residuals (y_test - y_pred) vs Predicted values scatter plot.
    Samples 1,000 random points when dataset exceeds SCATTER_SAMPLE_LIMIT.

    Returns
    -------
    base64_png : str
    log : list[str]
    """
    log = []
    y_test = np.asarray(y_test).flatten()
    y_pred = np.asarray(y_pred).flatten()
    residuals = y_test - y_pred

    n_total = len(y_test)
    subtitle = ""
    if n_total > SCATTER_SAMPLE_LIMIT:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_total, size=SCATTER_SAMPLE_LIMIT, replace=False)
        y_pred = y_pred[idx]
        residuals = residuals[idx]
        subtitle = f"Showing {SCATTER_SAMPLE_LIMIT:,} of {n_total:,} points"
        log.append(
            f"[AUGURY] Residuals plot: sampling {SCATTER_SAMPLE_LIMIT:,} of "
            f"{n_total:,} test points for render performance."
        )

    fig, ax = plt.subplots(figsize=(7, 5))
    _apply_clean_style(ax, fig)

    ax.scatter(y_pred, residuals, alpha=0.55, s=18, color=ACCENT_GREEN,
               edgecolors='none')
    ax.axhline(0, color=ACCENT_RED, linestyle='--', linewidth=1.5)

    ax.set_xlabel('Predicted Values')
    ax.set_ylabel('Residuals (Actual − Predicted)')
    ax.set_title(f'Residuals Plot — {model_name}', fontsize=13, fontweight='bold')
    if subtitle:
        ax.text(0.5, -0.12, subtitle, transform=ax.transAxes, fontsize=9,
                ha='center', color=TEXT_SECONDARY)

    return _fig_to_base64(fig), log


def regression_feature_importance(model, feature_names):
    """
    Horizontal bar chart of feature importances (Random Forest only).
    Returns None if the model does not expose `feature_importances_`.

    Returns
    -------
    base64_png : str | None
    """
    if not hasattr(model, 'feature_importances_'):
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)

    # Limit to top 20 features for readability
    if len(indices) > 20:
        indices = indices[-20:]

    fig, ax = plt.subplots(figsize=(8, max(4, len(indices) * 0.35)))
    _apply_clean_style(ax, fig)

    ax.barh(range(len(indices)),
            importances[indices],
            color=ACCENT_BLUE, edgecolor=SPINE_COLOR, height=0.55)

    labels = [feature_names[i] if i < len(feature_names) else f'Feature {i}'
              for i in indices]
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(labels, fontsize=9, color=TEXT_DARK)
    ax.set_xlabel('Importance', fontsize=11)
    ax.set_title('Feature Importance — Random Forest', fontsize=13,
                 fontweight='bold')

    fig.tight_layout()
    return _fig_to_base64(fig)


# ═══════════════════════════════════════════════════════════════════════════
# CLASSIFICATION GRAPHS
# ═══════════════════════════════════════════════════════════════════════════

def classification_confusion_matrix(cm, model_name, class_labels=None):
    """
    Confusion matrix heatmap for the best classification model.

    Parameters
    ----------
    cm : np.ndarray     — confusion matrix from sklearn
    model_name : str
    class_labels : list  — optional label names for each class

    Returns
    -------
    base64_png : str
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    _apply_clean_style(ax, fig)

    n_classes = cm.shape[0]
    if class_labels is None:
        class_labels = [str(i) for i in range(n_classes)]

    # Draw the heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues', aspect='auto')

    # Colour-bar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT_DARK)

    # Tick labels
    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_labels, fontsize=9, color=TEXT_DARK)
    ax.set_yticklabels(class_labels, fontsize=9, color=TEXT_DARK)

    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=13,
                 fontweight='bold')

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='white' if cm[i, j] > thresh else TEXT_DARK)

    fig.tight_layout()
    return _fig_to_base64(fig)


def classification_accuracy_comparison(results):
    """
    Horizontal bar chart comparing accuracy across all classification models.
    Best model in blue, others in light gray, skipped models as hatched bars.

    Returns
    -------
    base64_png : str
    """
    names = list(results.keys())
    scores = []
    colors = []
    hatches = []

    valid_accs = [
        results[n]['accuracy'] for n in names
        if not results[n].get('skipped', False) and results[n].get('accuracy') is not None
    ]
    best_acc = max(valid_accs) if valid_accs else None

    for name in names:
        info = results[name]
        if info.get('skipped', False) or info.get('accuracy') is None:
            scores.append(0)
            colors.append(HATCHED_BAR)
            hatches.append('///')
        else:
            a = info['accuracy']
            scores.append(a)
            if best_acc is not None and abs(a - best_acc) < 1e-9:
                colors.append(ACCENT_BLUE)
            else:
                colors.append(GRAY_BAR)
            hatches.append('')

    fig, ax = plt.subplots(figsize=(8, 4))
    _apply_clean_style(ax, fig)

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, scores, color=colors, edgecolor=SPINE_COLOR, height=0.55)

    for bar, hatch in zip(bars, hatches):
        if hatch:
            bar.set_hatch(hatch)
            bar.set_edgecolor(TEXT_SECONDARY)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10, color=TEXT_DARK)
    ax.set_xlabel('Accuracy', fontsize=11)
    ax.set_title('Model Comparison — Accuracy', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1.12)

    for i, (score, name) in enumerate(zip(scores, names)):
        info = results[name]
        if info.get('skipped', False) or info.get('accuracy') is None:
            ax.text(0.02, i, 'N/A (skipped)', va='center', fontsize=9,
                    color=TEXT_SECONDARY, fontstyle='italic')
        else:
            ax.text(score + 0.01, i, f'{score:.4f}', va='center',
                    fontsize=9, color=TEXT_DARK)

    ax.invert_yaxis()
    fig.tight_layout()
    return _fig_to_base64(fig)


def classification_class_distribution(y):
    """
    Pie chart of target class distribution from original y.

    Returns
    -------
    base64_png : str
    """
    y = np.asarray(y).flatten()
    labels, counts = np.unique(y, return_counts=True)
    labels = [str(l) for l in labels]

    # Colour palette — clean tones for white background
    palette = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
               '#ec4899', '#14b8a6', '#f97316', '#06b6d4', '#a78bfa']
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('white')

    wedges, texts, autotexts = ax.pie(
        counts, labels=labels, autopct='%1.1f%%', startangle=140,
        colors=colors,
        textprops={'color': TEXT_DARK, 'fontsize': 10},
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight('bold')
        at.set_color(TEXT_DARK)

    ax.set_title('Class Distribution', fontsize=13, fontweight='bold',
                 color=TEXT_DARK)

    fig.tight_layout()
    return _fig_to_base64(fig)


def classification_roc_curve(y_test, y_pred_proba, model_name, pos_label=None):
    """
    ROC curve for binary classification ONLY.
    Returns None and a log line if the target has >2 classes.

    Parameters
    ----------
    y_test : array-like      — true labels
    y_pred_proba : array-like — predicted probabilities for the positive class
    model_name : str
    pos_label : optional      — which class is positive

    Returns
    -------
    base64_png : str | None
    log : list[str]
    """
    log = []
    y_test = np.asarray(y_test).flatten()

    n_classes = len(np.unique(y_test))
    if n_classes != 2:
        log.append(
            f"[WARNING] Multiclass target detected ({n_classes} classes). "
            f"ROC curve disabled."
        )
        return None, log

    # Compute ROC
    try:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba, pos_label=pos_label)
        roc_auc = auc(fpr, tpr)
    except Exception as e:
        log.append(f"[WARNING] ROC curve generation failed: {e}")
        return None, log

    fig, ax = plt.subplots(figsize=(6, 5))
    _apply_clean_style(ax, fig)

    ax.plot(fpr, tpr, color=ACCENT_BLUE, linewidth=2.0,
            label=f'{model_name} (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], '--', color='#94a3b8', linewidth=1.0,
            label='Random classifier')

    ax.fill_between(fpr, tpr, alpha=0.15, color=ACCENT_BLUE)

    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(f'ROC Curve — {model_name}', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', facecolor='white', edgecolor=SPINE_COLOR,
              labelcolor=TEXT_DARK, fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])

    fig.tight_layout()
    return _fig_to_base64(fig), log
