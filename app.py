"""
Augury ML Analyst — Flask Backend
Phase 6: Full integration with edge-case hardening & final QA.
"""

import os
import pickle
import history_tracker
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename
from preprocessing import (
    load_and_validate,
    preprocess,
    detect_task_type,
    DatasetTooLargeError,
    TooManyColumnsError,
)
from ml_engine import (
    run_regression,
    run_classification,
    select_best_model,
    get_model_explanation,
    is_large_dataset,
)
from graph_engine import (
    regression_actual_vs_predicted,
    regression_score_comparison,
    regression_residuals,
    regression_feature_importance,
    classification_confusion_matrix,
    classification_accuracy_comparison,
    classification_class_distribution,
    classification_roc_curve,
)
from sklearn.model_selection import train_test_split

app = Flask(__name__)
app.secret_key = 'aegis-ml-analyst-secret-key-2026'

# Upload config
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB hard cap

# Ensure uploads directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'csv'}

# In-memory store for trained model artefacts (keyed by session id)
_model_store = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Render the main upload page."""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    """Handle CSV file upload, validate, and redirect to configure."""
    # Check if file was submitted
    if 'file' not in request.files:
        return render_template('index.html', error='No file selected.')

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error='No file selected.')

    if not allowed_file(file.filename):
        return render_template('index.html', error='Invalid file type. Only .csv files are accepted.')

    # Save uploaded file
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Validate and load dataset
    try:
        result = load_and_validate(filepath)
    except DatasetTooLargeError as e:
        os.remove(filepath)
        return render_template('index.html', error=str(e))
    except TooManyColumnsError as e:
        os.remove(filepath)
        return render_template('index.html', error=str(e))
    except Exception as e:
        os.remove(filepath)
        return render_template('index.html', error=f'[ERROR] Failed to parse CSV: {e}')

    # Store dataset info in session
    session['filepath'] = filepath
    session['filename'] = filename
    session['n_rows'] = result['n_rows']
    session['n_cols'] = result['n_cols']
    session['columns'] = result['columns']
    session['col_types'] = result['col_types']
    session['size_category'] = result['size_category']
    session['load_log'] = result['log']
    session['uploaded_filename'] = filename

    return redirect(url_for('configure'))


@app.route('/configure')
def configure():
    """Show column selector and task type configuration."""
    # Ensure we have a loaded dataset
    if 'filepath' not in session:
        return redirect(url_for('index'))

    return render_template(
        'configure.html',
        filename=session.get('filename', 'Unknown'),
        n_rows=session.get('n_rows', 0),
        n_cols=session.get('n_cols', 0),
        columns=session.get('columns', []),
        col_types=session.get('col_types', {}),
        size_category=session.get('size_category', 'small'),
        load_log=session.get('load_log', []),
    )


# ═══════════════════════════════════════════════════════════════════════════
# /clear route — reset session and start over
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/clear')
def clear():
    """Clear session data and redirect to upload page."""
    session.clear()
    return redirect(url_for('index'))


# ═══════════════════════════════════════════════════════════════════════════
# /train route (full pipeline)
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/train', methods=['POST'])
def train():
    """Run the full ML pipeline: preprocess → train → evaluate → graph."""
    if 'filepath' not in session:
        return redirect(url_for('index'))

    target_column = request.form.get('target_column')

    if not target_column:
        return redirect(url_for('configure'))

    filepath = session['filepath']
    filename = session.get('filename', 'dataset.csv')
    size_category = session.get('size_category', 'small')

    terminal_log = list(session.get('load_log', []))

    # ── 1. Load raw data ──────────────────────────────────────────────────
    try:
        df = pd.read_csv(filepath, nrows=10000)
    except Exception as e:
        terminal_log.append(f"[ERROR] Failed to read CSV: {e}")
        return render_template('index.html', error=str(e))

    n_rows = len(df)
    n_cols = len(df.columns)
    terminal_log.append(
        f"[AUGURY] Loading dataset... {n_rows} rows × {n_cols} cols"
    )

    if size_category == 'large':
        terminal_log.append(
            "[AUGURY] Dataset size: LARGE (>5000 rows) — "
            "performance-safe variants active"
        )

    # ── 2. Preprocess ─────────────────────────────────────────────────────
    try:
        prep = preprocess(df, target_column)
    except Exception as e:
        terminal_log.append(f"[ERROR] Preprocessing failed: {e}")
        return render_template('index.html', error=f"Preprocessing error: {e}")

    X = prep['X']
    y = prep['y']
    feature_names = prep['feature_names']
    preprocessing_scaler = prep.get('scaler')
    terminal_log.extend(prep['log'])

    # Guard: empty feature set
    if X.shape[1] == 0:
        terminal_log.append("[ERROR] No usable features after preprocessing.")
        return render_template('index.html',
                               error="No usable features found. Check your dataset.")

    # Warn on single-feature dataset
    if X.shape[1] == 1:
        terminal_log.append(
            "[WARNING] Single-feature dataset detected. "
            "Some models may produce identical results."
        )

    # Auto-detect task type
    task_type = detect_task_type(y)
    terminal_log.append(
        f"[AUGURY] Target analyzed. Task type auto-detected: {task_type.upper()}"
    )

    # ── 3. Train/test split ───────────────────────────────────────────────
    X_arr = X.values if hasattr(X, 'values') else np.array(X)
    y_arr = y.values if hasattr(y, 'values') else np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr, test_size=0.2, random_state=0
    )
    terminal_log.append(
        f"[AUGURY] Train/Test split: {len(X_train)} train, {len(X_test)} test"
    )

    # ── 4. Train models ───────────────────────────────────────────────────
    n_features = X_arr.shape[1]
    terminal_log.append(f"[AUGURY] Beginning model training ({n_features} features)...")

    if task_type == 'classification':
        n_classes = len(np.unique(y_arr))
        terminal_log.append(
            f"[AUGURY] Classification target has {n_classes} unique class(es)"
        )

    if task_type == 'regression':
        results, train_log = run_regression(X_train, X_test, y_train, y_test)
    else:
        results, train_log = run_classification(X_train, X_test, y_train, y_test)

    terminal_log.extend(train_log)

    # ── 5. Select best model ──────────────────────────────────────────────
    best_model_name, best_reason = select_best_model(results, task_type)

    if best_model_name is None:
        terminal_log.append("[ERROR] No models produced valid scores.")
        return render_template('index.html',
                               error="All models failed. Check your dataset and try again.")

    score_key = 'score' if task_type == 'regression' else 'accuracy'
    best_score = results[best_model_name][score_key]
    metric_label = 'R²' if task_type == 'regression' else 'Accuracy'

    terminal_log.append(
        f"[SUCCESS] Best model: {best_model_name} "
        f"({metric_label}={best_score:.4f})"
    )

    model_explanation = get_model_explanation(best_model_name)

    # ── 6. Generate graphs ────────────────────────────────────────────────
    terminal_log.append("[AUGURY] Generating visualizations...")
    graphs = []

    best_info = results[best_model_name]
    best_y_pred = best_info.get('y_pred')

    if task_type == 'regression':
        # Actual vs Predicted scatter
        try:
            avp_img, avp_log = regression_actual_vs_predicted(
                y_test, best_y_pred, best_model_name)
            graphs.append({'title': 'Actual vs Predicted', 'data': avp_img})
            terminal_log.extend(avp_log)
        except Exception as e:
            terminal_log.append(f"[WARNING] Actual vs Predicted graph failed: {e}")

        # R² Score comparison bar chart
        try:
            score_img = regression_score_comparison(results)
            graphs.append({'title': 'R\u00B2 Score Comparison', 'data': score_img})
        except Exception as e:
            terminal_log.append(f"[WARNING] Score comparison graph failed: {e}")

        # Residuals plot
        try:
            res_img, res_log = regression_residuals(
                y_test, best_y_pred, best_model_name)
            graphs.append({'title': 'Residuals Plot', 'data': res_img})
            terminal_log.extend(res_log)
        except Exception as e:
            terminal_log.append(f"[WARNING] Residuals graph failed: {e}")

        # Feature importance (tree-based models)
        best_model_obj = best_info.get('model')
        try:
            fi_img = regression_feature_importance(best_model_obj, feature_names)
            if fi_img:
                graphs.append({'title': 'Feature Importance', 'data': fi_img})
        except Exception as e:
            terminal_log.append(f"[WARNING] Feature importance graph failed: {e}")

    else:  # classification
        # Confusion matrix heatmap
        best_cm = best_info.get('cm')
        if best_cm is not None:
            try:
                class_labels = sorted([str(c) for c in np.unique(y_arr)])
                cm_img = classification_confusion_matrix(
                    best_cm, best_model_name, class_labels)
                graphs.append({'title': 'Confusion Matrix', 'data': cm_img})
            except Exception as e:
                terminal_log.append(f"[WARNING] Confusion matrix graph failed: {e}")

        # Accuracy comparison bar chart
        try:
            acc_img = classification_accuracy_comparison(results)
            graphs.append({'title': 'Accuracy Comparison', 'data': acc_img})
        except Exception as e:
            terminal_log.append(f"[WARNING] Accuracy comparison graph failed: {e}")

        # Class distribution pie chart
        try:
            dist_img = classification_class_distribution(y_arr)
            graphs.append({'title': 'Class Distribution', 'data': dist_img})
        except Exception as e:
            terminal_log.append(f"[WARNING] Class distribution graph failed: {e}")

        # ROC curve (binary only)
        best_model_obj = best_info.get('model')
        n_classes_check = len(np.unique(y_test))
        if n_classes_check > 2:
            terminal_log.append(
                f"[AUGURY] Multiclass target ({n_classes_check} classes). "
                f"ROC curve disabled — binary only."
            )
        elif best_model_obj is not None and hasattr(best_model_obj, 'predict_proba'):
            try:
                y_pred_proba = best_model_obj.predict_proba(X_test)
                if y_pred_proba.shape[1] == 2:
                    unique_classes = sorted(np.unique(y_test))
                    pos_label = unique_classes[1] if len(unique_classes) == 2 else None
                    roc_img, roc_log = classification_roc_curve(
                        y_test, y_pred_proba[:, 1], best_model_name,
                        pos_label=pos_label)
                    terminal_log.extend(roc_log)
                    if roc_img:
                        graphs.append({'title': 'ROC Curve', 'data': roc_img})
            except Exception as e:
                terminal_log.append(f"[WARNING] ROC curve generation failed: {e}")
        elif best_model_obj is not None:
            terminal_log.append(
                f"[WARNING] {best_model_name} does not support predict_proba. "
                f"ROC curve skipped."
            )

    terminal_log.append("[SUCCESS] Pipeline complete. Ready for prediction.")

    # ── 7. Build model comparison table rows ──────────────────────────────
    model_rows = []
    for name, info in results.items():
        skipped = info.get('skipped', False)
        score = info.get(score_key)

        # Build display name (e.g. append degree for Polynomial)
        display_name = name
        if name == 'Polynomial Regression' and 'poly_degree' in info:
            display_name = f"Polynomial Regression (deg={info['poly_degree']})"

        model_rows.append({
            'name': name,
            'display_name': display_name,
            'score': score if score is not None else 0,
            'skipped': skipped,
            'reason': info.get('reason', ''),
        })

    # Sort: non-skipped by score descending, then skipped at bottom
    model_rows.sort(key=lambda r: (r['skipped'], -r['score'] if not r['skipped'] else 0))

    # ── 8. Store artefacts for prediction ─────────────────────────────────

    store_key = session.get('filename', 'default')
    _model_store[store_key] = {
        'best_model_name': best_model_name,
        'best_model': best_info.get('model'),
        'best_score': best_score,
        'best_reason': best_reason,
        'model_explanation': model_explanation,
        'task_type': task_type,
        'feature_names': feature_names,
        'scaler': best_info.get('scaler'),  # SVR scaler or None
        'preprocessing_scaler': preprocessing_scaler,  # StandardScaler from preprocess()
        'poly': best_info.get('poly'),      # Polynomial transformer or None
        'X_train_cols': X_train.shape[1],
        # Results context for re-rendering after prediction
        'model_rows': model_rows,
        'graphs': graphs,
        'terminal_log': terminal_log,
    }
    session['store_key'] = store_key
    session['task_type'] = task_type
    session['target_column'] = target_column

    # ── Save analysis to history ──────────────────────────────────────────
    all_scores = {}
    for model_name, model_data in results.items():
        if model_data.get('skipped'):
            all_scores[model_name] = 'Skipped'
        elif task_type == 'regression':
            all_scores[model_name] = round(float(model_data['score']), 4)
        else:
            all_scores[model_name] = round(float(model_data['accuracy']), 4)

    history_tracker.save_analysis({
        'dataset_name': session.get('uploaded_filename', 'Unknown'),
        'n_rows': session.get('n_rows', 0),
        'n_cols': session.get('n_cols', 0),
        'task_type': task_type.upper(),
        'target_column': target_column,
        'best_model': best_model_name,
        'best_score': round(float(best_score), 4),
        'all_scores': all_scores,
    })
    session['feature_names'] = feature_names
    session['best_model_name'] = best_model_name
    if task_type == 'classification':
        session['class_labels'] = sorted(y.unique().tolist(), key=str)

    # Persist preprocessing scaler to disk
    if preprocessing_scaler is not None:
        scaler_path = os.path.join(app.config['UPLOAD_FOLDER'], 'scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(preprocessing_scaler, f)
        session['scaler_path'] = scaler_path

    # ── Pickle results + graphs for PDF export ────────────────────────────
    results_path = os.path.join(app.config['UPLOAD_FOLDER'], 'last_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump({
            'all_scores': all_scores,
            'graphs': [g['data'] for g in graphs],
        }, f)
    session['results_path'] = results_path
    session['best_score'] = float(best_score)
    session['model_explanation'] = model_explanation

    # ── 9. Render results ─────────────────────────────────────────────────
    return render_template(
        'results.html',
        filename=filename,
        n_rows=n_rows,
        n_cols=n_cols,
        size_category=size_category,
        task_type=task_type,
        target_column=target_column,
        best_model_name=best_model_name,
        best_score=best_score,
        best_reason=best_reason,
        model_explanation=model_explanation,
        model_rows=model_rows,
        graphs=graphs,
        feature_names=feature_names,
        terminal_log=terminal_log,
    )


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 5 — /predict route
# ═══════════════════════════════════════════════════════════════════════════


def infer_unit(column_name):
    """Best-effort unit detection from target column name."""
    name = column_name.lower()
    if any(k in name for k in ['salary', 'price', 'cost', 'revenue',
                                 'income', 'wage', 'pay']):
        return '$'
    if any(k in name for k in ['age', 'year', 'duration', 'days', 'months']):
        return 'yrs'
    if any(k in name for k in ['rate', 'ratio', 'percent', 'pct', 'score']):
        return '%'
    if any(k in name for k in ['weight', 'kg', 'lb']):
        return 'kg'
    if any(k in name for k in ['height', 'length', 'width', 'cm', 'mm', 'm']):
        return 'cm'
    if any(k in name for k in ['temp', 'temperature']):
        return '°C'
    return ''


@app.route('/predict', methods=['POST'])
def predict():
    """Use the best trained model to predict from user-supplied feature values."""
    store_key = session.get('store_key')
    if not store_key or store_key not in _model_store:
        return jsonify({'prediction': 'Error: No model loaded. Please retrain.'}), 400

    store = _model_store[store_key]
    model = store['best_model']
    task_type = store['task_type']
    feature_names = store['feature_names']
    scaler = store.get('scaler')  # SVR scaler
    poly = store.get('poly')
    best_model_name = store['best_model_name']

    raw_input = request.get_json(silent=True) or {}

    # Build a zero-initialized dict for ALL expected features (post-encoding)
    input_dict = {col: 0.0 for col in feature_names}

    # Fill in values the user actually provided
    for col, val in raw_input.items():
        # Direct match (numeric columns or OHE columns sent by index)
        if col in input_dict:
            try:
                input_dict[col] = float(str(val).replace(',', '.').strip())
            except (ValueError, TypeError):
                input_dict[col] = 0.0
                print(f"[WARNING] Could not convert '{col}'='{val}' to float, using 0.0")
        else:
            # Try indexed field (feat_0, feat_1, ...) from the form
            if col.startswith('feat_'):
                try:
                    idx = int(col.split('_')[1])
                    if 0 <= idx < len(feature_names):
                        feat_name = feature_names[idx]
                        try:
                            input_dict[feat_name] = float(str(val).replace(',', '.').strip())
                        except (ValueError, TypeError):
                            input_dict[feat_name] = 0.0
                except (ValueError, IndexError):
                    pass
            else:
                # OHE match: user sends CATEGORY=B, model expects CATEGORY_B
                ohe_col = f"{col}_{val}"
                if ohe_col in input_dict:
                    input_dict[ohe_col] = 1.0

    # Build array in exact feature order
    input_array = np.array([[input_dict[col] for col in feature_names]])

    # Handle Simple Linear Regression (uses only first feature)
    if best_model_name == 'Simple Linear Regression':
        input_array = input_array[:, 0].reshape(1, 1)

    # Apply preprocessing StandardScaler (load from pickle for consistency)
    scaler_path = session.get('scaler_path')
    if scaler_path and os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            preprocessing_scaler = pickle.load(f)
        input_array = preprocessing_scaler.transform(input_array)
    else:
        # Fallback to in-memory scaler
        preprocessing_scaler = store.get('preprocessing_scaler')
        if preprocessing_scaler is not None:
            input_array = preprocessing_scaler.transform(input_array)
        else:
            print("[WARNING] No scaler found — predicting on unscaled input. Scores may be wrong.")

    # Apply SVR scaler if the best model used one
    if scaler is not None:
        input_array = scaler.transform(input_array)

    # Apply polynomial transform if best model is Polynomial Regression
    if poly is not None:
        input_array = poly.transform(input_array)

    try:
        prediction = model.predict(input_array)
        result = float(prediction[0]) if hasattr(prediction[0], '__float__') else str(prediction[0])

        # Guard against exactly-zero results from shape errors
        if result == 0.0:
            print(f"[WARNING] Prediction returned exactly 0.0 — input_array shape: {input_array.shape}, "
                  f"expected: {getattr(model, 'n_features_in_', 'unknown')} features")

        target_col = session.get('target_column', 'Target')
        features_list = [{'name': k, 'value': str(v)} for k, v in raw_input.items()]

        # Map feat_X keys back to real column names for PDF/display
        readable_input = {}
        for k, v in raw_input.items():
            if k.startswith('feat_'):
                try:
                    idx = int(k.split('_')[1])
                    if 0 <= idx < len(feature_names):
                        readable_input[feature_names[idx]] = v
                    else:
                        readable_input[k] = v
                except (ValueError, IndexError):
                    readable_input[k] = v
            else:
                readable_input[k] = v

        if task_type == 'classification':
            class_labels = session.get('class_labels', None)
            raw_pred = prediction[0]
            if class_labels:
                try:
                    pred_label = str(class_labels[int(raw_pred)])
                except (IndexError, ValueError, TypeError):
                    pred_label = str(raw_pred)
            else:
                pred_label = str(raw_pred)
            session['last_prediction_input']  = readable_input
            session['last_prediction_result'] = pred_label
            session['last_prediction_unit']   = ''
            return jsonify({
                'prediction': pred_label,
                'task_type': 'classification',
                'target': target_col,
                'model': best_model_name,
                'unit': '',
                'features': features_list,
            })
        else:
            session['last_prediction_input']  = readable_input
            session['last_prediction_result'] = str(round(result, 4)) if isinstance(result, float) else str(result)
            session['last_prediction_unit']   = infer_unit(target_col)
            return jsonify({
                'prediction': str(round(result, 4)) if isinstance(result, float) else result,
                'task_type': 'regression',
                'target': target_col,
                'model': best_model_name,
                'unit': infer_unit(target_col),
                'features': features_list,
            })

    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return jsonify({
            'prediction': 'Error',
            'error': str(e),
            'debug': f"Input shape: {input_array.shape}"
        }), 500


# ═══════════════════════════════════════════════════════════════════════════
# /export_pdf route
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/export_pdf', methods=['POST'])
def export_pdf():
    import pdf_exporter
    from flask import send_file
    import io, datetime

    # Load stored results from session/pickle
    results_path = session.get('results_path')
    if not results_path or not os.path.exists(results_path):
        return jsonify({'error': 'No analysis results found. Run an analysis first.'}), 400

    with open(results_path, 'rb') as f:
        stored = pickle.load(f)

    task_type = session.get('task_type', 'regression')
    score_label = 'R\u00B2' if task_type == 'regression' else 'Accuracy'

    report_data = {
        'dataset_name':      session.get('uploaded_filename', 'Unknown'),
        'n_rows':            session.get('n_rows', 0),
        'n_cols':            session.get('n_cols', 0),
        'task_type':         session.get('task_type', '').upper(),
        'target_column':     session.get('target_column', 'target'),
        'best_model':        session.get('best_model_name', 'Unknown'),
        'best_score':        float(session.get('best_score', 0)),
        'score_label':       score_label,
        'all_scores':        stored.get('all_scores', {}),
        'model_explanation': session.get('model_explanation', ''),
        'prediction_input':  session.get('last_prediction_input', None),
        'prediction_result': session.get('last_prediction_result', None),
        'prediction_unit':   session.get('last_prediction_unit', None),
        'graphs':            stored.get('graphs', []),
        'timestamp':         datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    pdf_bytes = pdf_exporter.generate_report(report_data)

    filename = f"augury_report_{session.get('uploaded_filename','analysis').replace('.csv','')}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=filename
    )


# ═══════════════════════════════════════════════════════════════════════════
# /history routes
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/history')
def history_view():
    records = history_tracker.load_history()
    records.reverse()  # most recent first
    return render_template('history.html', records=records, page='history')

@app.route('/history/clear', methods=['POST'])
def clear_history():
    history_tracker.clear_history()
    return redirect(url_for('history_view'))


if __name__ == '__main__':
    app.run(debug=True, port=5000)
