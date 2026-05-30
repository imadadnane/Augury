import json, os, uuid
from datetime import datetime

HISTORY_FILE = os.path.join(os.path.dirname(__file__), 'analyses_history.json')

def save_analysis(record: dict):
    """
    Append one analysis record to the history file.
    record must contain:
      - dataset_name, n_rows, n_cols, task_type, target_column,
        best_model, best_score, all_scores (dict), timestamp
    """
    history = load_history()
    record['id'] = str(uuid.uuid4())[:8]
    record['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    history.append(record)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []

def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
