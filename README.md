# Augury ML Analyst

Augury ML Analyst is a comprehensive, automated Machine Learning prediction platform. Designed to streamline the model building process, it allows users to upload datasets, configure training parameters, automatically evaluate a suite of machine learning models, make real-time predictions, and generate professional PDF reports.

## Architecture and Core Components

The application is structured into modular Python components running on a Flask backend:

*   **app.py**: The central Flask application orchestrating routing, session management, and pipeline execution. It manages the user flow from dataset upload through to model training and prediction.
*   **ml_engine.py**: The core training engine. It automatically trains multiple algorithms based on the task type.
    *   *Regression Models*: Simple Linear Regression, Multiple Linear Regression, Polynomial Regression, Support Vector Regression (SVR), Decision Tree Regression, and Random Forest Regression.
    *   *Classification Models*: Logistic Regression, K-Nearest Neighbors (KNN), Support Vector Machine (SVM), Naive Bayes, Decision Tree Classification, and Random Forest Classification.
*   **preprocessing.py**: Handles the data ingestion and transformation pipeline. It provides robust capabilities including handling missing values, cardinality filtering, standard scaling, polynomial feature extraction, and automated one-hot encoding for categorical variables.
*   **graph_engine.py**: A visualization engine utilizing Matplotlib to generate base64-encoded PNG strings. It produces clean, white-background plots optimized for both web display and PDF generation, including scatter plots, ROC curves, confusion matrices, and feature importance charts.
*   **pdf_exporter.py**: A professional reporting module built with ReportLab. It compiles dataset statistics, model comparisons, predictions, and generated visualizations into a highly formatted, exportable PDF document.
*   **history_tracker.py**: An automated logging mechanism that persists analysis summaries to a local JSON file, enabling users to review previous runs.

## Key Features

*   **Automated Task Detection**: Intelligently categorizes datasets for regression or classification based on the selected target column's characteristics.
*   **End-to-End Pipeline**: Manages the complete lifecycle from CSV upload to scaled, encoded, and trained models without manual intervention.
*   **Model Comparison**: Automatically evaluates the suite of applicable models, ranking them by R-squared score (for regression) or Accuracy (for classification), and selecting the optimal performer.
*   **History & Persistence**: Maintains a record of past analyses within `analyses_history.json`, accessible via a dedicated History interface.
*   **Report Generation**: Allows users to export an analysis session into a detailed PDF report containing metadata, scores, predictions, and embedded graphs.
*   **Modern User Interface**: A responsive, three-pane layout featuring a dark aesthetic, styled with a centralized CSS design system.

## Setup and Installation

### Prerequisites

*   Python 3.8 or higher.
*   pip (Python package installer).

### Installation Steps

1.  Clone the repository to your local machine.
2.  Navigate to the project root directory.
3.  Install the required dependencies using the provided requirements file:

    ```bash
    pip install -r requirements.txt
    ```

### Running the Application

Execute the main application script:

```bash
python app.py
```

The application will start a local development server. Open a web browser and navigate to the address provided in the terminal (typically `http://127.0.0.1:5000`).

## Usage Workflow

1.  **Upload**: Navigate to the home page and upload a valid CSV dataset.
2.  **Configure**: Select the target column you wish to predict. The platform will automatically infer the appropriate task type.
3.  **Train**: Execute the training pipeline. The platform will preprocess the data, train the relevant models, and display a performance comparison alongside generated visualizations.
4.  **Predict**: Use the prediction form provided on the results page to input new feature values and receive real-time predictions from the best-performing model.
5.  **Export**: Generate and download a comprehensive PDF report of the analysis.
6.  **Review**: Access the History tab to review previous analysis runs.

## Dependencies

The project relies on several key libraries:

*   Flask
*   pandas
*   scikit-learn
*   matplotlib
*   reportlab

Please refer to `requirements.txt` for specific version requirements.
