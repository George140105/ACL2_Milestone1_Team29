# Saved Milestone 1 models

Downloaded unchanged from the Milestone 1 Kaggle run output (`/kaggle/working/models/`). The app only loads
them; nothing here is retrained.

| File | Contents |
|---|---|
| `preprocessing.joblib` | median imputer with missing flags + standard scaler (28 features -> 45 columns) |
| `random_forest.joblib` | RF attempt A4, the deployed model (threshold 0.36) |
| `logistic_regression.joblib` | LR attempt A1 (threshold 0.24) |
| `neural_network.keras` | NN attempt A8 (threshold 0.82), Keras 3.13.2 |
| `model_card.joblib` | feature list, thresholds, selected attempts, model column names |
| `inference_support.joblib` | training ranges, hard limits, post-race fields, training rows |

Built with scikit-learn 1.6.1 and shap 0.52.0 (Python 3.13 on Kaggle). `setup_check.py` confirms they
reproduce the Milestone 1 test predictions row by row.
