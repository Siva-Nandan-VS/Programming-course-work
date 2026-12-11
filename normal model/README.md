# Network attack detector

The tool trains a Random Forest and a Decision Tree using `Train.csv`, checks
both on `Test.csv`, and saves both in `intrusion_detector.pkl`. It also records
both accuracies in the workspace `model_registry.json`. Predictions use the
Decision Tree by default; choose either model with `--algorithm`.
Both models can also predict an attack name learned from `attack_type`.

Install dependencies in the active virtual environment:

```powershell
python -m pip install -r requirements.txt
```

Train and evaluate:

```powershell
python detector.py
```

Classify a CSV using the saved model:

```powershell
python detector.py --predict new_connections.csv --output predictions.csv
```

Choose the Decision Tree instead:

```powershell
python detector.py --predict new_connections.csv --algorithm decision_tree --output tree_predictions.csv
```

Training prints accuracy, precision, recall, F1, and a confusion matrix for
both classifiers. It also saves the comparison chart, CSV, and detailed metrics
in `RESULT/`. The prediction file adds `predicted_label`, `predicted_class`,
`attack_probability_percent`, and (if available during training)
`predicted_attack_type`. The training and prediction CSVs must have the same
feature columns. To use a different dataset, train again with labeled training
and test CSVs that share the same feature format:

```powershell
python detector.py --train OtherTrain.csv --test OtherTest.csv --model other_model.pkl
```

The `label` column must use `0` for normal and `1` for attack. Attack names
are learned from `attack_type`; a new attack family needs labeled examples
before the model can learn its name. Probability is an estimate, not a promise
of perfect detection. This tool classifies CSV records; it does not capture
live network traffic.
