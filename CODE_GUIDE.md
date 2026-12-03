# Code guide: Neural Network project

This guide covers the files under `Neural Network/`. Line references are one-based and refer to the current source; they may change after edits.

## Project layout and relevance

| File | Purpose | Needed for |
|---|---|---|
| `Neural Network/detector.py` | Defines, trains, saves, and evaluates the neural network; also predicts from CSV files. | Training and batch prediction |
| `Neural Network/socket_server.py` | Loads the neural pickle and handles local JSON prediction requests. | Socket server |
| `Neural Network/socket_client.py` | Selects one random CSV row and displays the returned prediction. | Socket client |
| `Neural Network/requirements.txt` | Lists the Python packages used by the neural scripts. | Setup |
| `Neural Network/Train.csv` | Labeled data used to fit the model and preprocessing. | Training |
| `Neural Network/Test.csv` | Labeled data used for evaluation and the random-row socket demonstration. | Evaluation/demo |
| `Neural Network/RESULT/network_detector.pkl` | Generated model weights and fitted scaler/feature metadata. | Neural socket server and saved-model prediction |
| `normal model/` | Separate traditional-machine-learning project with its own scripts, dependencies, and pickle format. | Not required for the neural socket demo |

`Neural Network/RESULT/predictions.csv`, `metrics.txt`, and the PNG files are generated outputs and can be recreated by training. `Neural Network/RESULT/network_detector.pt` is an older PyTorch checkpoint; the socket server uses the `.pkl` model. Do not mix it up with `normal model/intrusion_detector.pkl`.

## Training and prediction flow

1. `Neural Network/detector.py:21-30` defines the network: input layer, 32-unit hidden layer, ReLU, and one output logit.
2. `Neural Network/detector.py:32-40` converts categorical fields to dummy columns and aligns prediction data to the training feature order.
3. `Neural Network/detector.py:42-50` reads the CSVs, separates `label` from features, and fits `StandardScaler` on training features.
4. `Neural Network/detector.py:52-67` creates tensors and trains for 15 epochs with `BCEWithLogitsLoss` and Adam.
5. `Neural Network/detector.py:69-86` saves the weights, scaler, source columns, encoded columns, and input size. The default pickle is used by the socket server.
6. `Neural Network/detector.py:99-100` starts test-file prediction after training.
7. `Neural Network/detector.py:101-138` loads the checkpoint, reuses the saved encoding/scaler, computes probabilities, and assigns class 1 at a threshold of 0.5.
8. `Neural Network/detector.py:139-181` writes predictions, metrics, and charts when labels are present.
9. `Neural Network/detector.py:183-195` defines command-line defaults and selects training or prediction mode.

## Socket workflow

1. `Neural Network/socket_server.py:14-16` configures the loopback host, port, and default neural pickle path.
2. `Neural Network/socket_server.py:19-33` loads the pickle bundle, rebuilds `Detector`, loads its weights, and retrieves preprocessing metadata.
3. `Neural Network/socket_server.py:36-48` applies the training-time encoding and scaler to a received row, then produces the class and probability.
4. `Neural Network/socket_server.py:51-59` parses optional server settings and loads the model before listening.
5. `Neural Network/socket_server.py:61-83` accepts connections repeatedly, reads one JSON record per connection, sends a JSON prediction, and stops on Ctrl+C.
6. `Neural Network/socket_client.py:17-26` parses the CSV path and checks that the CSV has at least one row.
7. `Neural Network/socket_client.py:28-38` selects a random data row, excludes `label` and `attack_type` from the request, and prints its CSV line number. The CSV line is the zero-based pandas row index plus 2 because the header is line 1.
8. `Neural Network/socket_client.py:40-54` sends the JSON request and prints the actual class (if available), predicted class, and attack probability.

## Model and data behavior

- `label` is the binary target: 0 means normal, 1 means attack. `attack_type` is excluded as an input feature.
- `protocol_type`, `service`, and `flag` are treated as categorical columns. Other columns remain numeric.
- The model and scaler are fitted on `Neural Network/Train.csv`; the saved scaler is reused for test and socket predictions.
- The neural socket server defaults to `127.0.0.1:65432`. It is a local demonstration, not production networking or packet capture.
- The client prints the selected `Test.csv` label for comparison; only feature columns are sent to the server.
- Pickle deserialization can execute code. Load only model files you trust.

## Common commands

Run these commands from `Neural Network/`:

```powershell
python detector.py
python detector.py --predict Test.csv --model RESULT\network_detector.pkl --output RESULT\predictions.csv
python socket_server.py
python socket_client.py
python socket_client.py --csv Test.csv --host 127.0.0.1 --port 65432
```
