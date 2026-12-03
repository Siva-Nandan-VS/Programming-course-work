PROGRAMMING COURSE WORK
======================

This folder contains two separate intrusion-detection projects:

  Neural Network\  PyTorch neural network and local socket demo.
  normal model\    Traditional machine-learning implementation.

The neural-network and normal-model pickle files are different and cannot be
used interchangeably. This quick start describes the Neural Network folder.

SET UP AND TRAIN (PowerShell)
-----------------------------
From the Programming course work folder, run:

Set-Location ".\Neural Network"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python detector.py

Training reads Train.csv and Test.csv. The neural-network model is saved to
RESULT\network_detector.pkl. Evaluation files are saved in RESULT\.

SOCKET DEMONSTRATION
--------------------
Train the model first if RESULT\network_detector.pkl does not exist. Open two
PowerShell windows in the Neural Network folder.

Window 1:
  python socket_server.py

Window 2:
  python socket_client.py

The client randomly selects one row from Test.csv, prints its CSV line number
(the header is line 1), and sends the feature values to the local server. The
server returns a predicted class and attack probability.

FILES AND DOCUMENTATION
-----------------------
Neural Network\detector.py       Train and evaluate the neural network.
Neural Network\socket_server.py  Load the neural pickle model and serve results.
Neural Network\socket_client.py  Select and send a random CSV row.
Neural Network\requirements.txt  Python dependencies for the neural project.
CODE_GUIDE.md                    Important files and source line references.

Check dataset redistribution rights before publishing. Only load trusted
pickle files. The socket demo is local-only; it is not live packet capture.
