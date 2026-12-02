# data/inference/  [New data to score]

- **Purpose:** unlabelled records the trained model has never seen
- **Written by:** `src/main.py` after the split: the reserved rows without the target (overwritten every run)
- **Read by:** `src/main.py`, then passed to `src/infer.py`
- **Rule:** same columns as training data, without the target
