import joblib
import numpy as np

from .config import MODEL_PATH


class SignPredictor:
    def __init__(self, path=MODEL_PATH):
        try:
            bundle = joblib.load(path)
        except FileNotFoundError:
            raise FileNotFoundError(f"No trained model at {path}. Run: python -m arsl train") from None
        self.model = bundle["model"]
        self.classes = list(bundle["classes"])
        self.meta = bundle.get("meta", {})

    def predict(self, features):
        probs = self.model.predict_proba(np.asarray(features, dtype=np.float32).reshape(1, -1))[0]
        i = int(np.argmax(probs))
        return self.classes[i], float(probs[i])
