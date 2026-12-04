"""FER2013 expression classifier shared by training and live monitoring."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "expression.npz"
HOG = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)


def features(gray):
    crop = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    return HOG.compute(cv2.equalizeHist(crop)).ravel()


class ExpressionModel:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as model:
            self.labels = model["labels"]
            self.weights = model["weights"]
            self.bias = model["bias"]

    def predict(self, gray):
        scores = self.weights @ features(gray) + self.bias
        return str(self.labels[scores.argmax()])
