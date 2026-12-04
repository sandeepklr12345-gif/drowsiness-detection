"""Train on FER2013 train, export the linear classifier, then evaluate on test."""
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC

from expression import ExpressionModel, MODEL, ROOT, features


def examples(split):
    for path in sorted((ROOT / "fer2013" / split).glob("*/*.jpg")):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        yield image, path.parent.name


def main():
    rows, labels = zip(*((features(img), label) for img, label in examples("train")))
    clf = LinearSVC(C=0.1, dual=False, random_state=42).fit(np.stack(rows), labels)
    np.savez_compressed(MODEL, weights=clf.coef_.astype("float32"),
                        bias=clf.intercept_.astype("float32"), labels=clf.classes_)
    model = ExpressionModel()
    predictions, expected = zip(*((model.predict(img), label) for img, label in examples("test")))
    print(f"Training images: {len(rows)}")
    print(classification_report(expected, predictions, digits=4))


if __name__ == "__main__":
    main()
