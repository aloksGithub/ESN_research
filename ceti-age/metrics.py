"""Shared four-task segment metrics for CeTI-Age BO and ESNAS."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from data import CLASS_NAMES
from src.utils import runModel


class SegmentMetric:
    """Score one prediction per segment after the specified washout."""

    def __init__(self, frames, warmup, name, classes=len(CLASS_NAMES)):
        self.frames, self.warmup, self.name = frames, warmup, name
        self.classes = classes

    def __call__(self, targets, scores):
        classes = self.classes
        actual = np.asarray(targets).reshape(-1, self.frames, classes)[:, 0].argmax(axis=1)
        scores = np.asarray(scores).reshape(-1, self.frames, classes)
        predicted = scores[:, self.warmup:].mean(axis=1).argmax(axis=1)
        if self.name == "f1_error":
            return 1.0 - float(f1_score(actual, predicted, labels=range(classes),
                                        average="macro", zero_division=0))
        if self.name == "accuracy":
            return float(accuracy_score(actual, predicted))
        raise ValueError(f"Unknown metric: {self.name}")


def predict_scores(model, sequences, classes=len(CLASS_NAMES)):
    scores = []
    for sequence in sequences:
        model.reset()
        output = np.asarray(runModel(model, sequence))
        if output.shape != (len(sequence), classes) or not np.isfinite(output).all():
            raise ValueError("Invalid class-score output")
        scores.append(output)
    return np.stack(scores)


def classification_metrics(actual, predicted, classes=len(CLASS_NAMES)):
    return {"accuracy": float(accuracy_score(actual, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
            "macro_f1": float(f1_score(actual, predicted, labels=range(classes),
                                       average="macro", zero_division=0))}


def evaluate_selected(model, inputs, actual, records, warmup, classes=len(CLASS_NAMES)):
    scores = predict_scores(model, inputs, classes)
    predicted = scores[:, warmup:].mean(axis=1).argmax(axis=1)
    subjects = np.asarray([record["subject"] for record in records])
    return {
        "pooled": classification_metrics(actual, predicted, classes),
        "confusion_matrix": confusion_matrix(actual, predicted,
                                             labels=range(classes)).tolist(),
        "by_subject": {
            subject: classification_metrics(actual[subjects == subject],
                                            predicted[subjects == subject], classes)
            for subject in sorted(set(subjects))
        },
        "segments": len(actual),
    }
