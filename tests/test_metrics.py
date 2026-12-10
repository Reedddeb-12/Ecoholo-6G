"""EcoHolo-6G Phase 1, Week 3 — metrics unit tests."""

import numpy as np

from src.evaluation.metrics import binary_metrics, per_class_metrics
from src.evaluation.confusion_matrix import confusion_matrix_dict
from src.evaluation.metrics import confusion_matrix_array


def test_binary_metrics_perfect():
    y = np.array([0, 0, 1, 1, 1])
    m = binary_metrics(y, y)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["f1"] == 1.0 and m["iou"] == 1.0 and m["accuracy"] == 1.0


def test_binary_metrics_known_values():
    # tp=1, fp=1, fn=1, tn=1
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    m = binary_metrics(y_true, y_pred)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert abs(m["iou"] - 1 / 3) < 1e-9
    assert m["accuracy"] == 0.5
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)


def test_binary_metrics_no_positives_predicted():
    y_true = np.array([1, 1, 0])
    y_pred = np.array([0, 0, 0])
    m = binary_metrics(y_true, y_pred)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["iou"] == 0.0


def test_per_class_metrics_macro():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    out = per_class_metrics(y_true, y_pred, [0, 1], ["non-veg", "veg"])
    assert "macro" in out
    assert abs(out["macro"]["f1"]
               - (out["non-veg"]["f1"] + out["veg"]["f1"]) / 2) < 1e-9


def test_confusion_matrix_shape_and_dict():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    cm = confusion_matrix_array(y_true, y_pred, [0, 1])
    assert cm.tolist() == [[1, 1], [0, 2]]
    d = confusion_matrix_dict(cm, ["non-veg", "veg"])
    assert d["non-veg"]["veg"] == 1
    assert d["veg"]["veg"] == 2
