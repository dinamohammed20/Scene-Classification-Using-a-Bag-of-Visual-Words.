import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from config import CLASSES, RESULTS_DIR

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return accuracy_score(y_test, pred), pred

def save_accuracy_plot(results):
    sizes = sorted(results)
    scores = [results[k] for k in sizes]
    plt.figure(figsize=(7, 4.5))
    plt.plot(sizes, scores, marker="o")
    plt.xticks(sizes)
    plt.xlabel("Vocabulary size (visual words)")
    plt.ylabel("Test accuracy")
    plt.title("Accuracy versus vocabulary size")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_comparison.png", dpi=200)
    plt.close()

def save_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
    ax.set_title("Confusion Matrix – Best Vocabulary")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)
    return cm

def save_table(results):
    with open(RESULTS_DIR / "results_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Vocabulary size", "Test accuracy"])
        for k in sorted(results):
            writer.writerow([k, f"{results[k]:.6f}"])
