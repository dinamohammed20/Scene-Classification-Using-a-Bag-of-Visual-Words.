import json
from config import RESULTS_DIR, VOCABULARY_SIZES, RANDOM_STATE
from src.data_loader import load_data
from src.visual_vocabulary import build_vocabulary, dataset_histograms
from src.classifier import train_classifier
from src.evaluation import evaluate, save_accuracy_plot, save_confusion, save_table
from src.visualization import save_visual_word_patches

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train_img, y_train, _, X_test_img, y_test, _ = load_data()
    print(f"Training images: {len(X_train_img)} | Test images: {len(X_test_img)}")
    results, fitted = {}, {}
    for k in VOCABULARY_SIZES:
        print(f"\nBuilding vocabulary with K={k}...")
        vocab = build_vocabulary(X_train_img, k)
        X_train = dataset_histograms(X_train_img, vocab)
        X_test = dataset_histograms(X_test_img, vocab)
        clf = train_classifier(X_train, y_train, RANDOM_STATE)
        accuracy, predictions = evaluate(clf, X_test, y_test)
        results[k] = float(accuracy)
        fitted[k] = (vocab, clf, predictions)
        print(f"K={k}: test accuracy={accuracy:.4f}")
    best_k = max(results, key=results.get)
    best_vocab, best_clf, best_predictions = fitted[best_k]
    save_accuracy_plot(results)
    save_table(results)
    save_confusion(y_test, best_predictions)
    save_visual_word_patches(X_train_img, best_vocab, count=3)
    summary = {
        "training_images": len(X_train_img),
        "test_images": len(X_test_img),
        "accuracy_by_vocabulary_size": results,
        "best_vocabulary_size": best_k,
        "best_accuracy": results[best_k],
        "classes": ["buildings", "forest", "glacier", "mountain", "sea", "street"],
        "random_state": RANDOM_STATE
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nCompleted. See the results/ folder.")
    print("Remember: inspect the generated metrics and figures before writing numerical claims.")

if __name__ == "__main__":
    main()
