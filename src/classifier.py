from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def train_classifier(X, y, random_state=42):
    # Histograms are already L1-normalised. StandardScaler is omitted to preserve
    # their non-negative frequency interpretation; LinearSVC uses balanced settings.
    model = LinearSVC(C=1.0, class_weight="balanced", random_state=random_state, max_iter=10000)
    model.fit(X, y)
    return model
