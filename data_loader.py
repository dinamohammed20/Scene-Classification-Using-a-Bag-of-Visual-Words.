from pathlib import Path
import cv2
from config import CLASSES, IMAGE_EXTENSIONS, TRAIN_IMAGES_PER_CLASS, TRAIN_DIR_CANDIDATES, TEST_DIR_CANDIDATES

def find_dataset_dir(candidates):
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    raise FileNotFoundError(
        "Dataset directory not found. Place Intel dataset under data/seg_train and data/seg_test "
        "(or data/train and data/test). See README.md."
    )

def load_split(root, limit_per_class=None):
    images, labels, paths = [], [], []
    for label, class_name in enumerate(CLASSES):
        class_dir = root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        candidates = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if limit_per_class is not None:
            candidates = candidates[:limit_per_class]
        for path in candidates:
            image = cv2.imread(str(path))
            if image is None:
                print(f"Warning: unreadable image skipped: {path}")
                continue
            images.append(image)
            labels.append(label)
            paths.append(path)
    return images, labels, paths

def load_data():
    train_root = find_dataset_dir(TRAIN_DIR_CANDIDATES)
    test_root = find_dataset_dir(TEST_DIR_CANDIDATES)
    X_train, y_train, train_paths = load_split(train_root, TRAIN_IMAGES_PER_CLASS)
    X_test, y_test, test_paths = load_split(test_root, None)
    if not X_train or not X_test:
        raise RuntimeError("No images loaded. Check the dataset folder structure.")
    return X_train, y_train, train_paths, X_test, y_test, test_paths
