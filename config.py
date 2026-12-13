from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
TRAIN_DIR_CANDIDATES = [DATA_ROOT / "seg_train" / "seg_train", DATA_ROOT / "seg_train", DATA_ROOT / "train"]
TEST_DIR_CANDIDATES = [DATA_ROOT / "seg_test" / "seg_test", DATA_ROOT / "seg_test", DATA_ROOT / "test"]
RESULTS_DIR = PROJECT_ROOT / "results"
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
TRAIN_IMAGES_PER_CLASS = 500
VOCABULARY_SIZES = [50, 200, 500]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
RANDOM_STATE = 42
MAX_DESCRIPTORS_PER_IMAGE = 250
DENSE_STEP = 8
PATCH_SIZE = 16
