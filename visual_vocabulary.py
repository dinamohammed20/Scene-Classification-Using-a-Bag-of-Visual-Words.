import numpy as np
from sklearn.cluster import MiniBatchKMeans
from config import RANDOM_STATE
from src.feature_extraction import extract_dense_sift

def build_vocabulary(images, n_words):
    descriptor_list = []
    for image in images:
        desc, _ = extract_dense_sift(image)
        if len(desc):
            descriptor_list.append(desc)
    if not descriptor_list:
        raise RuntimeError("No SIFT descriptors extracted from training images.")
    all_desc = np.vstack(descriptor_list)
    # Bound memory while keeping a reproducible, representative descriptor sample.
    if len(all_desc) > 150000:
        rng = np.random.default_rng(RANDOM_STATE)
        chosen = rng.choice(len(all_desc), 150000, replace=False)
        all_desc = all_desc[chosen]
    model = MiniBatchKMeans(
        n_clusters=n_words, random_state=RANDOM_STATE,
        batch_size=2048, n_init=3, max_iter=100
    )
    model.fit(all_desc)
    return model

def image_histogram(image, vocabulary):
    desc, _ = extract_dense_sift(image)
    hist = np.zeros(vocabulary.n_clusters, dtype=np.float32)
    if len(desc):
        words = vocabulary.predict(desc)
        hist = np.bincount(words, minlength=vocabulary.n_clusters).astype(np.float32)
        total = hist.sum()
        if total:
            hist /= total
    return hist

def dataset_histograms(images, vocabulary):
    return np.vstack([image_histogram(img, vocabulary) for img in images])
