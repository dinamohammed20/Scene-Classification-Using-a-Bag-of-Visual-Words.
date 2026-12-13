import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import RESULTS_DIR, PATCH_SIZE
from src.feature_extraction import extract_dense_sift

def save_visual_word_patches(images, vocabulary, count=3):
    # For each of the first three vocabulary centres, save the first matching
    # image patch found in the training images. These are illustrative patches,
    # not semantic labels for the visual words.
    found = {}
    for image in images:
        desc, keypoints = extract_dense_sift(image)
        if not len(desc):
            continue
        assignments = vocabulary.predict(desc)
        for word_id in range(min(count, vocabulary.n_clusters)):
            if word_id in found:
                continue
            indices = np.where(assignments == word_id)[0]
            if len(indices):
                kp = keypoints[int(indices[0])]
                x, y = int(kp.pt[0]), int(kp.pt[1])
                half = PATCH_SIZE // 2
                patch = image[max(0,y-half):y+half, max(0,x-half):x+half]
                if patch.size:
                    found[word_id] = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        if len(found) == count:
            break
    fig, axes = plt.subplots(1, count, figsize=(3*count, 3))
    if count == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i in found:
            ax.imshow(found[i])
            ax.set_title(f"Visual word {i}")
        else:
            ax.text(0.5, 0.5, "No patch found", ha="center", va="center")
    fig.suptitle("Example image patches assigned to visual words")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "visual_words_examples.png", dpi=200)
    plt.close(fig)
