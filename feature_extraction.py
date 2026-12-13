import cv2
import numpy as np
from config import DENSE_STEP, PATCH_SIZE, MAX_DESCRIPTORS_PER_IMAGE, RANDOM_STATE

def make_sift():
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create()
    raise RuntimeError("This OpenCV build has no SIFT. Install opencv-contrib-python.")

def dense_keypoints(gray, step=DENSE_STEP, patch_size=PATCH_SIZE):
    h, w = gray.shape[:2]
    points = []
    for y in range(patch_size // 2, h - patch_size // 2, step):
        for x in range(patch_size // 2, w - patch_size // 2, step):
            points.append(cv2.KeyPoint(float(x), float(y), float(patch_size)))
    return points

def extract_dense_sift(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = make_sift()
    keypoints = dense_keypoints(gray)
    keypoints, descriptors = sift.compute(gray, keypoints)
    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32), []
    if len(descriptors) > MAX_DESCRIPTORS_PER_IMAGE:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = np.sort(rng.choice(len(descriptors), MAX_DESCRIPTORS_PER_IMAGE, replace=False))
        descriptors = descriptors[idx]
        keypoints = [keypoints[i] for i in idx]
    return descriptors.astype(np.float32), keypoints
