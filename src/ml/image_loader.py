import cv2
import numpy as np
from pathlib import Path


def load_images(image_dir, size=(64, 64)):
    images = []
    image_dir = Path(image_dir)

    for img_path in image_dir.iterdir():
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, size)
        img = img.astype("float32") / 255.0
        images.append(img.flatten())

    return np.array(images)
