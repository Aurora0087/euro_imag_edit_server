import cv2
import numpy as np
from PIL import Image

_LOW_LIGHT_THRESHOLD = 80  # LAB L-channel mean below this → low light


def is_low_light(image: Image.Image) -> bool:
    arr = np.array(image.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    return float(lab[:, :, 0].mean()) < _LOW_LIGHT_THRESHOLD


def fix_lighting(image: Image.Image) -> Image.Image:
    arr = np.array(image.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.merge([clahe.apply(l), a, b])
    return Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB))
