import logging

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from rembg import new_session, remove

logger = logging.getLogger(__name__)

_session = None


def _get_session():
    global _session
    if _session is None:
        _session = new_session("isnet-general-use")
    return _session


def remove_background(image: Image.Image) -> Image.Image:
    return remove(image, session=_get_session())


def remove_hands(image_rgba: Image.Image) -> Image.Image:
    """
    Detect hands via MediaPipe, build a convex-hull mask around them,
    and zero-out those pixels in the alpha channel.
    Falls back silently if detection fails or finds nothing.
    """
    try:
        img_rgb = np.array(image_rgba.convert("RGB"))
        h, w = img_rgb.shape[:2]

        with mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.3,
        ) as hands:
            results = hands.process(img_rgb)

        if not results.multi_hand_landmarks:
            return image_rgba

        hand_mask = np.zeros((h, w), dtype=np.uint8)
        for lm_set in results.multi_hand_landmarks:
            pts = np.array(
                [[int(lm.x * w), int(lm.y * h)] for lm in lm_set.landmark],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(hand_mask, cv2.convexHull(pts), 255)

        kernel = np.ones((30, 30), np.uint8)
        hand_mask = cv2.dilate(hand_mask, kernel, iterations=1)

        rgba = np.array(image_rgba)
        rgba[hand_mask > 0, 3] = 0
        return Image.fromarray(rgba)

    except Exception:
        logger.warning("Hand removal failed — skipping", exc_info=True)
        return image_rgba
