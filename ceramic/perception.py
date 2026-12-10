"""Extract separate fragment outlines from a calibrated RGB observation."""
import cv2
import numpy as np


def segment(rgb: np.ndarray) -> list[np.ndarray]:
    """Return contours in pixel coordinates; no simulator metadata is used."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected an RGB uint8 image')
    # Initial controlled scene has light ceramic against a dark neutral surface.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > 225).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float64) for c in contours if cv2.contourArea(c) > 250]


def to_plane(contour: np.ndarray, image_to_plane: np.ndarray) -> np.ndarray:
    """Map pixel coordinates to metres in the observation plane."""
    return cv2.perspectiveTransform(contour.reshape(-1, 1, 2), image_to_plane).reshape(-1, 2)


def segment_ceramic(rgb: np.ndarray) -> list[np.ndarray]:
    """Detect light glaze and blue decoration in the controlled development scene."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected an RGB uint8 image')
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    blue = ((hsv[:,:,0]>=90)&(hsv[:,:,0]<=135)&(hsv[:,:,1]>60)&(hsv[:,:,2]>35))
    mask = ((gray>225)|blue).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    return [c[:,0,:].astype(np.float64) for c in contours if cv2.contourArea(c)>250]
