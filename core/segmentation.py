"""Bargni fondan ajratish (segmentatsiya).

Ikki usul:
  u2net  (asosiy) - U2-Net (Qin va boshq., 2020) chuqur salient-obyekt segmentatsiya tarmog'i.
                    Real dala rasmlarida kasallangan rangpar va to'q dog'larni ham barg tarkibida saqlaydi.
  hsv    (klassik) - HSV + Otsu chegaralash. Dissertatsiyada solishtirish uchun qoldirilgan:
                    dala rasmlarida kasallik dog'larini kesib tashlashi mumkin.

Keyingi ishlov (ikkala usul uchun):
  1) niqobni ikkilik ko'rinishga keltirish, 2) eng katta bog'langan sohalarni qoldirish,
  3) ichki teshiklarni to'ldirish (dog'lar niqobdan tushmasin), 4) barg atrofidan kesib olish (ROI),
  5) niqob juda kichik bo'lsa - asl tasvirni qaytarish (segmentatsiya ishonchsiz).
"""
import cv2
import numpy as np


try:
    import onnxruntime as _ort
    if hasattr(_ort, "preload_dlls"):
        _ort.preload_dlls()
except Exception:
    pass

_SESSION = {}


def _u2net_alpha(rgb, model="u2net"):
    from PIL import Image
    from rembg import new_session, remove
    if model not in _SESSION:  # har bir jarayonda bir marta yuklanadi
        _SESSION[model] = new_session(model)
    return np.asarray(remove(Image.fromarray(rgb), session=_SESSION[model], only_mask=True))


def _hsv_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    sat_blur = cv2.GaussianBlur(sat, (5, 5), 0)
    otsu_t, _ = cv2.threshold(sat_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (sat_blur >= max(25, 0.8 * otsu_t)) & (hue >= 10) & (hue <= 95) & (val >= 30)
    return m.astype(np.uint8) * 255


def _clean(mask, h, w):
    k = max(3, (min(h, w) // 64) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.isin(labels, 1 + np.flatnonzero(areas >= 0.15 * areas.max())).astype(np.uint8) * 255
    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def leaf_mask(rgb, method="u2net", min_area_ratio=0.03):
    """RGB (H, W, 3, uint8) -> ikkilik niqob (0/255) yoki None (ishonchsiz)."""
    h, w = rgb.shape[:2]
    raw = (_u2net_alpha(rgb) >= 128).astype(np.uint8) * 255 if method == "u2net" else _hsv_mask(rgb)
    mask = _clean(raw, h, w)
    if mask is None or (mask > 0).mean() < min_area_ratio:
        return None
    return mask


def segment_leaf(rgb, method="u2net", crop=True, margin=0.06, background=0):
    """Fon olib tashlangan (va barg atrofidan kesilgan) tasvir. Ishonchsiz bo'lsa - asl tasvir."""
    mask = leaf_mask(rgb, method)
    if mask is None:
        return rgb
    out = rgb.copy()
    out[mask == 0] = background
    if crop:
        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        dy, dx = int((ys.max() - ys.min()) * margin), int((xs.max() - xs.min()) * margin)
        out = out[max(0, ys.min() - dy):min(h, ys.max() + dy + 1), max(0, xs.min() - dx):min(w, xs.max() + dx + 1)]
    return out
