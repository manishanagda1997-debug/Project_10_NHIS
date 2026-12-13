"""Feature matching and homography alignment between two images of the same page."""

import cv2
import numpy as np

from src.quality import page_mask

RATIO_TEST = 0.75   # Lowe's ratio test for ORB matches
RANSAC_PIXELS = 3.0  # largest reprojection error for a RANSAC inlier
MIN_MATCHES = 10
MIN_INLIERS = 4     # a homography needs at least four supporting points


def orb_features(gray, n_features=5000):
    """ORB keypoints and descriptors, plus the page mask used later for overlap."""
    orb = cv2.ORB_create(n_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return {"gray": gray, "keypoints": keypoints, "descriptors": descriptors, "mask": page_mask(gray)}


def _masked_corr(a, b, mask):
    if mask.sum() < 100:
        return None
    a, b = a[mask].astype(float), b[mask].astype(float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _masked_blur(img, mask, sigma):
    """Gaussian blur that uses only pixels inside the mask (normalised convolution).

    Pixels outside the mask, such as the black area outside a warped image or dark padding,
    do not leak into values near the mask edge. Everything beyond the image border also counts
    as outside the mask (zero border), so a mask that touches the image edge is handled the
    same way as any other mask edge.
    """
    m = mask.astype(np.float32)
    border = cv2.BORDER_CONSTANT
    weight = cv2.GaussianBlur(m, (0, 0), sigma, borderType=border)
    blurred = cv2.GaussianBlur(img * m, (0, 0), sigma, borderType=border) / np.maximum(weight, 1e-6)
    return blurred * m


def page_overlap(mask_a, mask_b, H):
    """Overlap coefficient and page-area ratio after page A is warped onto page B.

    The warped page A, page B and their shared area are all measured in the pixels of image B, after the
    same 5 x 5 erosion. The overlap coefficient is the shared area over the smaller of the two page areas,
    so it lies between 0 and 1. It is not an intersection over union: a value of 1 means the smaller page
    lies wholly inside the larger one, whatever their sizes. The page-area ratio (smaller area over larger
    area) shows how different the two sizes are. Returns the coefficient, the ratio, the eroded shared area
    (the pixels later used for the correlations) and the warped page A.
    """
    h, w = mask_b.shape
    warped_a = cv2.warpPerspective(mask_a.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
    kernel = np.ones((5, 5), np.uint8)
    erode = lambda m: cv2.erode(m.astype(np.uint8), kernel) > 0
    shared = erode(warped_a & mask_b)
    areas = sorted((int(erode(warped_a).sum()), int(erode(mask_b).sum())))
    coefficient = float(shared.sum() / areas[0]) if areas[0] else 0.0
    ratio = float(areas[0] / areas[1]) if areas[1] else 0.0
    return coefficient, ratio, shared, warped_a


def homography_checks(H, width, height):
    """Approximate geometric summary of a homography and whether it is plausible.

    Rotation and scale come from the 2x2 upper-left part of H, so they are approximate
    summaries of a projective transform, not exact global values.
    """
    A = H[:2, :2]
    det = float(np.linalg.det(A))
    scale = float(np.sqrt(abs(det)))
    rotation = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))
    perspective = float(np.abs(H[2, :2]).max())
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    convex = bool(cv2.isContourConvex(moved.astype(np.float32)))
    valid = det > 0 and 0.5 <= scale <= 2.0 and perspective < 0.002 and convex
    return {"rotation_deg": rotation, "scale": scale, "perspective": perspective,
            "convex": convex, "valid_geometry": bool(valid)}


def align_pair(fa, fb):
    """Align image A onto image B and return the pair measurements.

    Returns a dict with match counts, inlier ratio, median reprojection error, geometry,
    overlap coefficient and page-area ratio (see page_overlap) and three masked correlations on the valid overlapping page area:
    plain grey values, low-frequency appearance (light and large printed areas) and fine detail.
    """
    out = {"matches": 0, "inliers": 0, "inlier_ratio": None, "median_reproj_error": None,
           "overlap_coefficient": None, "page_area_ratio": None, "corr": None, "corr_low_frequency": None, "corr_detail": None,
           "rotation_deg": None, "scale": None, "perspective": None, "convex": None,
           "valid_geometry": False, "aligned": False}
    if fa["descriptors"] is None or fb["descriptors"] is None:
        return out, None
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(fa["descriptors"], fb["descriptors"], k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < RATIO_TEST * n.distance]
    out["matches"] = len(good)
    if len(good) < MIN_MATCHES:
        return out, None
    pa = np.float32([fa["keypoints"][m.queryIdx].pt for m in good])
    pb = np.float32([fb["keypoints"][m.trainIdx].pt for m in good])
    H, inliers = cv2.findHomography(pa, pb, cv2.RANSAC, RANSAC_PIXELS)
    if H is None:
        return out, None
    inliers = inliers.ravel().astype(bool)
    out["inliers"] = int(inliers.sum())
    out["inlier_ratio"] = float(inliers.mean())
    if inliers.sum() < MIN_INLIERS:
        return out, None
    projected = cv2.perspectiveTransform(pa[inliers].reshape(-1, 1, 2), H).reshape(-1, 2)
    out["median_reproj_error"] = float(np.median(np.linalg.norm(projected - pb[inliers], axis=1)))

    gb = fb["gray"]
    h, w = gb.shape
    out.update(homography_checks(H, fa["gray"].shape[1], fa["gray"].shape[0]))
    warped = cv2.warpPerspective(fa["gray"], H, (w, h))
    out["overlap_coefficient"], out["page_area_ratio"], valid, warped_mask = page_overlap(fa["mask"], fb["mask"], H)
    support = warped_mask & fb["mask"]

    # Smoothing uses only the shared page area, so nothing outside it affects the values.
    wa, wb = warped.astype(np.float32), gb.astype(np.float32)
    out["corr"] = _masked_corr(wa, wb, valid)
    out["corr_low_frequency"] = _masked_corr(_masked_blur(wa, support, 25), _masked_blur(wb, support, 25), valid)
    out["corr_detail"] = _masked_corr(wa - _masked_blur(wa, support, 1.5), wb - _masked_blur(wb, support, 1.5), valid)
    out["aligned"] = True
    return out, {"H": H, "warped": warped, "valid": valid}
