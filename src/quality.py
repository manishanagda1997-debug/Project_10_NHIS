"""Image quality measures for the data audit."""

import cv2
import numpy as np

PADDING_LEVEL = 40  # grey value below which an edge-connected region counts as dark padding


def dark_padding(gray):
    """Dark regions connected to the image edges (left behind by a rotation or shift).

    Printed text and table lines are dark too, but they sit inside the page and do not
    reach the image edge, so only edge-connected dark regions count.
    """
    dark = (gray < PADDING_LEVEL).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge_labels = edge_labels[edge_labels != 0]
    return np.isin(labels, edge_labels)


def stretched_fill(gray):
    """Edge areas filled by repeating the outermost pixels (stretched streaks).

    When an image is zoomed out or rotated, the empty edge can be filled by copying the
    last row or column outwards. Each copied pixel then equals its neighbour exactly, which
    never happens on a real photo of paper. The fill is every run of exactly equal pixels
    that starts at an image edge.
    """
    g = gray.astype(np.int16)
    h, w = g.shape
    fill = np.zeros((h, w), dtype=bool)
    down = np.zeros((h, w), dtype=bool)
    down[:-1] = g[1:] == g[:-1]
    fill |= np.cumprod(down, axis=0).astype(bool)
    up = np.zeros((h, w), dtype=bool)
    up[1:] = g[1:] == g[:-1]
    fill |= np.cumprod(up[::-1], axis=0)[::-1].astype(bool)
    right = np.zeros((h, w), dtype=bool)
    right[:, :-1] = g[:, 1:] == g[:, :-1]
    fill |= np.cumprod(right, axis=1).astype(bool)
    left = np.zeros((h, w), dtype=bool)
    left[:, 1:] = g[:, 1:] == g[:, :-1]
    fill |= np.cumprod(left[:, ::-1], axis=1)[:, ::-1].astype(bool)
    return fill


def page_mask(gray):
    """True for real page pixels: neither dark padding nor stretched fill."""
    return ~(dark_padding(gray) | stretched_fill(gray))


def blur_score(gray, mask):
    """Variance of the Laplacian on the page area. Higher means sharper edges."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[mask].var())


def brightness_contrast(gray, mask):
    """Mean and standard deviation of the grey values on the page area."""
    values = gray[mask].astype(float)
    return float(values.mean()), float(values.std())


def quality_row(gray):
    """All quality measures for one greyscale image."""
    padding = dark_padding(gray)
    fill = stretched_fill(gray) & ~padding
    mask = ~(padding | fill)
    brightness, contrast = brightness_contrast(gray, mask)
    return {
        "blur_score": blur_score(gray, mask),
        "brightness": brightness,
        "contrast": contrast,
        "dark_padding_share": float(padding.mean()),
        "stretched_fill_share": float(fill.mean()),
    }
