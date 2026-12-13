"""Shared project settings."""

SEED = 42

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Settings for the original Thyrocare dataset only. Any other dataset gets its
# own settings and is never mixed into these counts.
EXPECTED_IMAGE_COUNT = 100

# The three report pages in the original dataset have different image sizes
# (width, height). The size is a quick first check of the page group; the data
# audit confirms the groups with image similarity and OCR text.
PAGE_GROUPS_BY_SIZE = {
    (939, 631): "thyroid",
    (1068, 635): "liver",
    (635, 1043): "vitamin",
}

EXPECTED_PAGE_COUNTS = {"thyroid": 51, "liver": 21, "vitamin": 28}
