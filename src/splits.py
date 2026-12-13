"""Train, validation and test split by page and sharpness third, and leave-one-page-out folds.

The rule is fixed before any assignment is generated:

1. Within each page, all images (base image included) are sorted from sharpest to most blurred by
   `blur_score`, with ties broken by file name, and cut into three consecutive thirds as equal as
   possible, larger thirds first.
2. The test and validation counts of a page are spread evenly over its thirds. A remaining test place
   goes to the most blurred third first; remaining validation places go to the sharpest third first,
   then the middle one.
3. The base image of each page is placed in training before the random step and is never eligible for
   validation or test.
4. One generator, numpy.random.default_rng(SEED), runs in the fixed order P1, P2, P3 and, within a page,
   sharp, middle, blurred. For each third it permutes the eligible images (file-name order); the first
   images fill the test places, the next ones the validation places, and the rest go to training.
5. Same-page pairs across the three partition boundaries (train-test, train-validation, validation-test)
   with a pHash distance up to 2, and for each page and boundary the three closest pairs (ties at the
   third distance included), are reviewed visually as visible_difference or no_visible_difference.
   A no_visible_difference pair across train-test moves the test image to training; across
   validation-test it moves the test image to validation. In both cases the next image of the same page,
   third and destination in the seeded permutation takes the test place (never a base image, an image
   moved before or an image in a no_visible_difference pair). A train-validation pair is recorded only.
   Moves happen one at a time: before each move every listed pair has a decision, and after each move the
   list is built again, so a new pair is reviewed before the next move.
   When no replacement remains, the split stops with an error; the seed and the distance are not changed.
   Each pair is shown side by side and laid over each other, with measured differences beside it.
"""

import numpy as np
import pandas as pd

SEED = 42
PAGE_ORDER = ["P1", "P2", "P3"]
THIRDS = ["sharp", "middle", "blurred"]
SPLITS = ["train", "validation", "test"]
SPLIT_SIZES = {"P1": {"test": 10, "validation": 8}, "P2": {"test": 4, "validation": 3}, "P3": {"test": 6, "validation": 4}}
EXTRA_ORDER = {"test": ["blurred", "middle", "sharp"], "validation": ["sharp", "middle", "blurred"]}
FOLD_ROLES = ["train", "validation", "held_out", "not_used"]


def sharpness_thirds(images):
    """Sharpness third of every image, decided within its page (sharpest third first)."""
    thirds = pd.Series(index=images.index, dtype=object)
    for _, page in images.groupby("page_id"):
        ordered = page.sort_values(["blur_score", "image"], ascending=[False, True])
        for third, part in zip(THIRDS, np.array_split(ordered.index.to_numpy(), 3)):
            thirds.loc[part] = third
    return thirds


def third_quotas(total, extra_order):
    """Spread `total` places over the three thirds as evenly as possible; extra places follow `extra_order`."""
    base, extra = divmod(total, 3)
    quotas = {third: base for third in THIRDS}
    for third in extra_order[:extra]:
        quotas[third] += 1
    return quotas


def assign_splits(images, seed=SEED, sizes=SPLIT_SIZES):
    """Assign every image to train, validation or test.

    `images` needs the columns image, page_id, blur_score and base_image. The result adds `third`,
    `split` and `permutation_rank` (the image's place in the seeded permutation of its page and third;
    -1 for a base image).
    """
    out = images.sort_values("image").reset_index(drop=True).copy()
    out["third"] = sharpness_thirds(out)
    out["split"] = np.where(out["base_image"], "train", None)
    out["permutation_rank"] = -1
    rng = np.random.default_rng(seed)
    for page in PAGE_ORDER:
        quotas = {s: third_quotas(sizes[page][s], EXTRA_ORDER[s]) for s in ("test", "validation")}
        for third in THIRDS:
            eligible = out[(out["page_id"] == page) & (out["third"] == third) & ~out["base_image"]].sort_values("image")
            order = eligible.index.to_numpy()[rng.permutation(len(eligible))]
            n_test, n_val = quotas["test"][third], quotas["validation"][third]
            if len(order) < n_test + n_val:
                raise ValueError(f"{page} {third}: {len(order)} eligible images for {n_test + n_val} places")
            out.loc[order, "permutation_rank"] = np.arange(len(order))
            out.loc[order[:n_test], "split"] = "test"
            out.loc[order[n_test:n_test + n_val], "split"] = "validation"
            out.loc[order[n_test + n_val:], "split"] = "train"
    return out


def move_test_image(splits, image, to="train", blocked=()):
    """Move a test image to `to` (training or validation) and give its test place to the next image of `to`.

    The replacement is the image of the same page and third in partition `to` with the lowest permutation
    rank, leaving out base images, images moved out of the test before and the images in `blocked`.
    Returns the new table and the name of the replacement image; raises an error when none remains.
    """
    out = splits.copy()
    row = out.loc[out["image"] == image].iloc[0]
    if row["split"] != "test":
        raise ValueError(f"{image} is not a test image")
    if "moved_from_test" not in out:
        out["moved_from_test"] = False
    candidates = out[(out["page_id"] == row["page_id"]) & (out["third"] == row["third"]) & (out["split"] == to)
                     & ~out["base_image"] & ~out["moved_from_test"] & ~out["image"].isin(blocked)].sort_values("permutation_rank")
    if candidates.empty:
        raise ValueError(f"No {to} image of {row['page_id']}, {row['third']} third, can replace {image}: the split cannot meet the rule")
    replacement = candidates.iloc[0]["image"]
    out.loc[out["image"] == image, ["split", "moved_from_test"]] = [to, True]
    out.loc[out["image"] == replacement, "split"] = "test"
    return out, replacement


def add_page_folds(splits):
    """Add one role column per leave-one-page-out fold: train, validation, held_out or not_used.

    A fold built for page P trains on the training images of the other pages, stops early on their
    validation images and is measured on every non-test image of page P. Test images are never used.
    """
    out = splits.copy()
    for held_out in PAGE_ORDER:
        role = np.where(out["split"] == "test", "not_used",
               np.where(out["page_id"] == held_out, "held_out", out["split"]))
        out[f"fold_{held_out}"] = role
    return out


def check_splits(splits, sizes=SPLIT_SIZES):
    """Problems with a split table; an empty list means every rule holds."""
    problems = []
    if splits["image"].duplicated().any():
        problems.append("an image appears more than once")
    if not splits["split"].isin(SPLITS).all():
        problems.append("an image has no split")
    if (splits.loc[splits["base_image"], "split"] != "train").any():
        problems.append("a base image is outside training")
    for page in PAGE_ORDER:
        part = splits[splits["page_id"] == page]
        counts = part["split"].value_counts()
        for s in ("test", "validation"):
            if counts.get(s, 0) != sizes[page][s]:
                problems.append(f"{page}: {counts.get(s, 0)} {s} images instead of {sizes[page][s]}")
        for s in SPLITS:
            missing = set(THIRDS) - set(part.loc[part["split"] == s, "third"])
            if missing:
                problems.append(f"{page} {s}: no image from the {', '.join(sorted(missing))} third")
        if "third" in part:
            quotas = {s: third_quotas(sizes[page][s], EXTRA_ORDER[s]) for s in ("test", "validation")}
            for third in THIRDS:
                in_third = part[part["third"] == third]
                expected = {**{s: quotas[s][third] for s in ("test", "validation")}}
                expected["train"] = len(in_third) - expected["test"] - expected["validation"]
                for s in SPLITS:
                    found = int((in_third["split"] == s).sum())
                    if found != expected[s]:
                        problems.append(f"{page} {third} third: {found} {s} images instead of {expected[s]}")
    return problems


def check_folds(splits):
    """Problems with the leave-one-page-out folds; an empty list means every rule holds."""
    problems = []
    non_test = splits["split"] != "test"
    for held_out in PAGE_ORDER:
        col = f"fold_{held_out}"
        roles = splits[col]
        if not roles.isin(FOLD_ROLES).all():
            problems.append(f"{col}: unknown role")
        if (roles[~non_test] != "not_used").any():
            problems.append(f"{col}: a test image has a role")
        if (roles[non_test] == "not_used").any():
            problems.append(f"{col}: a non-test image has no role")
        page = splits["page_id"] == held_out
        if roles[page & non_test].ne("held_out").any():
            problems.append(f"{col}: a non-test image of the held-out page is not held out")
        if roles[~page].eq("held_out").any():
            problems.append(f"{col}: an image of another page is held out")
    return problems


BOUNDARIES = ["train-test", "validation-test", "train-validation"]


def review_pairs(splits, hash_pairs, max_distance=2, at_least=3):
    """Same-page pairs across partition boundaries that need a visual review.

    A pair is listed when its pHash distance is at most `max_distance`, or when it is among the
    `at_least` closest pairs of its page and boundary (every pair at the distance of the third closest
    is included). Each pair appears once; `image_1` is in the earlier partition (train, validation, test).
    """
    rank = {s: i for i, s in enumerate(SPLITS)}
    split_of = dict(zip(splits["image"], splits["split"]))
    page_of = dict(zip(splits["image"], splits["page_id"]))
    p = hash_pairs[["image_a", "image_b", "phash", "dhash"]].copy()
    p = p[p["image_a"].map(page_of).eq(p["image_b"].map(page_of)) & p["image_a"].map(split_of).ne(p["image_b"].map(split_of))]
    first = p["image_a"].map(split_of).map(rank) < p["image_b"].map(split_of).map(rank)
    p["image_1"] = np.where(first, p["image_a"], p["image_b"])
    p["image_2"] = np.where(first, p["image_b"], p["image_a"])
    p["page_id"] = p["image_1"].map(page_of)
    p["boundary"] = p["image_1"].map(split_of) + "-" + p["image_2"].map(split_of)
    p = p.sort_values(["page_id", "boundary", "phash", "dhash", "image_1", "image_2"])
    nth = p.groupby(["page_id", "boundary"])["phash"].transform(lambda d: d.iloc[min(at_least, len(d)) - 1])
    chosen = p[(p["phash"] <= max_distance) | (p["phash"] <= nth)]
    chosen = chosen.assign(order=chosen["boundary"].map({b: i for i, b in enumerate(BOUNDARIES)}))
    chosen = chosen.sort_values(["order", "page_id", "phash", "dhash", "image_1", "image_2"])
    return chosen[["page_id", "boundary", "image_1", "image_2", "phash", "dhash"]].reset_index(drop=True)


def apply_review(splits, decisions, hash_pairs, max_distance=2, at_least=3):
    """Apply the no_visible_difference decisions one move at a time.

    Before every move, each pair on the current review list must have a decision; if one has none, the
    process stops and returns it, so it is reviewed before any further move. A move takes the first
    no_visible_difference pair across the train-test boundary (then validation-test) and moves its test
    image; the review list is then built again from all images. The process ends when no
    no_visible_difference pair crosses either test boundary. `decisions` holds image_1, image_2 and
    decision. Returns the table, the list of moves and the listed pairs still without a decision.
    """
    key = lambda a, b: tuple(sorted((a, b)))
    decided = {key(a, b): d for a, b, d in zip(decisions["image_1"], decisions["image_2"], decisions["decision"])}
    same = [pair for pair, d in decided.items() if d == "no_visible_difference"]
    blocked = {image for pair in same for image in pair}
    out, moves = splits.copy(), []
    while True:
        listed = review_pairs(out, hash_pairs, max_distance=max_distance, at_least=at_least)
        undecided = listed[[key(a, b) not in decided for a, b in zip(listed["image_1"], listed["image_2"])]]
        if len(undecided):
            return out, moves, undecided.reset_index(drop=True)
        split_of = dict(zip(out["image"], out["split"]))
        crossing = []
        for a, b in sorted(same):
            sides = {split_of[a], split_of[b]}
            if "test" in sides and len(sides) == 2:
                other = (sides - {"test"}).pop()
                crossing.append((0 if other == "train" else 1, a if split_of[a] == "test" else b, other, a, b))
        if not crossing:
            return out, moves, undecided.reset_index(drop=True)
        _, test_image, to, a, b = sorted(crossing)[0]
        out, replacement = move_test_image(out, test_image, to=to, blocked=blocked)
        moves.append({"moved_image": test_image, "to": to, "replacement_to_test": replacement, "pair": f"{a} | {b}"})


def exclusion_counts(splits, annotations, group="split"):
    """Per split (or fold role) and class: boxes and images left out of detector work, and fields left out
    of or limited in the text evaluation."""
    a = annotations.merge(splits[["image", group]], on="image")
    has_box = a["x1"].notna()
    uncertain_box_images = set(a.loc[has_box & (a["box_status"] == "uncertain"), "image"])
    rows = []
    for (g, cls), part in a.groupby([group, "class_name"]):
        box = part["x1"].notna()
        rows.append({
            group: g, "class_name": cls, "fields": len(part), "boxes": int(box.sum()),
            "uncertain_boxes_left_out_of_scoring": int((box & (part["box_status"] == "uncertain")).sum()),
            "boxes_in_images_left_out_of_training": int((box & part["image"].isin(uncertain_box_images)).sum()),
            "texts_left_out_uncertain": int((part["transcription_status"] == "uncertain").sum()),
            "edge_truncated_fields": int(part["visibility_status"].str.startswith("edge_truncated").sum()),
            "fields_without_box": int((~box).sum()),
        })
    table = pd.DataFrame(rows)
    images_out = (splits.assign(left_out=splits["image"].isin(uncertain_box_images))
                  .groupby(group)["left_out"].sum().rename("images_left_out_of_detector_training"))
    return table, images_out


def similarity_fit(points_1, points_2):
    """Size factor and turn (degrees) of the best fit that maps points_1 onto points_2 by a shift, one
    uniform size change and a turn (least squares, no mirroring)."""
    p, q = np.asarray(points_1, float), np.asarray(points_2, float)
    x, y = p - p.mean(0), q - q.mean(0)
    u, s, vt = np.linalg.svd(y.T @ x)
    d = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    scale = float((s * np.diag(d)).sum() / (x ** 2).sum())
    return scale, float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))


def pair_measures(pairs, annotations, quality):
    """Measured differences between the two photos of each listed pair.

    From the labelled boxes found in both images: the median shift of the box centres in pixels, and the
    size change (per cent) and turn (degrees) of the best fit from image_1 to image_2. From the audit: the
    change in sharpness (blur_score, per cent) and in mean brightness (grey levels). The last column counts
    the fields whose visibility status differs, such as a field cut at the photo edge in one image only.
    """
    boxes = annotations[annotations["x1"].notna()].assign(
        cx=lambda a: (a["x1"] + a["x2"]) / 2, cy=lambda a: (a["y1"] + a["y2"]) / 2).set_index(["image", "field_id"])
    q = quality.set_index("image")
    rows = []
    for a, b in zip(pairs["image_1"], pairs["image_2"]):
        box_a, box_b = boxes.loc[a], boxes.loc[b]
        shared = box_a.index.intersection(box_b.index)
        p, r = box_a.loc[shared, ["cx", "cy"]].to_numpy(float), box_b.loc[shared, ["cx", "cy"]].to_numpy(float)
        scale, turn = similarity_fit(p, r)
        rows.append({
            "box_shift_px": round(float(np.median(np.linalg.norm(r - p, axis=1))), 1),
            "size_change_pct": round((scale - 1) * 100, 1),
            "turn_deg": round(turn, 2),
            "blur_score_change_pct": round((q.loc[b, "blur_score"] / q.loc[a, "blur_score"] - 1) * 100, 1),
            "brightness_change": round(float(q.loc[b, "brightness"] - q.loc[a, "brightness"]), 1),
            "fields_with_other_visibility": int((box_a.loc[shared, "visibility_status"] != box_b.loc[shared, "visibility_status"]).sum()),
        })
    return pd.concat([pairs.reset_index(drop=True), pd.DataFrame(rows, index=range(len(rows)))], axis=1)
