"""Tests for the split rules in src/splits.py, on made-up image tables.

Run from the project folder:  python -m pytest tests
"""

import numpy as np
import pytest
import pandas as pd

from src.splits import (THIRDS, add_page_folds, apply_review, assign_splits, check_folds, check_splits, exclusion_counts,
                        move_test_image, review_pairs, sharpness_thirds, third_quotas)


def make_images(seed=0):
    """51, 21 and 28 images for P1, P2 and P3 with distinct sharpness scores and one base image each."""
    rng = np.random.default_rng(seed)
    rows = []
    for page, n in (("P1", 51), ("P2", 21), ("P3", 28)):
        scores = rng.permutation(np.arange(n) * 7.5 + 100)
        for i in range(n):
            rows.append({"image": f"{page.lower()}_{i:03d}.jpg", "page_id": page, "blur_score": scores[i], "base_image": i == 5})
    return pd.DataFrame(rows)


def test_thirds_are_cut_by_sharpness_with_larger_thirds_first():
    images = make_images()
    images["third"] = sharpness_thirds(images)
    sizes = images.groupby(["page_id", "third"]).size()
    assert [sizes[("P1", t)] for t in THIRDS] == [17, 17, 17]
    assert [sizes[("P2", t)] for t in THIRDS] == [7, 7, 7]
    assert [sizes[("P3", t)] for t in THIRDS] == [10, 9, 9]
    p3 = images[images["page_id"] == "P3"]
    assert p3.loc[p3["third"] == "sharp", "blur_score"].min() > p3.loc[p3["third"] == "middle", "blur_score"].max()


def test_ties_in_sharpness_are_broken_by_file_name():
    images = pd.DataFrame({"image": ["c.jpg", "a.jpg", "b.jpg"], "page_id": "P1", "blur_score": [5.0, 5.0, 5.0]})
    thirds = sharpness_thirds(images)
    assert dict(zip(images["image"], thirds)) == {"a.jpg": "sharp", "b.jpg": "middle", "c.jpg": "blurred"}


def test_extra_places_follow_the_fixed_order():
    assert third_quotas(10, ["blurred", "middle", "sharp"]) == {"sharp": 3, "middle": 3, "blurred": 4}
    assert third_quotas(8, ["sharp", "middle", "blurred"]) == {"sharp": 3, "middle": 3, "blurred": 2}
    assert third_quotas(4, ["blurred", "middle", "sharp"]) == {"sharp": 1, "middle": 1, "blurred": 2}


def test_assignment_meets_every_rule_and_repeats_with_the_same_seed():
    images = make_images()
    first, second = assign_splits(images), assign_splits(images.sample(frac=1, random_state=3))
    assert check_splits(first) == []
    assert first.set_index("image")["split"].equals(second.set_index("image")["split"])
    counts = first.groupby(["page_id", "split"]).size()
    assert [counts[("P1", s)] for s in ("train", "validation", "test")] == [33, 8, 10]
    assert [counts[("P2", s)] for s in ("train", "validation", "test")] == [14, 3, 4]
    assert [counts[("P3", s)] for s in ("train", "validation", "test")] == [18, 4, 6]
    p1_test = first[(first["page_id"] == "P1") & (first["split"] == "test")]["third"].value_counts()
    assert p1_test.to_dict() == {"blurred": 4, "sharp": 3, "middle": 3}


def test_base_images_always_stay_in_training():
    for seed in range(5):
        splits = assign_splits(make_images(), seed=seed)
        assert (splits.loc[splits["base_image"], "split"] == "train").all()
        assert (splits.loc[splits["base_image"], "permutation_rank"] == -1).all()


def test_folds_never_use_test_images_and_hold_out_whole_pages():
    splits = add_page_folds(assign_splits(make_images()))
    assert check_folds(splits) == []
    for page in ("P1", "P2", "P3"):
        roles = splits[f"fold_{page}"]
        assert (roles[splits["split"] == "test"] == "not_used").all()
        held = splits[roles == "held_out"]
        assert set(held["page_id"]) == {page} and (held["split"] != "test").all()
        assert len(held) == ((splits["page_id"] == page) & (splits["split"] != "test")).sum()
        assert set(roles[splits["page_id"] != page]) <= {"train", "validation", "not_used"}


def test_fold_check_finds_a_test_image_with_a_role():
    splits = add_page_folds(assign_splits(make_images()))
    k = splits.index[splits["split"] == "test"][0]
    splits.loc[k, "fold_P2"] = "train"
    assert any("a test image has a role" in p for p in check_folds(splits))


def test_moving_a_test_image_keeps_the_counts_and_uses_the_next_permuted_image():
    splits = assign_splits(make_images())
    test_image = splits[(splits["page_id"] == "P2") & (splits["split"] == "test")].iloc[0]
    moved, replacement = move_test_image(splits, test_image["image"])
    assert check_splits(moved) == []
    new = moved.set_index("image")
    assert new.loc[test_image["image"], "split"] == "train" and new.loc[replacement, "split"] == "test"
    assert new.loc[replacement, "third"] == test_image["third"] and new.loc[replacement, "page_id"] == "P2"
    trains = splits[(splits["page_id"] == "P2") & (splits["third"] == test_image["third"]) & (splits["split"] == "train")
                    & ~splits["base_image"]]
    assert replacement == trains.sort_values("permutation_rank").iloc[0]["image"]


def test_review_pairs_cover_all_three_boundaries_and_ties_at_the_third_distance():
    splits = pd.DataFrame({"image": list("abcdefg"), "page_id": ["P1"] * 6 + ["P2"],
                           "split": ["train", "test", "train", "test", "validation", "train", "test"]})
    hash_pairs = pd.DataFrame({
        "image_a": ["a", "a", "c", "c", "b", "e", "e", "a", "f", "f", "a"],
        "image_b": ["b", "d", "b", "d", "d", "a", "b", "c", "b", "d", "g"],
        "phash":   [1, 9, 12, 20, 0, 3, 7, 0, 12, 25, 0],
        "dhash":   [3, 9, 10, 20, 1, 2, 8, 0, 11, 25, 0]})
    pairs = review_pairs(splits, hash_pairs, max_distance=2, at_least=3)
    got = list(zip(pairs["boundary"], pairs["image_1"], pairs["image_2"], pairs["phash"]))
    # train-test: a|b at 1, a|d at 9, then two pairs tie at 12 (c|b and f|b); c|d at 20 and f|d at 25 are left out.
    # validation-test: e|b at 7. train-validation: a|e at 3. Same-split pairs (b|d, a|c) and other pages (a|g) are left out.
    assert got == [("train-test", "a", "b", 1), ("train-test", "a", "d", 9), ("train-test", "c", "b", 12),
                   ("train-test", "f", "b", 12), ("validation-test", "e", "b", 7), ("train-validation", "a", "e", 3)]


NO_HASH_PAIRS = pd.DataFrame(columns=["image_a", "image_b", "phash", "dhash"])


def test_a_train_test_pair_without_visible_difference_moves_the_test_image_to_training():
    splits = assign_splits(make_images())
    p1 = splits[splits["page_id"] == "P1"]
    test_image = p1[p1["split"] == "test"].iloc[0]
    partner = p1[(p1["split"] == "train") & ~p1["base_image"]].iloc[0]["image"]
    decisions = pd.DataFrame({"image_1": [partner], "image_2": [test_image["image"]], "decision": ["no_visible_difference"]})
    new, moves, undecided = apply_review(splits, decisions, NO_HASH_PAIRS)
    assert check_splits(new) == []
    assert len(moves) == 1 and moves[0]["to"] == "train"
    assert new.set_index("image").loc[test_image["image"], "split"] == "train"
    assert moves[0]["replacement_to_test"] != partner


def test_a_validation_test_pair_moves_the_test_image_to_validation():
    splits = assign_splits(make_images())
    p1 = splits[(splits["page_id"] == "P1") & (splits["third"] == "sharp")]
    test_image, partner = p1[p1["split"] == "test"].iloc[0]["image"], p1[p1["split"] == "validation"].iloc[0]["image"]
    decisions = pd.DataFrame({"image_1": [partner], "image_2": [test_image], "decision": ["no_visible_difference"]})
    new, moves, undecided = apply_review(splits, decisions, NO_HASH_PAIRS)
    assert check_splits(new) == []
    s = new.set_index("image")["split"]
    assert s[test_image] == "validation" and s[partner] == "validation"
    assert moves[0]["replacement_to_test"] not in (test_image, partner)


def test_review_stops_when_no_replacement_remains():
    splits = assign_splits(make_images())
    p2 = splits[(splits["page_id"] == "P2") & (splits["third"] == "middle")]
    test_image, val_image = p2[p2["split"] == "test"].iloc[0]["image"], p2[p2["split"] == "validation"].iloc[0]["image"]
    decisions = pd.DataFrame({"image_1": [val_image], "image_2": [test_image], "decision": ["no_visible_difference"]})
    try:
        apply_review(splits, decisions, NO_HASH_PAIRS)  # the only validation image of that third is the partner itself
    except ValueError as error:
        assert "cannot meet the rule" in str(error)
    else:
        raise AssertionError("expected the split to stop")


def test_a_train_validation_pair_is_recorded_without_a_move():
    splits = assign_splits(make_images())
    p3 = splits[splits["page_id"] == "P3"]
    a, b = p3[p3["split"] == "train"].iloc[1]["image"], p3[p3["split"] == "validation"].iloc[0]["image"]
    new, moves, undecided = apply_review(splits, pd.DataFrame({"image_1": [a], "image_2": [b], "decision": ["no_visible_difference"]}),
                                         NO_HASH_PAIRS)
    assert moves == [] and new["split"].equals(splits["split"]) and undecided.empty


def test_a_new_pair_from_a_replacement_is_reviewed_before_the_next_move():
    splits = assign_splits(make_images())
    p1 = splits[(splits["page_id"] == "P1") & (splits["third"] == "blurred")]
    t1, t2 = sorted(p1.loc[p1["split"] == "test", "image"])[:2]
    trains = sorted(p1.loc[(p1["split"] == "train") & ~p1["base_image"], "image"])
    a, b = trains[0], trains[1]
    _, replacement = move_test_image(splits, t1, to="train", blocked={a, b, t1, t2})
    c = next(i for i in trains if i not in (a, b, replacement))
    hash_pairs = pd.DataFrame({"image_a": [a, b, replacement], "image_b": [t1, t2, c], "phash": [0, 0, 0], "dhash": [0, 0, 0]})
    decisions = pd.DataFrame({"image_1": [a, b], "image_2": [t1, t2], "decision": ["no_visible_difference"] * 2})
    first, moves, undecided = apply_review(splits, decisions, hash_pairs)
    # The first move makes the replacement a test image, so its pair with c now crosses train-test and has no decision:
    # the second move waits for it.
    assert len(moves) == 1 and moves[0]["moved_image"] == t1 and moves[0]["replacement_to_test"] == replacement
    assert list(zip(undecided["image_1"], undecided["image_2"])) == [(c, replacement)]
    assert first.set_index("image").loc[t2, "split"] == "test"
    decisions = pd.concat([decisions, pd.DataFrame({"image_1": [c], "image_2": [replacement], "decision": ["visible_difference"]})])
    final, moves, undecided = apply_review(splits, decisions, hash_pairs)
    assert [m["moved_image"] for m in moves] == [t1, t2] and undecided.empty
    assert check_splits(final) == []


def test_review_waits_until_every_listed_pair_has_a_decision():
    splits = assign_splits(make_images())
    p1 = splits[splits["page_id"] == "P1"]
    t, a = p1.loc[p1["split"] == "test", "image"].iloc[0], p1.loc[(p1["split"] == "train") & ~p1["base_image"], "image"].iloc[0]
    hash_pairs = pd.DataFrame({"image_a": [a], "image_b": [t], "phash": [0], "dhash": [0]})
    new, moves, undecided = apply_review(splits, pd.DataFrame(columns=["image_1", "image_2", "decision"]), hash_pairs)
    assert moves == [] and len(undecided) == 1 and new["split"].equals(splits["split"])


def test_split_check_finds_a_wrong_count_inside_a_third():
    splits = assign_splits(make_images())
    p1 = splits[splits["page_id"] == "P1"]
    test_sharp = p1[(p1["split"] == "test") & (p1["third"] == "sharp")].index[0]
    train_blurred = p1[(p1["split"] == "train") & (p1["third"] == "blurred") & ~p1["base_image"]].index[0]
    broken = splits.copy()
    broken.loc[test_sharp, "split"], broken.loc[train_blurred, "split"] = "train", "test"
    problems = check_splits(broken)
    assert "P1 sharp third: 2 test images instead of 3" in problems
    assert "P1 blurred third: 5 test images instead of 4" in problems


def test_exclusion_counts_leave_out_whole_images_with_an_uncertain_box():
    splits = pd.DataFrame({"image": ["a", "b"], "split": ["train", "test"]})
    ann = pd.DataFrame({
        "image": ["a", "a", "b", "b"], "class_name": ["value", "unit", "value", "unit"],
        "x1": [1.0, 2.0, 3.0, np.nan], "box_status": ["uncertain", "certain", "certain", "not_applicable"],
        "transcription_status": ["certain", "uncertain", "certain", "not_applicable"],
        "visibility_status": ["visible_complete", "edge_truncated_readable", "visible_complete", "outside_image"]})
    table, images_out = exclusion_counts(splits, ann)
    t = table.set_index(["split", "class_name"])
    assert t.loc[("train", "value"), "uncertain_boxes_left_out_of_scoring"] == 1
    assert t.loc[("train", "unit"), "boxes_in_images_left_out_of_training"] == 1
    assert t.loc[("train", "unit"), "texts_left_out_uncertain"] == 1
    assert t.loc[("train", "unit"), "edge_truncated_fields"] == 1
    assert t.loc[("test", "unit"), "fields_without_box"] == 1
    assert images_out.to_dict() == {"test": 0, "train": 1}


def test_similarity_fit_recovers_size_and_turn():
    from src.splits import similarity_fit
    points = np.array([[100, 100], [600, 120], [580, 400], [120, 380], [350, 250]], float)
    angle = np.radians(0.5)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = 1.05 * points @ turn.T + [10, -4]
    scale, degrees = similarity_fit(points, moved)
    assert abs(scale - 1.05) < 1e-9 and abs(degrees - 0.5) < 1e-9
    assert similarity_fit(points, points) == pytest.approx((1.0, 0.0))


def test_pair_measures_reports_shift_size_sharpness_light_and_visibility():
    from src.splits import pair_measures
    fields = ["F1", "F2", "F3", "F4"]
    corners = [(100, 100), (500, 100), (500, 300), (100, 300)]
    rows = []
    for image, dx, status in (("a.jpg", 0, "visible_complete"), ("b.jpg", 6, "visible_complete"), ("c.jpg", 0, "edge_truncated_readable")):
        for field, (x, y) in zip(fields, corners):
            vis = status if field == "F1" else "visible_complete"
            rows.append({"image": image, "field_id": field, "x1": x + dx, "y1": y, "x2": x + dx + 20, "y2": y + 10, "visibility_status": vis})
    annotations = pd.DataFrame(rows)
    quality = pd.DataFrame({"image": ["a.jpg", "b.jpg", "c.jpg"], "blur_score": [400.0, 300.0, 400.0], "brightness": [160.0, 164.0, 160.0]})
    pairs = pd.DataFrame({"image_1": ["a.jpg", "a.jpg"], "image_2": ["b.jpg", "c.jpg"]})
    out = pair_measures(pairs, annotations, quality)
    first, second = out.iloc[0], out.iloc[1]
    assert first["box_shift_px"] == 6 and first["size_change_pct"] == 0 and first["turn_deg"] == 0
    assert first["blur_score_change_pct"] == -25 and first["brightness_change"] == 4
    assert first["fields_with_other_visibility"] == 0 and second["fields_with_other_visibility"] == 1
    assert second["box_shift_px"] == 0
