import csv

import pytest

from app.eval.report import SampleResult, _cluster_purity, _html_report, _read_labels
from app.ml.detect import Box


def test_read_labels_supports_names_and_normalized_boxes(tmp_path):
    labels_file = tmp_path / "labels.csv"
    with labels_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "kind", "name", "x", "y", "w", "h"])
        writer.writeheader()
        writer.writerow(
            {
                "image_id": 17,
                "kind": "character",
                "name": "rem",
                "x": 0.1,
                "y": 0.2,
                "w": 0.3,
                "h": 0.4,
            }
        )
    labels = _read_labels(labels_file)
    assert labels[17][0]["name"] == "rem"
    assert labels[17][0]["bbox"] == (0.1, 0.2, 0.3, 0.4)


def test_read_labels_rejects_partial_bbox(tmp_path):
    labels_file = tmp_path / "labels.csv"
    labels_file.write_text("image_id,kind,name,x,y,w,h\n1,character,rem,0.1,,0.3,0.4\n")
    with pytest.raises(ValueError, match="bbox needs"):
        _read_labels(labels_file)


def test_cluster_purity_ignores_noise_and_unlabelled_detections():
    purity, count = _cluster_purity([1, 1, 1, 2, -1], ["rem", "rem", "ram", "ram", "rem"])
    assert purity == pytest.approx(3 / 4)
    assert count == 4


def test_detector_box_normalizes_as_xywh_not_xyxy():
    assert Box(10, 20, 70, 80, 0.9).normalized(100, 200) == pytest.approx((0.1, 0.1, 0.6, 0.3))


def test_phase_zero_html_escapes_paths_and_reports_clusters():
    summary = {"cluster_purity": 0.75}
    sample = SampleResult(
        image_id=1,
        path="<unsafe>",
        thumb="data:image/jpeg;base64,AA==",
        detected=1,
        wd_names=["hatsune_miku"],
        cluster_ids=[3],
    )
    report = _html_report(summary, [sample])
    assert "&lt;unsafe&gt;" in report
    assert "Cluster IDs: 3" in report
