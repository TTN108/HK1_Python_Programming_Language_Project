"""Kiểm thử cho tools/quick_label.py (không làm thay đổi dữ liệu thật)."""
import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.quick_label import (
    CLASS_TO_ID,
    MONEY_CLASSES,
    MONEY_DIR_NAME,
    canvas_box_to_yolo,
    clear_label_file,
    collect_dataset_stats,
    discover_background_images,
    discover_money_images,
    load_yolo_labels,
    package_dataset_zip,
    save_yolo_labels,
    yolo_box_to_canvas,
)


def _make_rgb_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG", quality=90)


def test_discover_and_label_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "img"
    labels = root / "_yolo_labels"
    _make_rgb_image(root / MONEY_DIR_NAME / "50000" / "bill_b.jpg", (640, 480), (200, 120, 120))
    _make_rgb_image(root / MONEY_DIR_NAME / "50000" / "bill_a.jpg", (640, 480), (200, 120, 120))
    _make_rgb_image(root / MONEY_DIR_NAME / "1000" / "small.jpg", (640, 480), (120, 120, 120))
    _make_rgb_image(root / "ảnh người" / "face.jpg", (400, 400), (180, 140, 120))
    _make_rgb_image(root / "ảnh vật" / "wall.jpg", (400, 400), (220, 220, 220))

    items = discover_money_images(root / MONEY_DIR_NAME, labels)
    assert [it.denomination for it in items] == ["1000", "50000", "50000"]
    assert [it.path.name for it in items] == ["small.jpg", "bill_a.jpg", "bill_b.jpg"]
    assert items[1].class_id == CLASS_TO_ID["50000"]

    bgs = discover_background_images(root)
    assert len(bgs["person"]) == 1
    assert len(bgs["objects"]) == 1

    # Click quá nhỏ phải bị bỏ qua
    assert canvas_box_to_yolo(50, 50, 54, 54, 10, 10, 400, 300, items[1].class_id) is None

    # Khứ hồi Canvas <-> YOLO giữ nguyên tọa độ chuẩn hóa
    box = canvas_box_to_yolo(110, 70, 310, 190, 10, 10, 400, 300, items[1].class_id)
    assert box is not None
    save_yolo_labels(items[1].label_path, [box])
    loaded = load_yolo_labels(items[1].label_path)
    assert len(loaded) == 1
    assert loaded[0][0] == CLASS_TO_ID["50000"]

    rx1, ry1, rx2, ry2 = yolo_box_to_canvas(loaded[0], 10, 10, 400, 300)
    assert abs(rx1 - 110) < 1e-3 and abs(ry1 - 70) < 1e-3
    assert abs(rx2 - 310) < 1e-3 and abs(ry2 - 190) < 1e-3

    clear_label_file(items[1].label_path)
    assert load_yolo_labels(items[1].label_path) == []


def test_package_dataset_zip_ascii_and_resize(tmp_path: Path) -> None:
    root = tmp_path / "img"
    labels = root / "_yolo_labels"
    zip_out = root / "custom_webcam_dataset.zip"

    labeled_img = root / MONEY_DIR_NAME / "50000" / "WIN_1.jpg"
    unlabeled_img = root / MONEY_DIR_NAME / "10000" / "WIN_2.jpg"
    _make_rgb_image(labeled_img, (2400, 1600), (190, 130, 130))
    _make_rgb_image(unlabeled_img, (1920, 1080), (180, 180, 140))
    _make_rgb_image(root / "ảnh người" / "người_1.jpg", (2640, 1980), (150, 120, 110))
    _make_rgb_image(root / "ảnh vật" / "vật_1.jpg", (500, 375), (100, 150, 200))

    items = discover_money_images(root / MONEY_DIR_NAME, labels)
    item_50k = next(it for it in items if it.denomination == "50000")
    save_yolo_labels(item_50k.label_path, [(CLASS_TO_ID["50000"], 0.5, 0.5, 0.4, 0.25)])

    stats = collect_dataset_stats(root, labels)
    assert stats["money_total"] == 2
    assert stats["money_labeled"] == 1
    assert stats["money_unlabeled"] == 1

    summary = package_dataset_zip(root, labels, zip_out, max_side=1280)
    assert summary["labeled_money"] == 1
    assert summary["unlabeled_money"] == 1
    assert summary["bg_person"] == 1
    assert summary["bg_objects"] == 1
    assert zip_out.is_file()

    with zipfile.ZipFile(zip_out, "r") as zf:
        names = zf.namelist()
        for name in names:
            assert name.isascii(), f"Non-ASCII zip member: {name}"
        assert "custom_webcam_dataset/classes.json" in names
        assert "custom_webcam_dataset/manifest.json" in names
        assert "custom_webcam_dataset/labeled_money/images/50000_0001.jpg" in names
        assert "custom_webcam_dataset/labeled_money/labels/50000_0001.txt" in names
        assert "custom_webcam_dataset/backgrounds/person/person_0001.jpg" in names
        assert "custom_webcam_dataset/backgrounds/objects/obj_0001.jpg" in names

        classes_data = json.loads(zf.read("custom_webcam_dataset/classes.json").decode("utf-8"))
        assert classes_data["classes"] == MONEY_CLASSES
        manifest = json.loads(zf.read("custom_webcam_dataset/manifest.json").decode("utf-8"))
        assert manifest["unlabeled_money"] == 1

        with zf.open("custom_webcam_dataset/labeled_money/images/50000_0001.jpg") as f:
            with Image.open(f) as zipped_im:
                assert max(zipped_im.size) == 1280
                assert zipped_im.size == (1280, 853)
