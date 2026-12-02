"""Công cụ kéo khung gán nhãn YOLO nhanh cho ảnh tiền webcam và đóng gói ZIP lên Colab.

Mặc định đọc từ ``D:\\img``:
  - ``ảnh nền chụp cùng tiền/<mệnh_giá>/*`` -> gán nhãn bounding box YOLO 9 lớp.
  - ``ảnh người/*`` và ``ảnh vật/*`` -> tự đóng gói làm ảnh nền ``khong_phai_tien``.

Chạy giao diện kéo khung:
    python tools/quick_label.py

Xem thống kê nhanh / đóng gói ZIP không cần mở giao diện:
    python tools/quick_label.py --stats
    python tools/quick_label.py --package
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps

MONEY_CLASSES: list[str] = [
    "1000",
    "2000",
    "5000",
    "10000",
    "20000",
    "50000",
    "100000",
    "200000",
    "500000",
]
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(MONEY_CLASSES)}
IMG_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MONEY_DIR_NAME = "ảnh nền chụp cùng tiền"
OVERLAP_DIR_NAME = "tiền chồng"
BG_DIR_MAP: dict[str, str] = {
    "person": "ảnh người",
    "objects": "ảnh vật",
}
CLASS_COLORS: dict[int, str] = {
    0: "#cbd5e1",  # 1k
    1: "#d97706",  # 2k
    2: "#818cf8",  # 5k
    3: "#facc15",  # 10k
    4: "#38bdf8",  # 20k
    5: "#f472b6",  # 50k
    6: "#22c55e",  # 100k
    7: "#fb923c",  # 200k
    8: "#2dd4bf",  # 500k
}

YoloBox = tuple[int, float, float, float, float]


@dataclass(frozen=True)
class ImageItem:
    """Thông tin một ảnh tiền cần gán nhãn."""

    path: Path
    denomination: str
    class_id: int
    label_path: Path


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_EXTS


def discover_money_images(money_dir: Path, labels_dir: Path) -> list[ImageItem]:
    """Quét ảnh tiền trong các thư mục mệnh giá theo đúng thứ tự ``MONEY_CLASSES``."""
    items: list[ImageItem] = []
    if not money_dir.is_dir():
        return items

    for denom in MONEY_CLASSES:
        cls_dir = money_dir / denom
        if not cls_dir.is_dir():
            continue
        cls_id = CLASS_TO_ID[denom]
        for img_path in sorted(cls_dir.iterdir(), key=lambda p: p.name.lower()):
            if _is_image_file(img_path):
                lbl_path = labels_dir / denom / f"{img_path.stem}.txt"
                items.append(ImageItem(path=img_path, denomination=denom, class_id=cls_id, label_path=lbl_path))
    return items


def discover_overlap_images(overlap_dir: Path, labels_dir: Path) -> list[ImageItem]:
    """Quét ảnh nhiều tờ tiền chồng/xòe trong 1 thư mục phẳng (nhiều mệnh giá trên cùng ảnh)."""
    if not overlap_dir.is_dir():
        return []
    items: list[ImageItem] = []
    for img_path in sorted((p for p in overlap_dir.rglob("*") if _is_image_file(p)), key=lambda p: p.name.lower()):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        items.append(ImageItem(path=img_path, denomination="multi", class_id=5, label_path=lbl_path))
    return items


def discover_background_images(root_dir: Path) -> dict[str, list[Path]]:
    """Quét ảnh nền không chứa tiền trong ``ảnh người`` và ``ảnh vật``."""
    result: dict[str, list[Path]] = {}
    for key, folder_name in BG_DIR_MAP.items():
        folder = root_dir / folder_name
        if not folder.is_dir():
            result[key] = []
            continue
        result[key] = sorted(
            (p for p in folder.rglob("*") if _is_image_file(p)),
            key=lambda p: str(p).lower(),
        )
    return result


def load_image_rgb(path: Path) -> Image.Image:
    """Đọc ảnh hỗ trợ đường dẫn Unicode và xoay đúng theo EXIF orientation."""
    with Image.open(path) as im:
        transposed = ImageOps.exif_transpose(im)
        return transposed.convert("RGB")


def canvas_box_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_x0: float,
    img_y0: float,
    disp_w: float,
    disp_h: float,
    class_id: int,
    min_px: float = 8.0,
) -> YoloBox | None:
    """Chuyển tọa độ kéo chuột trên Canvas sang nhãn YOLO chuẩn hóa ``[0, 1]``."""
    if disp_w <= 0 or disp_h <= 0:
        return None
    left = max(img_x0, min(img_x0 + disp_w, min(x1, x2)))
    right = max(img_x0, min(img_x0 + disp_w, max(x1, x2)))
    top = max(img_y0, min(img_y0 + disp_h, min(y1, y2)))
    bottom = max(img_y0, min(img_y0 + disp_h, max(y1, y2)))

    box_w_px = right - left
    box_h_px = bottom - top
    if box_w_px < min_px or box_h_px < min_px:
        return None

    bw = max(0.0, min(1.0, box_w_px / disp_w))
    bh = max(0.0, min(1.0, box_h_px / disp_h))
    xc = max(0.0, min(1.0, ((left + right) / 2.0 - img_x0) / disp_w))
    yc = max(0.0, min(1.0, ((top + bottom) / 2.0 - img_y0) / disp_h))
    return (int(class_id), xc, yc, bw, bh)


def yolo_box_to_canvas(
    box: YoloBox,
    img_x0: float,
    img_y0: float,
    disp_w: float,
    disp_h: float,
) -> tuple[float, float, float, float]:
    """Chuyển nhãn YOLO chuẩn hóa ``(cls, xc, yc, bw, bh)`` về tọa độ Canvas."""
    _, xc, yc, bw, bh = box
    x1 = img_x0 + (xc - bw / 2.0) * disp_w
    y1 = img_y0 + (yc - bh / 2.0) * disp_h
    x2 = img_x0 + (xc + bw / 2.0) * disp_w
    y2 = img_y0 + (yc + bh / 2.0) * disp_h
    return (x1, y1, x2, y2)


def load_yolo_labels(label_path: Path) -> list[YoloBox]:
    """Đọc danh sách bounding box YOLO từ file ``.txt``."""
    if not label_path.is_file():
        return []
    boxes: list[YoloBox] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = (max(0.0, min(1.0, float(v))) for v in parts[1:5])
        if bw > 0.0 and bh > 0.0:
            boxes.append((cls_id, xc, yc, bw, bh))
    return boxes


def save_yolo_labels(label_path: Path, boxes: Sequence[YoloBox]) -> None:
    """Ghi danh sách bounding box ra file ``.txt`` theo định dạng YOLO."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cls_id, xc, yc, bw, bh in boxes]
    content = "\n".join(lines) + ("\n" if lines else "")
    label_path.write_text(content, encoding="utf-8")


def clear_label_file(label_path: Path) -> None:
    """Xóa file nhãn ``.txt`` (nếu có) để đánh dấu ảnh là chưa gán nhãn."""
    if label_path.exists():
        label_path.unlink()


def _resize_max_side(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    if max_side <= 0 or max(w, h) <= max_side:
        return im
    scale = max_side / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return im.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _encode_jpeg_bytes(im: Image.Image, max_side: int, quality: int) -> bytes:
    resized = _resize_max_side(im, max_side)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def collect_dataset_stats(root_dir: Path, labels_dir: Path) -> dict:
    """Thu thập thống kê số lượng ảnh tiền đã/chưa gán nhãn và ảnh nền."""
    money_items = discover_money_images(root_dir / MONEY_DIR_NAME, labels_dir)
    bg_items = discover_background_images(root_dir)
    per_class: dict[str, dict[str, int]] = {c: {"total": 0, "labeled": 0} for c in MONEY_CLASSES}
    labeled_total = 0
    for item in money_items:
        per_class[item.denomination]["total"] += 1
        if load_yolo_labels(item.label_path):
            per_class[item.denomination]["labeled"] += 1
            labeled_total += 1
    return {
        "root_dir": str(root_dir),
        "labels_dir": str(labels_dir),
        "money_total": len(money_items),
        "money_labeled": labeled_total,
        "money_unlabeled": len(money_items) - labeled_total,
        "per_class": per_class,
        "bg_person": len(bg_items["person"]),
        "bg_objects": len(bg_items["objects"]),
    }


def package_dataset_zip(
    root_dir: Path,
    labels_dir: Path,
    zip_out: Path,
    max_side: int = 1280,
    jpeg_quality: int = 92,
) -> dict:
    """Đóng gói toàn bộ ảnh tiền đã gán nhãn và ảnh nền thành file ZIP đường dẫn ASCII cho Colab."""
    money_items = discover_money_images(root_dir / MONEY_DIR_NAME, labels_dir)
    bg_items = discover_background_images(root_dir)

    zip_out.parent.mkdir(parents=True, exist_ok=True)
    per_class_counts: dict[str, int] = {c: 0 for c in MONEY_CLASSES}
    file_mapping: list[dict[str, str]] = []
    labeled_count = 0
    unlabeled_count = 0

    with zipfile.ZipFile(zip_out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "custom_webcam_dataset/classes.json",
            json.dumps({"classes": MONEY_CLASSES}, ensure_ascii=False, indent=2),
        )

        cls_seq: dict[str, int] = {c: 0 for c in MONEY_CLASSES}
        for item in money_items:
            boxes = load_yolo_labels(item.label_path)
            if not boxes:
                unlabeled_count += 1
                continue

            cls_seq[item.denomination] += 1
            stem = f"{item.denomination}_{cls_seq[item.denomination]:04d}"
            img_arc = f"custom_webcam_dataset/labeled_money/images/{stem}.jpg"
            lbl_arc = f"custom_webcam_dataset/labeled_money/labels/{stem}.txt"

            im = load_image_rgb(item.path)
            zf.writestr(img_arc, _encode_jpeg_bytes(im, max_side=max_side, quality=jpeg_quality))
            lbl_txt = "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes) + "\n"
            zf.writestr(lbl_arc, lbl_txt.encode("utf-8"))

            labeled_count += 1
            per_class_counts[item.denomination] += 1
            file_mapping.append({"archive": img_arc, "source": str(item.path), "denomination": item.denomination})

        bg_prefixes = {"person": "person", "objects": "obj"}
        for group_key, prefix in bg_prefixes.items():
            for idx, bg_path in enumerate(bg_items[group_key], start=1):
                arc_name = f"custom_webcam_dataset/backgrounds/{group_key}/{prefix}_{idx:04d}.jpg"
                im = load_image_rgb(bg_path)
                zf.writestr(arc_name, _encode_jpeg_bytes(im, max_side=max_side, quality=jpeg_quality))
                file_mapping.append({"archive": arc_name, "source": str(bg_path), "denomination": "khong_phai_tien"})

        manifest = {
            "labeled_money": labeled_count,
            "unlabeled_money": unlabeled_count,
            "per_class": per_class_counts,
            "bg_person": len(bg_items["person"]),
            "bg_objects": len(bg_items["objects"]),
            "max_side": max_side,
            "files": file_mapping,
        }
        zf.writestr(
            "custom_webcam_dataset/manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )

    return {
        "zip_path": str(zip_out),
        "labeled_money": labeled_count,
        "unlabeled_money": unlabeled_count,
        "per_class": per_class_counts,
        "bg_person": len(bg_items["person"]),
        "bg_objects": len(bg_items["objects"]),
        "max_side": max_side,
    }


def collect_overlap_stats(overlap_dir: Path, labels_dir: Path) -> dict:
    """Thu thập thống kê bộ ảnh chồng/xòe nhiều tờ tiền."""
    items = discover_overlap_images(overlap_dir, labels_dir)
    per_class_boxes: dict[str, int] = {c: 0 for c in MONEY_CLASSES}
    labeled_images = 0
    total_boxes = 0
    for item in items:
        boxes = load_yolo_labels(item.label_path)
        if boxes:
            labeled_images += 1
            total_boxes += len(boxes)
            for cls_id, *_ in boxes:
                if 0 <= cls_id < len(MONEY_CLASSES):
                    per_class_boxes[MONEY_CLASSES[cls_id]] += 1
    return {
        "overlap_dir": str(overlap_dir),
        "labels_dir": str(labels_dir),
        "images_total": len(items),
        "images_labeled": labeled_images,
        "images_unlabeled": len(items) - labeled_images,
        "total_boxes": total_boxes,
        "per_class_boxes": per_class_boxes,
    }


def package_overlap_zip(
    overlap_dir: Path,
    labels_dir: Path,
    zip_out: Path,
    max_side: int = 1280,
    jpeg_quality: int = 92,
) -> dict:
    """Đóng gói ảnh nhiều tờ tiền chồng/xòe đã gán nhãn thành file ZIP đường dẫn ASCII cho Colab."""
    items = discover_overlap_images(overlap_dir, labels_dir)
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    per_class_boxes: dict[str, int] = {c: 0 for c in MONEY_CLASSES}
    file_mapping: list[dict] = []
    labeled_images = 0
    unlabeled_images = 0
    total_boxes = 0

    with zipfile.ZipFile(zip_out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "fan_overlap_dataset/classes.json",
            json.dumps({"classes": MONEY_CLASSES}, ensure_ascii=False, indent=2),
        )
        seq = 0
        for item in items:
            boxes = load_yolo_labels(item.label_path)
            if not boxes:
                unlabeled_images += 1
                continue
            seq += 1
            stem = f"overlap_{seq:04d}"
            img_arc = f"fan_overlap_dataset/overlap_money/images/{stem}.jpg"
            lbl_arc = f"fan_overlap_dataset/overlap_money/labels/{stem}.txt"

            im = load_image_rgb(item.path)
            zf.writestr(img_arc, _encode_jpeg_bytes(im, max_side=max_side, quality=jpeg_quality))
            lbl_txt = "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes) + "\n"
            zf.writestr(lbl_arc, lbl_txt.encode("utf-8"))

            labeled_images += 1
            total_boxes += len(boxes)
            denoms = []
            for cls_id, *_ in boxes:
                if 0 <= cls_id < len(MONEY_CLASSES):
                    cname = MONEY_CLASSES[cls_id]
                    per_class_boxes[cname] += 1
                    denoms.append(cname)
            file_mapping.append({"archive": img_arc, "source": str(item.path), "boxes": len(boxes), "classes": denoms})

        manifest = {
            "labeled_images": labeled_images,
            "unlabeled_images": unlabeled_images,
            "total_boxes": total_boxes,
            "per_class_boxes": per_class_boxes,
            "max_side": max_side,
            "files": file_mapping,
        }
        zf.writestr(
            "fan_overlap_dataset/manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )

    return {
        "zip_path": str(zip_out),
        "labeled_images": labeled_images,
        "unlabeled_images": unlabeled_images,
        "total_boxes": total_boxes,
        "per_class_boxes": per_class_boxes,
        "max_side": max_side,
    }


def _format_vnd(denom: str | int) -> str:
    return f"{int(denom):,}".replace(",", ".") + " đ"


def _short_denom(denom: str) -> str:
    return f"{int(denom) // 1000}k"


class QuickLabelApp:
    """Giao diện Tkinter kéo khung bounding box nhanh cho 9 mệnh giá tiền (đơn tờ & chồng/xòe nhiều tờ)."""

    BG_DARK = "#0f172a"
    BG_PANEL = "#1e293b"
    FG_TEXT = "#f8fafc"
    FG_MUTED = "#94a3b8"
    ACCENT = "#38bdf8"
    BOX_SAVED = "#22c55e"
    BOX_DRAG = "#facc15"
    CROSSHAIR = "#64748b"

    def __init__(
        self,
        root_dir: Path,
        labels_dir: Path,
        zip_out: Path,
        max_side: int,
        overlap_mode: bool = False,
        overlap_dir: Path | None = None,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox
        from PIL import ImageTk

        self._tk = tk
        self._messagebox = messagebox
        self._ImageTk = ImageTk

        self.root_dir = root_dir
        self.labels_dir = labels_dir
        self.zip_out = zip_out
        self.max_side = max_side
        self.overlap_mode = overlap_mode
        self.overlap_dir = overlap_dir or (root_dir / OVERLAP_DIR_NAME)
        self.active_class_id = 5  # mặc định 50.000đ ở chế độ nhiều mệnh giá
        self.class_buttons: dict[int, object] = {}

        if self.overlap_mode:
            self.items = discover_overlap_images(self.overlap_dir, labels_dir)
            if not self.items:
                raise FileNotFoundError(f"Không tìm thấy ảnh nào trong: {self.overlap_dir}")
        else:
            self.items = discover_money_images(root_dir / MONEY_DIR_NAME, labels_dir)
            self.bg_stats = discover_background_images(root_dir)
            if not self.items:
                raise FileNotFoundError(f"Không tìm thấy ảnh mệnh giá nào trong: {root_dir / MONEY_DIR_NAME}")

        self.win = tk.Tk()
        title_suffix = "Chế độ NHIỀU TỜ CHỒNG / XÒE (phím 1-9)" if self.overlap_mode else "Tiền VNĐ (D:\\img)"
        self.win.title(f"Kéo khung nhanh YOLO — {title_suffix}")
        self.win.geometry("1260x860")
        self.win.minsize(980, 680)
        self.win.configure(bg=self.BG_DARK)

        self.index = self._find_first_unlabeled(0)
        self.current_pil: Image.Image | None = None
        self.current_tk = None
        self.current_boxes: list[YoloBox] = []
        self.img_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self.drag_start: tuple[float, float] | None = None
        self.drag_rect_id: int | None = None
        self.resize_job: str | None = None
        self.prompted_complete = False

        self.auto_advance_var = tk.BooleanVar(value=False)

        self._build_ui()
        self._bind_events()
        self._load_current()

    def _find_first_unlabeled(self, start: int = 0) -> int:
        n = len(self.items)
        for offset in range(n):
            i = (start + offset) % n
            if not load_yolo_labels(self.items[i].label_path):
                return i
        return max(0, min(start, n - 1))

    def _build_ui(self) -> None:
        tk = self._tk

        top = tk.Frame(self.win, bg=self.BG_PANEL, padx=14, pady=10)
        top.pack(fill=tk.X)

        self.lbl_denom = tk.Label(
            top, text="", font=("Segoe UI", 15, "bold"), bg="#0284c7", fg="white", padx=12, pady=4
        )
        self.lbl_denom.pack(side=tk.LEFT)

        self.lbl_progress = tk.Label(
            top, text="", font=("Segoe UI", 11, "bold"), bg=self.BG_PANEL, fg=self.FG_TEXT, padx=14
        )
        self.lbl_progress.pack(side=tk.LEFT)

        self.lbl_status = tk.Label(top, text="", font=("Segoe UI", 10, "bold"), bg=self.BG_PANEL, padx=8)
        self.lbl_status.pack(side=tk.LEFT)

        self.lbl_file = tk.Label(
            top, text="", font=("Consolas", 9), bg=self.BG_PANEL, fg=self.FG_MUTED
        )
        self.lbl_file.pack(side=tk.RIGHT)

        if self.overlap_mode:
            palette = tk.Frame(self.win, bg="#111827", padx=12, pady=6)
            palette.pack(fill=tk.X)
            tk.Label(
                palette,
                text="Chọn mệnh giá đang vẽ (phím 1–9):",
                font=("Segoe UI", 10, "bold"),
                bg="#111827",
                fg=self.FG_MUTED,
            ).pack(side=tk.LEFT, padx=(0, 8))
            for idx, denom in enumerate(MONEY_CLASSES):
                btn = tk.Button(
                    palette,
                    text=f"[{idx + 1}] {_short_denom(denom)}",
                    font=("Segoe UI", 10, "bold"),
                    bd=2,
                    relief=tk.FLAT,
                    padx=10,
                    pady=4,
                    cursor="hand2",
                    command=lambda cid=idx: self.select_class(cid),
                )
                btn.pack(side=tk.LEFT, padx=3)
                self.class_buttons[idx] = btn
            self._update_class_buttons()

        self.canvas = tk.Canvas(self.win, bg="#020617", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 4))

        ctrl = tk.Frame(self.win, bg=self.BG_PANEL, padx=14, pady=10)
        ctrl.pack(fill=tk.X)

        btn_cfg = {"font": ("Segoe UI", 10, "bold"), "bd": 0, "padx": 12, "pady": 6, "cursor": "hand2"}
        tk.Button(
            ctrl, text="← Trước (A)", bg="#334155", fg=self.FG_TEXT, command=self.prev_image, **btn_cfg
        ).pack(side=tk.LEFT, padx=(0, 6))
        if self.overlap_mode:
            tk.Button(
                ctrl, text="Hoàn tác 1 khung (Z)", bg="#d97706", fg="white", command=self.undo_last_box, **btn_cfg
            ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            ctrl, text="Xóa hết khung (R)", bg="#dc2626", fg="white", command=self.clear_boxes, **btn_cfg
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            ctrl, text="Lưu & Tiếp (Space)", bg="#16a34a", fg="white", command=self.save_and_next, **btn_cfg
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            ctrl, text="Ảnh chưa gán (N)", bg="#0284c7", fg="white", command=self.jump_unlabeled, **btn_cfg
        ).pack(side=tk.LEFT, padx=6)

        if not self.overlap_mode:
            tk.Checkbutton(
                ctrl,
                text="Tự lưu & chuyển ảnh ngay khi thả chuột (Siêu nhanh)",
                variable=self.auto_advance_var,
                font=("Segoe UI", 10),
                bg=self.BG_PANEL,
                fg="#fde047",
                selectcolor=self.BG_DARK,
                activebackground=self.BG_PANEL,
                activeforeground="#fde047",
            ).pack(side=tk.LEFT, padx=14)

        tk.Button(
            ctrl, text="Đóng gói ZIP cho Colab (P)", bg="#7c3aed", fg="white", command=self.package_zip, **btn_cfg
        ).pack(side=tk.RIGHT)

        hint_text = (
            "Phím 1–9: chọn mệnh giá  |  Kéo chuột trái: THÊM khung tờ tiền  |  "
            "Chuột phải / Z / Backspace: xóa khung vừa vẽ  |  R: xóa hết  |  Space / Enter / D: ảnh tiếp  |  A / ←: lùi  |  P: đóng gói ZIP"
            if self.overlap_mode
            else "Kéo chuột trái: vẽ khung (thay khung cũ)  |  Shift + Kéo: thêm khung thứ 2  |  "
            "Chuột phải / R: xóa khung  |  Space / Enter / D: lưu & tiếp  |  A / ←: lùi  |  N: ảnh chưa gán  |  Esc: thoát"
        )
        hint = tk.Label(
            self.win,
            text=hint_text,
            font=("Segoe UI", 9),
            bg=self.BG_DARK,
            fg=self.FG_MUTED,
            pady=4,
        )
        hint.pack(fill=tk.X)

    def _bind_events(self) -> None:
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", lambda _e: self.canvas.delete("crosshair"))
        if self.overlap_mode:
            self.canvas.bind("<ButtonPress-3>", lambda _e: self.undo_last_box())
            self.win.bind("<z>", lambda _e: self.undo_last_box())
            self.win.bind("<Z>", lambda _e: self.undo_last_box())
            self.win.bind("<BackSpace>", lambda _e: self.undo_last_box())
            for idx in range(len(MONEY_CLASSES)):
                key = str(idx + 1)
                self.win.bind(key, lambda _e, cid=idx: self.select_class(cid))
                self.win.bind(f"<KP_{key}>", lambda _e, cid=idx: self.select_class(cid))
        else:
            self.canvas.bind("<ButtonPress-3>", lambda _e: self.clear_boxes())
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        self.win.bind("<space>", lambda _e: self.save_and_next())
        self.win.bind("<Return>", lambda _e: self.save_and_next())
        self.win.bind("<d>", lambda _e: self.save_and_next())
        self.win.bind("<D>", lambda _e: self.save_and_next())
        self.win.bind("<Right>", lambda _e: self.save_and_next())
        self.win.bind("<a>", lambda _e: self.prev_image())
        self.win.bind("<A>", lambda _e: self.prev_image())
        self.win.bind("<Left>", lambda _e: self.prev_image())
        self.win.bind("<r>", lambda _e: self.clear_boxes())
        self.win.bind("<R>", lambda _e: self.clear_boxes())
        self.win.bind("<Delete>", lambda _e: self.clear_boxes())
        self.win.bind("<n>", lambda _e: self.jump_unlabeled())
        self.win.bind("<N>", lambda _e: self.jump_unlabeled())
        self.win.bind("<p>", lambda _e: self.package_zip())
        self.win.bind("<P>", lambda _e: self.package_zip())
        self.win.bind("<Escape>", lambda _e: self.win.destroy())

    def select_class(self, class_id: int) -> None:
        if 0 <= class_id < len(MONEY_CLASSES):
            self.active_class_id = class_id
            self._update_class_buttons()
            self._refresh_header()

    def _update_class_buttons(self) -> None:
        for idx, btn in self.class_buttons.items():
            color = CLASS_COLORS.get(idx, self.BOX_SAVED)
            if idx == self.active_class_id:
                btn.config(bg=color, fg="#020617", relief=self._tk.SOLID)
            else:
                btn.config(bg="#1f2937", fg=color, relief=self._tk.FLAT)

    def _labeled_count(self) -> int:
        return sum(1 for item in self.items if load_yolo_labels(item.label_path))

    def _refresh_header(self) -> None:
        item = self.items[self.index]
        labeled = self._labeled_count()
        total = len(self.items)
        if self.overlap_mode:
            cur_denom = MONEY_CLASSES[self.active_class_id]
            cur_color = CLASS_COLORS.get(self.active_class_id, "#0284c7")
            self.lbl_denom.config(
                text=f"Đang vẽ [{self.active_class_id + 1}]: {_format_vnd(cur_denom)}",
                bg=cur_color,
                fg="#020617",
            )
            self.lbl_progress.config(text=f"Ảnh {self.index + 1}/{total}  |  Đã gán: {labeled}/{total}")
            if self.current_boxes:
                tags = [_short_denom(MONEY_CLASSES[b[0]]) for b in self.current_boxes if 0 <= b[0] < len(MONEY_CLASSES)]
                total_vnd = sum(int(MONEY_CLASSES[b[0]]) for b in self.current_boxes if 0 <= b[0] < len(MONEY_CLASSES))
                self.lbl_status.config(
                    text=f"{len(self.current_boxes)} tờ: {' + '.join(tags)} = {_format_vnd(total_vnd)} ✓",
                    fg=self.BOX_SAVED,
                )
            else:
                self.lbl_status.config(text="Chưa vẽ khung nào (bấm 1–9 chọn mệnh giá rồi kéo)", fg="#fbbf24")
        else:
            self.lbl_denom.config(text=f"Mệnh giá: {_format_vnd(item.denomination)} (class {item.class_id})")
            self.lbl_progress.config(text=f"Ảnh {self.index + 1}/{total}  |  Đã gán nhãn: {labeled}/{total}")
            if self.current_boxes:
                self.lbl_status.config(text=f"Đã có {len(self.current_boxes)} khung ✓", fg=self.BOX_SAVED)
            else:
                self.lbl_status.config(text="Chưa gán nhãn", fg="#fbbf24")
        self.lbl_file.config(text=item.path.name)

    def _load_current(self) -> None:
        item = self.items[self.index]
        self.current_pil = load_image_rgb(item.path)
        self.current_boxes = load_yolo_labels(item.label_path)
        self._refresh_header()
        self._redraw_canvas()

    def _on_canvas_configure(self, _event) -> None:
        if self.resize_job is not None:
            self.win.after_cancel(self.resize_job)
        self.resize_job = self.win.after(40, self._redraw_canvas)

    def _redraw_canvas(self) -> None:
        self.resize_job = None
        if self.current_pil is None:
            return
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        iw, ih = self.current_pil.size
        scale = min((cw - 16) / iw, (ch - 16) / ih)
        disp_w = max(1, int(round(iw * scale)))
        disp_h = max(1, int(round(ih * scale)))
        x0 = (cw - disp_w) / 2.0
        y0 = (ch - disp_h) / 2.0
        self.img_rect = (x0, y0, float(disp_w), float(disp_h))

        resized = self.current_pil.resize((disp_w, disp_h), Image.Resampling.BILINEAR)
        self.current_tk = self._ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.canvas.create_image(x0, y0, anchor=self._tk.NW, image=self.current_tk)
        self._draw_saved_boxes()

    def _draw_saved_boxes(self) -> None:
        self.canvas.delete("saved_box")
        x0, y0, dw, dh = self.img_rect
        for idx, box in enumerate(self.current_boxes):
            bx1, by1, bx2, by2 = yolo_box_to_canvas(box, x0, y0, dw, dh)
            cls_id = box[0]
            name = _short_denom(MONEY_CLASSES[cls_id]) if (self.overlap_mode and 0 <= cls_id < len(MONEY_CLASSES)) else (
                MONEY_CLASSES[cls_id] if 0 <= cls_id < len(MONEY_CLASSES) else str(cls_id)
            )
            box_color = CLASS_COLORS.get(cls_id, self.BOX_SAVED) if self.overlap_mode else self.BOX_SAVED
            self.canvas.create_rectangle(
                bx1, by1, bx2, by2, outline=box_color, width=3, tags="saved_box"
            )
            tag_text = f" {name} (#{idx + 1}) "
            self.canvas.create_rectangle(
                bx1, max(0, by1 - 22), bx1 + len(tag_text) * 8, by1,
                fill=box_color, outline="", tags="saved_box"
            )
            self.canvas.create_text(
                bx1 + 4, max(2, by1 - 19), anchor=self._tk.NW, text=tag_text,
                fill="#020617", font=("Segoe UI", 9, "bold"), tags="saved_box"
            )

    def _on_mouse_move(self, event) -> None:
        self.canvas.delete("crosshair")
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        self.canvas.create_line(event.x, 0, event.x, ch, fill=self.CROSSHAIR, dash=(3, 4), tags="crosshair")
        self.canvas.create_line(0, event.y, cw, event.y, fill=self.CROSSHAIR, dash=(3, 4), tags="crosshair")

    def _on_mouse_down(self, event) -> None:
        self.drag_start = (float(event.x), float(event.y))
        if self.drag_rect_id is not None:
            self.canvas.delete(self.drag_rect_id)
            self.drag_rect_id = None

    def _on_mouse_drag(self, event) -> None:
        if self.drag_start is None:
            return
        if self.drag_rect_id is not None:
            self.canvas.delete(self.drag_rect_id)
        drag_color = CLASS_COLORS.get(self.active_class_id, self.BOX_DRAG) if self.overlap_mode else self.BOX_DRAG
        self.drag_rect_id = self.canvas.create_rectangle(
            self.drag_start[0], self.drag_start[1], event.x, event.y,
            outline=drag_color, width=2, dash=(6, 4),
        )
        self._on_mouse_move(event)

    def _on_mouse_up(self, event) -> None:
        if self.drag_start is None:
            return
        sx, sy = self.drag_start
        self.drag_start = None
        if self.drag_rect_id is not None:
            self.canvas.delete(self.drag_rect_id)
            self.drag_rect_id = None

        x0, y0, dw, dh = self.img_rect
        item = self.items[self.index]
        target_cls = self.active_class_id if self.overlap_mode else item.class_id
        box = canvas_box_to_yolo(sx, sy, float(event.x), float(event.y), x0, y0, dw, dh, target_cls)
        if box is None:
            return

        append_mode = self.overlap_mode or bool(event.state & 0x0001)
        if append_mode:
            self.current_boxes.append(box)
        else:
            self.current_boxes = [box]

        save_yolo_labels(item.label_path, self.current_boxes)
        self._refresh_header()
        self._draw_saved_boxes()

        if not self.overlap_mode and self.auto_advance_var.get():
            self._advance_after_save()

    def undo_last_box(self) -> None:
        if not self.current_boxes:
            return
        item = self.items[self.index]
        self.current_boxes.pop()
        if self.current_boxes:
            save_yolo_labels(item.label_path, self.current_boxes)
        else:
            clear_label_file(item.label_path)
        self._refresh_header()
        self._draw_saved_boxes()

    def clear_boxes(self) -> None:
        item = self.items[self.index]
        self.current_boxes = []
        clear_label_file(item.label_path)
        self._refresh_header()
        self._draw_saved_boxes()

    def save_and_next(self) -> None:
        item = self.items[self.index]
        if self.current_boxes:
            save_yolo_labels(item.label_path, self.current_boxes)
        self._advance_after_save()

    def _advance_after_save(self) -> None:
        if self._labeled_count() == len(self.items) and not self.prompted_complete:
            self.prompted_complete = True
            if self._messagebox.askyesno(
                "Hoàn tất gán nhãn!",
                f"Bạn đã gán nhãn xong toàn bộ {len(self.items)}/{len(self.items)} ảnh!\n\n"
                "Bạn có muốn đóng gói ngay thành file ZIP cho Google Colab không?",
            ):
                self.package_zip()
                return
        self.index = (self.index + 1) % len(self.items)
        self._load_current()

    def prev_image(self) -> None:
        self.index = (self.index - 1) % len(self.items)
        self._load_current()

    def jump_unlabeled(self) -> None:
        nxt = self._find_first_unlabeled((self.index + 1) % len(self.items))
        self.index = nxt
        self._load_current()

    def package_zip(self) -> None:
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        try:
            if self.overlap_mode:
                summary = package_overlap_zip(
                    self.overlap_dir, self.labels_dir, self.zip_out, max_side=self.max_side
                )
            else:
                summary = package_dataset_zip(
                    self.root_dir, self.labels_dir, self.zip_out, max_side=self.max_side
                )
        except Exception as exc:
            self._messagebox.showerror("Lỗi đóng gói ZIP", str(exc))
            return
        finally:
            self.win.config(cursor="")

        size_mb = self.zip_out.stat().st_size / (1024 * 1024)
        if self.overlap_mode:
            msg = (
                f"Đã xuất file:\n{summary['zip_path']} ({size_mb:.1f} MB)\n\n"
                f"- Ảnh chồng/xòe đã gán nhãn: {summary['labeled_images']}/{summary['labeled_images'] + summary['unlabeled_images']}\n"
                f"- Tổng số khung tờ tiền đã vẽ: {summary['total_boxes']}\n\n"
                "Báo lại Antigravity để tự upload lên Google Drive và chuẩn bị notebook Colab!"
            )
        else:
            msg = (
                f"Đã xuất file:\n{summary['zip_path']} ({size_mb:.1f} MB)\n\n"
                f"- Ảnh tiền đã gán nhãn: {summary['labeled_money']}/{summary['labeled_money'] + summary['unlabeled_money']}\n"
                f"- Ảnh người (nền): {summary['bg_person']}\n"
                f"- Ảnh vật (nền): {summary['bg_objects']}\n\n"
                "Hãy tải file ZIP này lên Google Drive để train trên Colab."
            )
        self._messagebox.showinfo("Đóng gói thành công!", msg)

    def run(self) -> None:
        self.win.mainloop()


def _print_stats(stats: dict) -> None:
    if "overlap_dir" in stats:
        print(f"Thư mục ảnh chồng/xòe: {stats['overlap_dir']}")
        print(f"Thư mục nhãn         : {stats['labels_dir']}")
        print(
            f"Ảnh đã gán nhãn      : {stats['images_labeled']}/{stats['images_total']} "
            f"(còn lại {stats['images_unlabeled']}) | Tổng khung: {stats['total_boxes']}"
        )
        for denom, cnt in stats["per_class_boxes"].items():
            print(f"  - {denom:>6s}: {cnt:3d} khung")
        return

    print(f"Thư mục gốc : {stats['root_dir']}")
    print(f"Thư mục nhãn: {stats['labels_dir']}")
    print(
        f"Ảnh tiền    : {stats['money_labeled']}/{stats['money_total']} đã gán nhãn "
        f"(còn lại {stats['money_unlabeled']})"
    )
    for denom, counts in stats["per_class"].items():
        print(f"  - {denom:>6s}: {counts['labeled']:3d}/{counts['total']:3d}")
    print(f"Ảnh người   : {stats['bg_person']} (tự làm nền khong_phai_tien)")
    print(f"Ảnh vật     : {stats['bg_objects']} (tự làm nền khong_phai_tien)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kéo khung gán nhãn nhanh và đóng gói ZIP dữ liệu D:\\img")
    parser.add_argument("--root", type=Path, default=Path(r"D:\img"), help="Thư mục gốc chứa ảnh (mặc định D:\\img)")
    parser.add_argument("--overlap", action="store_true", help="Chế độ gán nhãn nhiều tờ chồng/xòe (phím 1-9 chọn mệnh giá)")
    parser.add_argument("--overlap-dir", type=Path, default=None, help="Thư mục ảnh chồng/xòe (mặc định <root>\\tiền chồng)")
    parser.add_argument("--labels-dir", type=Path, default=None, help="Thư mục lưu nhãn YOLO (.txt)")
    parser.add_argument("--zip-out", type=Path, default=None, help="Đường dẫn file ZIP đầu ra cho Colab")
    parser.add_argument("--max-side", type=int, default=1280, help="Giới hạn cạnh dài khi nén ZIP (mặc định 1280)")
    parser.add_argument("--stats", action="store_true", help="Chỉ in thống kê dữ liệu, không mở GUI")
    parser.add_argument("--package", action="store_true", help="Đóng gói ZIP ngay từ dòng lệnh, không mở GUI")
    args = parser.parse_args(argv)

    root_dir: Path = args.root
    if args.overlap:
        overlap_dir: Path = args.overlap_dir or (root_dir / OVERLAP_DIR_NAME)
        labels_dir = args.labels_dir or (root_dir / "_yolo_labels_overlap")
        zip_out = args.zip_out or (root_dir / "fan_overlap_dataset.zip")

        if args.stats:
            _print_stats(collect_overlap_stats(overlap_dir, labels_dir))
            return 0
        if args.package:
            summary = package_overlap_zip(overlap_dir, labels_dir, zip_out, max_side=args.max_side)
            size_mb = zip_out.stat().st_size / (1024 * 1024)
            print(json.dumps({**summary, "zip_size_mb": round(size_mb, 2)}, ensure_ascii=False, indent=2))
            return 0

        app = QuickLabelApp(
            root_dir=root_dir,
            labels_dir=labels_dir,
            zip_out=zip_out,
            max_side=args.max_side,
            overlap_mode=True,
            overlap_dir=overlap_dir,
        )
        app.run()
        return 0

    labels_dir = args.labels_dir or (root_dir / "_yolo_labels")
    zip_out = args.zip_out or (root_dir / "custom_webcam_dataset.zip")

    if args.stats:
        _print_stats(collect_dataset_stats(root_dir, labels_dir))
        return 0

    if args.package:
        summary = package_dataset_zip(root_dir, labels_dir, zip_out, max_side=args.max_side)
        size_mb = zip_out.stat().st_size / (1024 * 1024)
        print(json.dumps({**summary, "zip_size_mb": round(size_mb, 2)}, ensure_ascii=False, indent=2))
        return 0

    app = QuickLabelApp(root_dir=root_dir, labels_dir=labels_dir, zip_out=zip_out, max_side=args.max_side)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
