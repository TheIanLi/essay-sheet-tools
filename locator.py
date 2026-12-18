#!/usr/bin/env python3
"""
纯 PyMuPDF + Pillow + NumPy 逐页动态定位模块（无 OpenCV 依赖）。

核心修正：
- 优先直接从 PDF 提取每页底层原始 JPEG（原生 200 DPI）并在原始像素坐标系下直接裁剪 ROI 做动态定位，
  彻底消除局部 get_pixmap 渲染导致的 pix.width / clip.width 缩放取整放大误差。
- 对于未来可能遇到的非单图/旋转 PDF，自动回退到基于固定 Matrix(dpi/72) 与 pix.x / pix.y 的精确偏移渲染。
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pymupdf
from PIL import Image


@dataclass
class LineAnchor:
    y_center: float
    y_top: int
    y_bot: int
    x0: int
    x1: int
    width: int
    density: float
    score: float


@dataclass
class PageClassification:
    original_page: int  # 1-based page number in source PDF
    page_type: str  # "FRONT", "BACK", or "UNKNOWN"
    has_front_underlines: bool
    has_back_underlines: bool
    has_back_qr: bool
    title_band_dark_ratio: float
    omr_grid_dark_ratio: float
    full_w_px: int
    full_h_px: int
    source_mode: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairSpec:
    student: int  # 1-based student index
    pair_order: str  # "12" (FRONT, BACK) or "21" (BACK, FRONT)
    orig_page_1: int  # 1-based original page of first sheet in pair
    orig_page_2: int  # 1-based original page of second sheet in pair
    orig_front_page: int  # 1-based original page classified as FRONT
    orig_back_page: int  # 1-based original page classified as BACK
    front_page_idx: int  # 0-based index in source PDF
    back_page_idx: int  # 0-based index in source PDF

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SideLocalization:
    side: str
    page_num: int
    source_mode: str  # "native_jpeg" or "pixmap_fallback"
    page_w_pt: float
    page_h_pt: float
    full_w_px: int
    full_h_px: int
    roi_offset_px: tuple[int, int]
    top_line: LineAnchor
    bot_line: LineAnchor
    gap_px: float
    gap_frac: float
    colon_right_x: int | None
    qr_left_x: int | None
    qr_safe_right_x: int | None
    # Exact pixel coordinates in native image space (full_w_px x full_h_px)
    crop_or_paste_rect_px: list[int]
    check_rect_px: list[int]
    # Exact normalized [0..1] coordinates relative to native image dimensions
    crop_or_paste_rect_frac: list[float]
    check_rect_frac: list[float]
    # Metrics & warnings
    dark_pixel_count: int
    total_pixel_count: int
    dark_ratio: float
    qr_clearance_px: int | None
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_runs_1d(arr: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Find contiguous True runs in a 1D boolean array after bridging gaps <= max_gap."""
    a = arr.copy()
    if max_gap > 0:
        idx = np.flatnonzero(a)
        if len(idx) > 1:
            diffs = np.diff(idx)
            bridge_starts = np.flatnonzero((diffs > 1) & (diffs <= max_gap + 1))
            for k in bridge_starts:
                a[idx[k] : idx[k + 1]] = True
    padded = np.concatenate(([False], a, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def load_page_native_rgb(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    use_native_jpeg: bool = True,
    fallback_dpi: int = 200,
) -> tuple[Image.Image, str]:
    """
    Extract exact underlying RGB image directly from single-image unrotated pages.
    Falls back to full-page pixmap at fallback_dpi if the page is rotated or multi-object.
    """
    if use_native_jpeg and page.rotation == 0:
        imgs = page.get_images(full=True)
        if len(imgs) == 1:
            xref = imgs[0][0]
            base = doc.extract_image(xref)
            if base and base.get("image"):
                rgb = Image.open(io.BytesIO(base["image"])).convert("RGB")
                return rgb, "native_jpeg"

    mat = pymupdf.Matrix(fallback_dpi / 72.0, fallback_dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
    rgb = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return rgb, "pixmap_fallback"


def crop_gray_window_from_rgb(
    rgb_img: Image.Image,
    window_frac: list[float],
) -> tuple[np.ndarray, int, int, int, int]:
    """Crop the initial search window directly in exact native image pixel coordinates."""
    full_w, full_h = rgb_img.size
    x0 = max(0, int(round(window_frac[0] * full_w)))
    y0 = max(0, int(round(window_frac[1] * full_h)))
    x1 = min(full_w, int(round(window_frac[2] * full_w)))
    y1 = min(full_h, int(round(window_frac[3] * full_h)))
    gray_crop = rgb_img.crop((x0, y0, x1, y1)).convert("L")
    return np.asarray(gray_crop, dtype=np.uint8), x0, y0, full_w, full_h


def pixel_rect_to_pdf_rect(
    rect_px: list[int],
    full_w: int,
    full_h: int,
    page_rect: pymupdf.Rect,
) -> pymupdf.Rect:
    """Convert exact native-image pixel rect [x0, y0, x1, y1] to PDF point Rect."""
    return pymupdf.Rect(
        page_rect.x0 + (rect_px[0] / full_w) * page_rect.width,
        page_rect.y0 + (rect_px[1] / full_h) * page_rect.height,
        page_rect.x0 + (rect_px[2] / full_w) * page_rect.width,
        page_rect.y0 + (rect_px[3] / full_h) * page_rect.height,
    )


def locate_underline_pair(
    gray_roi: np.ndarray,
    full_w: int,
    full_h: int,
    off_x: int,
    off_y: int,
    loc_cfg: dict[str, Any],
) -> tuple[LineAnchor, LineAnchor]:
    """Detect upper (seat-no) and lower (name) printed underlines using pure NumPy."""
    H, W = gray_roi.shape
    gray_thresh = int(loc_cfg["line_gray_threshold"])
    dark = gray_roi < gray_thresh

    min_w = int(round(float(loc_cfg["min_line_width_frac"]) * full_w))
    max_w = int(round(float(loc_cfg["max_line_width_frac"]) * full_w))
    min_gap = int(round(float(loc_cfg["min_line_gap_frac"]) * full_h))
    max_gap = int(round(float(loc_cfg["max_line_gap_frac"]) * full_h))
    max_x_misalign = int(round(float(loc_cfg["max_line_x_misalign_frac"]) * full_w))

    candidates = []
    for y in range(1, H - 1):
        band = dark[y - 1 : y + 2].any(axis=0)
        runs = find_runs_1d(band, max_gap=3)
        best_run = None
        best_score = -1.0
        for s, e in runs:
            length = e - s
            if min_w <= length <= max_w:
                row_dens = float(dark[y, s:e].mean())
                band_dens = float(band[s:e].mean())
                if row_dens >= 0.55:
                    score = length * (0.6 * row_dens + 0.4 * band_dens)
                    if score > best_score:
                        best_score = score
                        best_run = (s, e, row_dens, score)
        if best_run is not None:
            candidates.append((y, *best_run))

    if not candidates:
        raise RuntimeError("No horizontal underline candidates found in search window.")

    clusters: list[dict[str, Any]] = []
    for cand in candidates:
        y = cand[0]
        if clusters and y <= clusters[-1]["y_end"] + 2:
            clusters[-1]["rows"].append(cand)
            clusters[-1]["y_end"] = y
        else:
            clusters.append({"y_start": y, "y_end": y, "rows": [cand]})

    line_objs: list[LineAnchor] = []
    for grp in clusters:
        rows = grp["rows"]
        best = max(rows, key=lambda r: r[4])
        y_b = best[0]
        band_b = dark[max(0, y_b - 1) : min(H, y_b + 2)].any(axis=0)
        raw_runs = find_runs_1d(band_b, max_gap=2)
        ov_run = max(
            raw_runs,
            key=lambda r: max(0, min(r[1], best[2]) - max(r[0], best[1])),
        )
        s_x, e_x = ov_run
        if not (min_w <= (e_x - s_x) <= max_w):
            continue
        # Measure actual underline thickness strictly around peak row y_b (never climb into dense handwriting)
        y_top_ref = y_b
        y_bot_ref = y_b
        max_half_thick = 3
        while y_top_ref > max(0, y_b - max_half_thick) and float(dark[y_top_ref - 1, s_x:e_x].mean()) >= 0.55:
            y_top_ref -= 1
        while y_bot_ref < min(H - 1, y_b + max_half_thick) and float(dark[y_bot_ref + 1, s_x:e_x].mean()) >= 0.55:
            y_bot_ref += 1

        line_objs.append(
            LineAnchor(
                y_center=off_y + 0.5 * (y_top_ref + y_bot_ref),
                y_top=off_y + y_top_ref,
                y_bot=off_y + y_bot_ref,
                x0=off_x + s_x,
                x1=off_x + e_x,
                width=e_x - s_x,
                density=best[3],
                score=best[4],
            )
        )

    best_pair: tuple[LineAnchor, LineAnchor] | None = None
    best_pscore = -1e9
    for i in range(len(line_objs)):
        for j in range(i + 1, len(line_objs)):
            t, b = line_objs[i], line_objs[j]
            gap = b.y_center - t.y_center
            if not (min_gap <= gap <= max_gap):
                continue
            x_diff = abs(t.x0 - b.x0) + abs(t.x1 - b.x1)
            if x_diff > max_x_misalign:
                continue
            pscore = (t.score + b.score) - 0.5 * x_diff
            if pscore > best_pscore:
                best_pscore = pscore
                best_pair = (t, b)

    if best_pair is None:
        raise RuntimeError(
            f"Failed to find valid underline pair (found {len(line_objs)} single lines)."
        )
    return best_pair


def locate_colon_right(
    gray_roi: np.ndarray,
    off_x: int,
    off_y: int,
    top_l: LineAnchor,
    bot_l: LineAnchor,
    gray_thresh: int,
) -> int | None:
    """Locate rightmost dark column of printed '姓名:' colon strictly left of underline start."""
    gap = bot_l.y_center - top_l.y_center
    y0 = max(0, int(round(top_l.y_bot + 0.22 * gap)) - off_y)
    y1 = max(y0 + 1, int(round(bot_l.y_top - 0.08 * gap)) - off_y)
    x_right_lim = max(1, min(top_l.x0, bot_l.x0) - off_x)
    x_left_lim = max(0, x_right_lim - int(round(gap * 0.9)))
    sub = gray_roi[y0:y1, x_left_lim:x_right_lim] < gray_thresh
    if sub.size == 0:
        return None
    col_counts = sub.sum(axis=0)
    dark_cols = np.flatnonzero(col_counts >= 2)
    if len(dark_cols) == 0:
        return None
    return off_x + x_left_lim + int(dark_cols[-1]) + 1


def locate_qr_left(
    gray_roi: np.ndarray,
    off_x: int,
    line_x1: int,
    full_w: int,
    loc_cfg: dict[str, Any],
) -> int | None:
    """Locate left boundary of QR code strictly right of the back underline."""
    gray_thresh = int(loc_cfg["line_gray_threshold"])
    min_col_ratio = float(loc_cfg["qr_min_col_dark_ratio"])
    min_run_w = max(4, int(round(float(loc_cfg["qr_min_run_width_frac"]) * full_w)))

    start_x = max(0, (line_x1 + 5) - off_x)
    if start_x >= gray_roi.shape[1] - min_run_w:
        return None
    sub = gray_roi[:, start_x:] < gray_thresh
    col_dens = sub.mean(axis=0)
    dense = col_dens >= min_col_ratio
    runs = find_runs_1d(dense, max_gap=1)
    valid = [r for r in runs if (r[1] - r[0]) >= min_run_w]
    if not valid:
        return None
    return off_x + start_x + valid[0][0]


def px_rect_to_frac(rect_px: list[int], full_w: int, full_h: int) -> list[float]:
    return [
        round(rect_px[0] / full_w, 6),
        round(rect_px[1] / full_h, 6),
        round(rect_px[2] / full_w, 6),
        round(rect_px[3] / full_h, 6),
    ]


def localize_front_from_rgb(
    rgb_img: Image.Image,
    source_mode: str,
    page: pymupdf.Page,
    page_num: int,
    cfg: dict[str, Any],
) -> SideLocalization:
    loc_cfg = cfg["localization"]
    det_cfg = cfg["detection"]
    gray_thresh = int(det_cfg["gray_threshold"])

    gray_roi, off_x, off_y, full_w, full_h = crop_gray_window_from_rgb(
        rgb_img, cfg["search_windows"]["front_header"]
    )
    top_l, bot_l = locate_underline_pair(gray_roi, full_w, full_h, off_x, off_y, loc_cfg)
    colon_rx = locate_colon_right(
        gray_roi, off_x, off_y, top_l, bot_l, int(loc_cfg["line_gray_threshold"])
    )

    gap = bot_l.y_center - top_l.y_center
    line_w = bot_l.width
    pad = loc_cfg["front_crop_pad"]
    colon_clear = max(1, int(round(float(loc_cfg["colon_min_clearance_frac"]) * full_w)))

    crop_x0 = min(top_l.x0, bot_l.x0)
    if colon_rx is not None:
        crop_x0 = max(crop_x0, colon_rx + colon_clear)

    crop_x1 = max(top_l.x1, bot_l.x1) + int(round(float(pad["right_extra_line_w_frac"]) * line_w))
    crop_x1 = min(crop_x1, off_x + gray_roi.shape[1] - 1)

    crop_y0 = int(round(top_l.y_bot + float(pad["top_gap_frac"]) * gap))
    crop_y1 = int(round(bot_l.y_top - float(pad["bottom_gap_frac"]) * gap))
    crop_rect_px = [crop_x0, crop_y0, crop_x1, crop_y1]

    sub = gray_roi[
        max(0, crop_y0 - off_y) : max(0, crop_y1 - off_y),
        max(0, crop_x0 - off_x) : max(0, crop_x1 - off_x),
    ]
    dark_cnt = int((sub < gray_thresh).sum())
    total_cnt = int(sub.size)
    dark_ratio = (dark_cnt / total_cnt) if total_cnt > 0 else 0.0

    warnings: list[str] = []
    if dark_ratio <= float(det_cfg["front_blank_warn_max_dark_ratio"]):
        warnings.append(f"FRONT_POSSIBLY_BLANK({dark_ratio*100:.2f}%)")
    if colon_rx is None:
        warnings.append("FRONT_COLON_NOT_FOUND")

    # Sanity check: ensure bottom row of crop does not contain printed underline bleed
    if sub.shape[0] >= 2:
        ul_span_w = min(sub.shape[1], max(1, bot_l.x1 - crop_x0))
        bot_row_dens = float((sub[-1, :ul_span_w] < gray_thresh).mean())
        if bot_row_dens >= 0.45:
            warnings.append(f"FRONT_UNDERLINE_BLEED({bot_row_dens*100:.0f}%)")

    # Check if significant ink extends beyond right edge
    right_probe = gray_roi[
        max(0, crop_y0 - off_y) : max(0, crop_y1 - off_y),
        max(0, crop_x1 - off_x) : min(gray_roi.shape[1], crop_x1 - off_x + 15),
    ]
    if right_probe.size > 0 and int((right_probe < gray_thresh).sum()) >= 15:
        warnings.append("FRONT_INK_BEYOND_RIGHT")

    return SideLocalization(
        side="front",
        page_num=page_num,
        source_mode=source_mode,
        page_w_pt=round(page.rect.width, 2),
        page_h_pt=round(page.rect.height, 2),
        full_w_px=full_w,
        full_h_px=full_h,
        roi_offset_px=(off_x, off_y),
        top_line=top_l,
        bot_line=bot_l,
        gap_px=round(gap, 2),
        gap_frac=round(gap / full_h, 6),
        colon_right_x=colon_rx,
        qr_left_x=None,
        qr_safe_right_x=None,
        crop_or_paste_rect_px=crop_rect_px,
        check_rect_px=crop_rect_px,
        crop_or_paste_rect_frac=px_rect_to_frac(crop_rect_px, full_w, full_h),
        check_rect_frac=px_rect_to_frac(crop_rect_px, full_w, full_h),
        dark_pixel_count=dark_cnt,
        total_pixel_count=total_cnt,
        dark_ratio=round(dark_ratio, 6),
        qr_clearance_px=None,
        warnings=warnings,
    )


def localize_back_from_rgb(
    rgb_img: Image.Image,
    source_mode: str,
    page: pymupdf.Page,
    page_num: int,
    cfg: dict[str, Any],
    front_loc: SideLocalization | None = None,
) -> SideLocalization:
    loc_cfg = cfg["localization"]
    det_cfg = cfg["detection"]
    gray_thresh = int(det_cfg["gray_threshold"])

    gray_roi, off_x, off_y, full_w, full_h = crop_gray_window_from_rgb(
        rgb_img, cfg["search_windows"]["back_header"]
    )
    top_l, bot_l = locate_underline_pair(gray_roi, full_w, full_h, off_x, off_y, loc_cfg)
    colon_rx = locate_colon_right(
        gray_roi, off_x, off_y, top_l, bot_l, int(loc_cfg["line_gray_threshold"])
    )
    qr_left_x = locate_qr_left(gray_roi, off_x, max(top_l.x1, bot_l.x1), full_w, loc_cfg)

    gap = bot_l.y_center - top_l.y_center
    line_w = bot_l.width
    colon_clear = max(1, int(round(float(loc_cfg["colon_min_clearance_frac"]) * full_w)))
    qr_margin_px = int(round(float(loc_cfg["qr_safe_margin_frac"]) * full_w))

    warnings: list[str] = []
    if colon_rx is None:
        warnings.append("BACK_COLON_NOT_FOUND")
    if qr_left_x is None:
        warnings.append("BACK_QR_NOT_FOUND")
        qr_safe_right_x = max(top_l.x1, bot_l.x1) + int(round(0.05 * line_w))
    else:
        qr_safe_right_x = qr_left_x - qr_margin_px

    # 1. Strict interior check box
    cpad = loc_cfg["back_check_pad"]
    chk_y0 = int(round(top_l.y_bot + float(cpad["top_gap_frac"]) * gap))
    chk_y1 = int(round(bot_l.y_top - float(cpad["bottom_gap_frac"]) * gap))
    chk_x0 = max(top_l.x0, bot_l.x0) + int(round(float(cpad["left_line_w_frac"]) * line_w))
    chk_x1 = min(top_l.x1, bot_l.x1) - int(round(float(cpad["right_line_w_frac"]) * line_w))
    if colon_rx is not None:
        chk_x0 = max(chk_x0, colon_rx + colon_clear + 2)
    chk_x1 = min(chk_x1, qr_safe_right_x)
    check_rect_px = [chk_x0, chk_y0, chk_x1, chk_y1]

    # 2. Paste box (1:1 aspect match to front crop, hard-clamped inside QR protection boundary)
    ppad = loc_cfg["back_paste_pad"]
    paste_y0 = int(round(top_l.y_bot + float(ppad["top_gap_frac"]) * gap))
    paste_y1 = int(round(bot_l.y_top - float(ppad["bottom_gap_frac"]) * gap))
    paste_x0 = min(top_l.x0, bot_l.x0)
    if colon_rx is not None:
        paste_x0 = max(paste_x0, colon_rx + colon_clear)

    paste_h = max(1, paste_y1 - paste_y0)
    if front_loc is not None:
        fw_box = front_loc.crop_or_paste_rect_px[2] - front_loc.crop_or_paste_rect_px[0]
        fh_box = max(1, front_loc.crop_or_paste_rect_px[3] - front_loc.crop_or_paste_rect_px[1])
        desired_w = int(round(fw_box * (paste_h / fh_box)))
        desired_x1 = paste_x0 + desired_w
    else:
        desired_x1 = max(top_l.x1, bot_l.x1) + int(
            round(float(ppad["right_extra_line_w_frac"]) * line_w)
        )

    paste_x1 = min(desired_x1, qr_safe_right_x)
    if desired_x1 > qr_safe_right_x:
        warnings.append(f"PASTE_CLAMPED_BY_QR({desired_x1}->{qr_safe_right_x})")

    paste_rect_px = [paste_x0, paste_y0, paste_x1, paste_y1]

    sub = gray_roi[
        max(0, chk_y0 - off_y) : max(0, chk_y1 - off_y),
        max(0, chk_x0 - off_x) : max(0, chk_x1 - off_x),
    ]
    dark_cnt = int((sub < gray_thresh).sum())
    total_cnt = int(sub.size)
    dark_ratio = (dark_cnt / total_cnt) if total_cnt > 0 else 0.0

    qr_clearance_px = (qr_left_x - paste_x1) if qr_left_x is not None else None
    if qr_clearance_px is not None and qr_clearance_px < qr_margin_px:
        warnings.append(f"LOW_QR_CLEARANCE({qr_clearance_px}px)")

    return SideLocalization(
        side="back",
        page_num=page_num,
        source_mode=source_mode,
        page_w_pt=round(page.rect.width, 2),
        page_h_pt=round(page.rect.height, 2),
        full_w_px=full_w,
        full_h_px=full_h,
        roi_offset_px=(off_x, off_y),
        top_line=top_l,
        bot_line=bot_l,
        gap_px=round(gap, 2),
        gap_frac=round(gap / full_h, 6),
        colon_right_x=colon_rx,
        qr_left_x=qr_left_x,
        qr_safe_right_x=qr_safe_right_x,
        crop_or_paste_rect_px=paste_rect_px,
        check_rect_px=check_rect_px,
        crop_or_paste_rect_frac=px_rect_to_frac(paste_rect_px, full_w, full_h),
        check_rect_frac=px_rect_to_frac(check_rect_px, full_w, full_h),
        dark_pixel_count=dark_cnt,
        total_pixel_count=total_cnt,
        dark_ratio=round(dark_ratio, 6),
        qr_clearance_px=qr_clearance_px,
        warnings=warnings,
    )


def classify_page_layout(
    rgb_img: Image.Image,
    source_mode: str,
    page_num: int,
    cfg: dict[str, Any],
) -> PageClassification:
    """
    Independently classify a single page as FRONT (首页), BACK (作文页), or UNKNOWN
    using ONLY printed layout features (underline positions, exam title band, OMR grid, QR position).
    Never uses handwritten name presence.
    """
    sw = cfg["search_windows"]
    loc_cfg = cfg["localization"]
    cls_cfg = cfg.get("page_classification", {})

    gray_thresh = int(cls_cfg.get("gray_threshold", 180))
    f_title_min = float(cls_cfg.get("front_title_min_dark_ratio", 0.06))
    b_title_max = float(cls_cfg.get("back_title_max_dark_ratio", 0.03))
    f_omr_min = float(cls_cfg.get("front_omr_min_dark_ratio", 0.14))
    b_omr_max = float(cls_cfg.get("back_omr_max_dark_ratio", 0.12))

    # 1. Check printed exam title band & OMR student-ID grid
    gt, _, _, full_w, full_h = crop_gray_window_from_rgb(
        rgb_img, sw.get("front_title_band", [0.32, 0.055, 0.48, 0.105])
    )
    title_ratio = float((gt < gray_thresh).mean())

    go, _, _, _, _ = crop_gray_window_from_rgb(
        rgb_img, sw.get("front_omr_grid", [0.50, 0.130, 0.80, 0.270])
    )
    omr_ratio = float((go < gray_thresh).mean())

    # 2. Check printed dual underlines in front_header vs back_header
    gf, fx0, fy0, fw, fh = crop_gray_window_from_rgb(rgb_img, sw["front_header"])
    try:
        locate_underline_pair(gf, fw, fh, fx0, fy0, loc_cfg)
        has_f_ul = True
    except RuntimeError:
        has_f_ul = False

    gb, bx0, by0, bw, bh = crop_gray_window_from_rgb(rgb_img, sw["back_header"])
    has_b_ul = False
    has_b_qr = False
    try:
        tb, bb = locate_underline_pair(gb, bw, bh, bx0, by0, loc_cfg)
        has_b_ul = True
        qr_x = locate_qr_left(gb, bx0, max(tb.x1, bb.x1), bw, loc_cfg)
        has_b_qr = qr_x is not None
    except RuntimeError:
        has_b_ul = False
        has_b_qr = False

    # 3. Strict multi-signal decision (zero guessing)
    is_front = (
        has_f_ul
        and (not has_b_ul)
        and (title_ratio >= f_title_min)
        and (omr_ratio >= f_omr_min)
    )
    is_back = (
        has_b_ul
        and (not has_f_ul)
        and has_b_qr
        and (title_ratio <= b_title_max)
        and (omr_ratio <= b_omr_max)
    )

    if is_front and not is_back:
        ptype = "FRONT"
        reason = "OK_FRONT_LAYOUT"
    elif is_back and not is_front:
        ptype = "BACK"
        reason = "OK_BACK_LAYOUT"
    else:
        ptype = "UNKNOWN"
        reason = (
            f"AMBIGUOUS_LAYOUT(f_ul={has_f_ul},b_ul={has_b_ul},b_qr={has_b_qr},"
            f"title={title_ratio*100:.2f}%,omr={omr_ratio*100:.2f}%)"
        )

    return PageClassification(
        original_page=page_num,
        page_type=ptype,
        has_front_underlines=has_f_ul,
        has_back_underlines=has_b_ul,
        has_back_qr=has_b_qr,
        title_band_dark_ratio=round(title_ratio, 6),
        omr_grid_dark_ratio=round(omr_ratio, 6),
        full_w_px=full_w,
        full_h_px=full_h,
        source_mode=source_mode,
        reason=reason,
    )


def validate_and_pair_pages(
    classifications: list[PageClassification],
    cfg: dict[str, Any],
) -> tuple[list[PairSpec], list[dict[str, Any]], dict[str, Any]]:
    """
    Validate page types and group every consecutive 2 pages into candidate student pairs.
    Supports both 12 (FRONT, BACK) and 21 (BACK, FRONT) orders.
    Collects ALL anomalies (odd pages, UNKNOWN, 11/FF, 22/BB, mixed 12/21 order) without guessing.
    """
    total_pages = len(classifications)
    cls_cfg = cfg.get("page_classification", {})
    allow_mixed = bool(cls_cfg.get("allow_mixed_pair_order", False))

    anomalies: list[dict[str, Any]] = []
    type_counts = {"FRONT": 0, "BACK": 0, "UNKNOWN": 0}
    for c in classifications:
        type_counts[c.page_type] = type_counts.get(c.page_type, 0) + 1
        if c.page_type == "UNKNOWN":
            anomalies.append(
                {
                    "code": "UNKNOWN_PAGE_TYPE",
                    "pages": [c.original_page],
                    "detail": c.reason,
                }
            )

    if total_pages == 0:
        anomalies.append({"code": "EMPTY_PDF", "pages": [], "detail": "PDF has 0 pages."})
    elif total_pages % 2 != 0:
        anomalies.append(
            {
                "code": "ODD_TOTAL_PAGES",
                "pages": [total_pages],
                "detail": f"Total page count is odd ({total_pages}); possible missing or extra page.",
            }
        )

    pairs: list[PairSpec] = []
    order_counts = {"12": 0, "21": 0}
    num_full_pairs = total_pages // 2

    for k in range(num_full_pairs):
        c1 = classifications[2 * k]
        c2 = classifications[2 * k + 1]
        p1, p2 = c1.original_page, c2.original_page
        t1, t2 = c1.page_type, c2.page_type

        if t1 == "FRONT" and t2 == "BACK":
            order_counts["12"] += 1
            pairs.append(
                PairSpec(
                    student=k + 1,
                    pair_order="12",
                    orig_page_1=p1,
                    orig_page_2=p2,
                    orig_front_page=p1,
                    orig_back_page=p2,
                    front_page_idx=2 * k,
                    back_page_idx=2 * k + 1,
                )
            )
        elif t1 == "BACK" and t2 == "FRONT":
            order_counts["21"] += 1
            pairs.append(
                PairSpec(
                    student=k + 1,
                    pair_order="21",
                    orig_page_1=p1,
                    orig_page_2=p2,
                    orig_front_page=p2,
                    orig_back_page=p1,
                    front_page_idx=2 * k + 1,
                    back_page_idx=2 * k,
                )
            )
        elif t1 == "FRONT" and t2 == "FRONT":
            anomalies.append(
                {
                    "code": "INVALID_PAIR_FF_11",
                    "student_group": k + 1,
                    "pages": [p1, p2],
                    "detail": f"Candidate group #{k+1} (orig pages P{p1}, P{p2}) is FRONT+FRONT (11).",
                }
            )
        elif t1 == "BACK" and t2 == "BACK":
            anomalies.append(
                {
                    "code": "INVALID_PAIR_BB_22",
                    "student_group": k + 1,
                    "pages": [p1, p2],
                    "detail": f"Candidate group #{k+1} (orig pages P{p1}, P{p2}) is BACK+BACK (22).",
                }
            )
        else:
            anomalies.append(
                {
                    "code": "INVALID_PAIR_UNKNOWN",
                    "student_group": k + 1,
                    "pages": [p1, p2],
                    "detail": f"Candidate group #{k+1} (orig pages P{p1}, P{p2}) contains UNKNOWN ({t1}+{t2}).",
                }
            )

    # Check scan-order consistency across the whole PDF
    if order_counts["12"] > 0 and order_counts["21"] > 0:
        detected_order = "MIXED_12_21"
        if not allow_mixed:
            minority = "21" if order_counts["12"] >= order_counts["21"] else "12"
            flipped_groups = [
                {"student_group": p.student, "pages": [p.orig_page_1, p.orig_page_2], "order": p.pair_order}
                for p in pairs
                if p.pair_order == minority
            ]
            anomalies.append(
                {
                    "code": "MIXED_PAIR_ORDER",
                    "pages": [pg for g in flipped_groups for pg in g["pages"]],
                    "detail": (
                        f"Mixed scan orders within one PDF (12-order={order_counts['12']}, "
                        f"21-order={order_counts['21']}); possible flipped sheet or cross-student shift."
                    ),
                    "minority_groups": flipped_groups,
                }
            )
    elif order_counts["12"] > 0:
        detected_order = "121212"
    elif order_counts["21"] > 0:
        detected_order = "212121"
    else:
        detected_order = "NONE"

    summary = {
        "total_pages": total_pages,
        "type_counts": type_counts,
        "candidate_groups": num_full_pairs,
        "valid_pairs": len(pairs),
        "order_counts": order_counts,
        "detected_scan_order": detected_order,
        "anomaly_count": len(anomalies),
        "is_safe_to_process": len(anomalies) == 0 and len(pairs) == num_full_pairs and total_pages > 0,
    }
    return pairs, anomalies, summary
