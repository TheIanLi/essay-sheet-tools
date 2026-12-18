#!/usr/bin/env python3
"""
双面答题卡背面漏写姓名无损自动补贴脚本（支持逐页版式识别 + 12/21 顺序兼容 + 异常熔断）。

硬性原则：
1. 原 PDF 严格只读，绝不覆盖；所有输出统一写入 --output-dir（默认原 PDF 同级 output/）。
2. 逐页基于印刷版式（姓名栏上下横线位置、试卷标题区、填涂区、二维码位置）独立判定 FRONT(首页) / BACK(作文页) / UNKNOWN，
   绝不依赖是否手写姓名判断正反面。
3. 每两页作为一个候选学生组，兼容 12(首页-作文页) 与 21(作文页-首页) 两种扫描顺序；
   若出现 11、22、UNKNOWN、奇数页、同文件 12/21 混排等异常，立即停止自动处理并报告异常页码，禁止猜测配对。
4. 始终从首页提取姓名，仅补入空白作文页，已写姓名的作文页禁止覆盖。
5. 输出 PDF 统一整理为 121212（首页-作文页）正常顺序（仅组内对齐，绝不整体倒序或跨学生重排），
   保留完整原始页码 -> 输出页码映射报告，保持原生 200 DPI 透明 PNG 无损叠加方案，不重编码原始扫描图。

常用模式：
- 只读检测（不输出修改后 PDF，含版式分布、配对、异常、空白人数、身份核对图）：
    python patch_answer_sheets.py --pdf <path> --output-dir <dir> --inspect-only
- 单份冒烟测试（导出第 N 组学生整理为 12 顺序的 2 页 PDF）：
    python patch_answer_sheets.py --pdf <path> --output-dir <dir> --only-pair 23 --preview-patched
- 全量批处理（输出整理为 121212 顺序的完整 PDF + 映射表 + 双审核拼图 + 身份核对图）：
    python patch_answer_sheets.py --pdf <path> --output-dir <dir> --full
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from locator import (
    PageClassification,
    PairSpec,
    SideLocalization,
    classify_page_layout,
    load_page_native_rgb,
    localize_back_from_rgb,
    localize_front_from_rgb,
    pixel_rect_to_pdf_rect,
    validate_and_pair_pages,
)


def get_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def extract_transparent_name_rgba(
    front_rgb: Image.Image,
    crop_rect_px: list[int],
    render_cfg: dict[str, Any],
) -> tuple[Image.Image, bytes]:
    """
    Crop handwritten name from front RGB image at native resolution and smoothly key out
    paper background into alpha channel (preserving anti-aliased strokes, no gray box).
    """
    crop = front_rgb.crop(tuple(crop_rect_px)).convert("RGB")
    arr = np.asarray(crop, dtype=np.float32)

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    bg_white = float(render_cfg.get("bg_white_threshold", 215))
    ink_black = float(render_cfg.get("ink_black_threshold", 110))
    bg_ref = float(render_cfg.get("bg_reference_level", 248))

    denom = max(1.0, bg_white - ink_black)
    alpha_f = np.clip((bg_white - lum) / denom, 0.0, 1.0)

    safe_a = np.maximum(alpha_f[..., None], 0.28)
    rgb_clean = np.where(
        alpha_f[..., None] > 0.0,
        np.clip((arr - bg_ref * (1.0 - alpha_f[..., None])) / safe_a, 0.0, 255.0),
        0.0,
    )

    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.round(rgb_clean).astype(np.uint8)
    rgba[:, :, 3] = np.round(alpha_f * 255.0).astype(np.uint8)

    rgba_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    rgba_img.save(buf, format="PNG", optimize=True)
    return rgba_img, buf.getvalue()


def simulate_patch_on_back_rgb(
    back_rgb: Image.Image,
    name_rgba: Image.Image,
    paste_rect_px: list[int],
) -> Image.Image:
    """
    Composite transparent name RGBA onto a copy of back_rgb at paste_rect_px
    with keep_proportion=True (matching PyMuPDF page.insert_image behavior).
    """
    out = back_rgb.convert("RGBA")
    px0, py0, px1, py1 = paste_rect_px
    box_w = max(1, px1 - px0)
    box_h = max(1, py1 - py0)

    scale = min(box_w / name_rgba.width, box_h / name_rgba.height)
    new_w = max(1, int(round(name_rgba.width * scale)))
    new_h = max(1, int(round(name_rgba.height * scale)))
    resized = (
        name_rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)
        if (new_w, new_h) != name_rgba.size
        else name_rgba
    )
    dx = px0 + (box_w - new_w) // 2
    dy = py0 + (box_h - new_h) // 2
    out.alpha_composite(resized, dest=(dx, dy))
    return out.convert("RGB")


def crop_back_context(
    back_img: Image.Image,
    back_loc: SideLocalization,
    draw_qr_guide: bool = True,
) -> Image.Image:
    """Crop back header context including seat#, printed '姓名:', underlines, and QR left edge."""
    gap = max(20.0, back_loc.gap_px)
    vx0 = max(0, int(round(back_loc.bot_line.x0 - 1.7 * gap)))
    right_ref = (
        back_loc.qr_left_x
        if back_loc.qr_left_x is not None
        else back_loc.crop_or_paste_rect_px[2]
    )
    vx1 = min(back_img.width, int(round(right_ref + 0.9 * gap)))
    vy0 = max(0, int(round(back_loc.top_line.y_top - 0.80 * gap)))
    vy1 = min(back_img.height, int(round(back_loc.bot_line.y_bot + 0.55 * gap)))

    crop = back_img.crop((vx0, vy0, vx1, vy1)).convert("RGB")
    if draw_qr_guide and back_loc.qr_left_x is not None:
        draw = ImageDraw.Draw(crop)
        qx = back_loc.qr_left_x - vx0
        draw.line([(qx, 0), (qx, crop.height)], fill=(200, 0, 180), width=1)
        if back_loc.qr_safe_right_x is not None:
            sx = back_loc.qr_safe_right_x - vx0
            for yy in range(0, crop.height, 8):
                draw.line(
                    [(sx, yy), (sx, min(crop.height, yy + 4))],
                    fill=(140, 0, 210),
                    width=1,
                )
    return crop


def crop_front_context(
    front_img: Image.Image,
    front_loc: SideLocalization,
    draw_box: bool = True,
) -> Image.Image:
    """Crop front header context including seat#, printed '姓名:', and handwritten name."""
    gap = max(20.0, front_loc.gap_px)
    r = front_loc.crop_or_paste_rect_px
    vx0 = max(0, int(round(front_loc.bot_line.x0 - 1.6 * gap)))
    vx1 = min(front_img.width, int(round(r[2] + 0.35 * gap)))
    vy0 = max(0, int(round(front_loc.top_line.y_top - 0.80 * gap)))
    vy1 = min(front_img.height, int(round(front_loc.bot_line.y_bot + 0.55 * gap)))

    crop = front_img.crop((vx0, vy0, vx1, vy1)).convert("RGB")
    if draw_box:
        draw = ImageDraw.Draw(crop)
        draw.rectangle(
            [r[0] - vx0, r[1] - vy0, r[2] - vx0, r[3] - vy0],
            outline=(220, 30, 30),
            width=1,
        )
    return crop


def build_identity_crosscheck_montage(
    written_items: list[dict[str, Any]],
    out_path: Path,
    title: str,
    cols: int = 2,
) -> None:
    """
    Build [Front Seat#+Name | Back Seat#+Name] side-by-side strip for written-back pairs
    to verify same-student identity and rule out any 1-page global shift across students.
    """
    if not written_items:
        return
    target_h = 112
    panel_w_f = 260
    panel_w_b = 310
    pad = 8
    gap_x = 10
    hdr_h = 28
    sub_h = 16
    tile_w = pad * 2 + panel_w_f + panel_w_b + gap_x
    tile_h = pad + hdr_h + sub_h + target_h + pad

    font_hdr = get_font(12)
    font_sub = get_font(11)

    def fit_panel(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
        s = min(max_w / im.width, max_h / im.height)
        return im.resize(
            (max(1, int(round(im.width * s))), max(1, int(round(im.height * s)))),
            Image.Resampling.LANCZOS,
        )

    tiles = []
    for it in written_items:
        tile = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
        draw = ImageDraw.Draw(tile)
        pair: PairSpec = it["pair"]
        fl: SideLocalization = it["front_loc"]
        bl: SideLocalization = it["back_loc"]

        draw.rectangle([0, 0, tile_w - 1, hdr_h + pad - 2], fill=(228, 242, 255))
        draw.text(
            (pad, 8),
            f"Stu #{pair.student:02d} (Orig Order={pair.pair_order}: Front=P{pair.orig_front_page:02d}, Back=P{pair.orig_back_page:02d}) | BackDark:{bl.dark_ratio*100:.1f}%",
            fill=(20, 20, 20),
            font=font_hdr,
        )

        x1 = pad
        x2 = pad + panel_w_f + gap_x
        y_sub = pad + hdr_h
        y_img = y_sub + sub_h
        draw.text((x1, y_sub), f"Front (Orig P{fl.page_num:02d}) Seat#+Name", fill=(30, 80, 160), font=font_sub)
        draw.text((x2, y_sub), f"Back (Orig P{bl.page_num:02d}) Seat#+Name", fill=(30, 120, 60), font=font_sub)

        tile.paste(fit_panel(it["front_ctx"], panel_w_f, target_h), (x1, y_img))
        tile.paste(fit_panel(it["back_before_ctx"], panel_w_b, target_h), (x2, y_img))
        draw.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=(50, 110, 190), width=2)
        tiles.append(tile)

    rows = math.ceil(len(tiles) / cols)
    margin = 16
    gutter = 10
    banner_h = 52
    W = margin * 2 + cols * tile_w + (cols - 1) * gutter
    H = banner_h + margin + rows * tile_h + (rows - 1) * gutter + margin

    canvas = Image.new("RGB", (W, H), (242, 244, 247))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), title, fill=(20, 20, 20), font=get_font(16))
    draw.text(
        (margin, 32),
        "Verify Front & Back belong to the SAME student (same Seat# & Name) to rule out global 1-page shift / cross-student mismatch.",
        fill=(65, 65, 65),
        font=get_font(12),
    )
    for idx, t in enumerate(tiles):
        r, c = idx // cols, idx % cols
        canvas.paste(t, (margin + c * (tile_w + gutter), banner_h + margin + r * (tile_h + gutter)))
    canvas.save(out_path)


def build_patched_audit_montage(
    items: list[dict[str, Any]],
    out_path: Path,
    title: str,
    cols: int = 2,
) -> None:
    """Build [Front Crop | Back Before | Back After] audit grid."""
    if not items:
        return
    target_h = 112
    panel_w_f = 240
    panel_w_b = 300
    pad = 8
    gap_x = 8
    hdr_h = 28
    sub_h = 16
    tile_w = pad * 2 + panel_w_f + panel_w_b * 2 + gap_x * 2
    tile_h = pad + hdr_h + sub_h + target_h + pad

    font_hdr = get_font(12)
    font_sub = get_font(11)

    def fit_panel(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
        s = min(max_w / im.width, max_h / im.height)
        return im.resize(
            (max(1, int(round(im.width * s))), max(1, int(round(im.height * s)))),
            Image.Resampling.LANCZOS,
        )

    tiles = []
    for it in items:
        tile = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
        draw = ImageDraw.Draw(tile)
        pair: PairSpec = it["pair"]
        f_loc: SideLocalization = it["front_loc"]
        b_loc: SideLocalization = it["back_loc"]
        reason = it["decision_reason"]

        hdr_bg = (255, 236, 236) if "FORCE" not in reason else (255, 238, 195)
        draw.rectangle([0, 0, tile_w - 1, hdr_h + pad - 2], fill=hdr_bg)
        qr_txt = f"QR-clr:{b_loc.qr_clearance_px}px" if b_loc.qr_clearance_px is not None else "QR:N/A"
        warn_txt = (
            f" WARN:{','.join(f_loc.warnings + b_loc.warnings)}"
            if (f_loc.warnings or b_loc.warnings)
            else ""
        )
        draw.text(
            (pad, 8),
            f"#{pair.student:02d} (Orig {pair.pair_order}: F=P{pair.orig_front_page:02d}/B=P{pair.orig_back_page:02d}) {reason} | Back:{b_loc.dark_ratio*100:.2f}% ({b_loc.dark_pixel_count}px) {qr_txt}{warn_txt}",
            fill=(20, 20, 20),
            font=font_hdr,
        )

        x1 = pad
        x2 = x1 + panel_w_f + gap_x
        x3 = x2 + panel_w_b + gap_x
        y_sub = pad + hdr_h
        y_img = y_sub + sub_h

        draw.text((x1, y_sub), f"1. Front Crop (Orig P{f_loc.page_num:02d})", fill=(160, 20, 20), font=font_sub)
        draw.text((x2, y_sub), f"2. Back Before (Orig P{b_loc.page_num:02d})", fill=(70, 70, 70), font=font_sub)
        draw.text((x3, y_sub), "3. Back After (200DPI Overlay)", fill=(20, 90, 200), font=font_sub)

        tile.paste(fit_panel(it["front_ctx"], panel_w_f, target_h), (x1, y_img))
        tile.paste(fit_panel(it["back_before_ctx"], panel_w_b, target_h), (x2, y_img))
        tile.paste(fit_panel(it["back_after_ctx"], panel_w_b, target_h), (x3, y_img))
        draw.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=(190, 60, 60), width=2)
        tiles.append(tile)

    rows = math.ceil(len(tiles) / cols)
    margin = 16
    gutter = 10
    banner_h = 52
    W = margin * 2 + cols * tile_w + (cols - 1) * gutter
    H = banner_h + margin + rows * tile_h + (rows - 1) * gutter + margin

    canvas = Image.new("RGB", (W, H), (242, 244, 247))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), title, fill=(20, 20, 20), font=get_font(16))
    draw.text(
        (margin, 32),
        "Panels: [Front Source Crop] | [Back Before] | [Back After Patch]   |   Magenta=QR left edge, Purple dashed=QR safe boundary",
        fill=(65, 65, 65),
        font=get_font(12),
    )

    for idx, t in enumerate(tiles):
        r, c = idx // cols, idx % cols
        canvas.paste(t, (margin + c * (tile_w + gutter), banner_h + margin + r * (tile_h + gutter)))
    canvas.save(out_path)


def build_skipped_audit_montage(
    items: list[dict[str, Any]],
    out_path: Path,
    title: str,
    cols: int = 3,
) -> None:
    """Build [Back Original Name Area] audit grid for skipped students."""
    if not items:
        return
    target_h = 112
    panel_w = 340
    pad = 8
    hdr_h = 28
    tile_w = pad * 2 + panel_w
    tile_h = pad + hdr_h + target_h + pad

    font_hdr = get_font(12)

    def fit_panel(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
        s = min(max_w / im.width, max_h / im.height)
        return im.resize(
            (max(1, int(round(im.width * s))), max(1, int(round(im.height * s)))),
            Image.Resampling.LANCZOS,
        )

    tiles = []
    for it in items:
        tile = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
        draw = ImageDraw.Draw(tile)
        pair: PairSpec = it["pair"]
        b_loc: SideLocalization = it["back_loc"]
        reason = it["decision_reason"]

        draw.rectangle([0, 0, tile_w - 1, hdr_h + pad - 2], fill=(232, 248, 235))
        draw.text(
            (pad, 8),
            f"#{pair.student:02d} (Orig B=P{b_loc.page_num:02d}) {reason} | Back:{b_loc.dark_ratio*100:.2f}% ({b_loc.dark_pixel_count}px)",
            fill=(20, 20, 20),
            font=font_hdr,
        )
        tile.paste(fit_panel(it["back_before_ctx"], panel_w, target_h), (pad, pad + hdr_h))
        draw.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=(40, 150, 60), width=2)
        tiles.append(tile)

    rows = math.ceil(len(tiles) / cols)
    margin = 16
    gutter = 10
    banner_h = 46
    W = margin * 2 + cols * tile_w + (cols - 1) * gutter
    H = banner_h + margin + rows * tile_h + (rows - 1) * gutter + margin

    canvas = Image.new("RGB", (W, H), (242, 244, 247))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 12), title, fill=(20, 20, 20), font=get_font(16))

    for idx, t in enumerate(tiles):
        r, c = idx // cols, idx % cols
        canvas.paste(t, (margin + c * (tile_w + gutter), banner_h + margin + r * (tile_h + gutter)))
    canvas.save(out_path)


def write_page_mapping_csv(page_mapping: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "output_file",
        "output_page_in_file",
        "output_page",
        "original_page",
        "student",
        "page_type",
        "pair_original_order",
        "patched",
        "encoding_action",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in page_mapping:
            writer.writerow(row)


def verify_smoke_pdf(
    smoke_pdf_path: Path,
    back_loc: SideLocalization,
    out_verify_png: Path,
) -> dict[str, Any]:
    vdoc = pymupdf.open(smoke_pdf_path)
    assert len(vdoc) == 2, f"Expected 2 pages in smoke PDF, got {len(vdoc)}"
    p_front, p_back = vdoc[0], vdoc[1]

    f_imgs = p_front.get_images(full=True)
    b_imgs = p_back.get_images(full=True)

    pw, ph = p_back.rect.width, p_back.rect.height
    gap_frac = back_loc.gap_px / back_loc.full_h_px
    vx0 = max(
        0.0,
        back_loc.bot_line.x0 / back_loc.full_w_px - 1.7 * (back_loc.gap_px / back_loc.full_w_px),
    )
    right_ref = (back_loc.qr_left_x or back_loc.crop_or_paste_rect_px[2]) / back_loc.full_w_px
    vx1 = min(1.0, right_ref + 1.1 * (back_loc.gap_px / back_loc.full_w_px))
    vy0 = max(0.0, back_loc.top_line.y_top / back_loc.full_h_px - 0.6 * gap_frac)
    vy1 = min(1.0, back_loc.bot_line.y_bot / back_loc.full_h_px + 0.6 * gap_frac)

    clip = pymupdf.Rect(vx0 * pw, vy0 * ph, vx1 * pw, vy1 * ph)
    pix = p_back.get_pixmap(dpi=200, clip=clip)
    im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    im.save(out_verify_png)
    vdoc.close()

    return {
        "smoke_pdf": str(smoke_pdf_path),
        "smoke_pdf_size_kb": round(smoke_pdf_path.stat().st_size / 1024.0, 2),
        "front_image_objects": len(f_imgs),
        "back_image_objects": len(b_imgs),
        "back_rendered_verify_png": str(out_verify_png),
    }


def encode_baseline_jpeg(rgb_img: Image.Image, quality: int = 85) -> bytes:
    """
    Encode RGB image as standard Baseline (non-progressive, SOF0) JPEG (4:2:0).
    Strictly preserves original pixel dimensions (no downsampling).
    """
    buf = io.BytesIO()
    rgb_img.convert("RGB").save(
        buf,
        format="JPEG",
        quality=quality,
        progressive=False,
        optimize=True,
        subsampling="4:2:0",
    )
    return buf.getvalue()


def append_compat_jpeg_page(
    out_doc: pymupdf.Document,
    orig_page_rect: pymupdf.Rect,
    rgb_img: Image.Image,
    quality: int = 85,
) -> None:
    """Create a page with exact original PDF dimensions and embed a single baseline JPEG (DCTDecode)."""
    jpg_bytes = encode_baseline_jpeg(rgb_img, quality=quality)
    page = out_doc.new_page(width=orig_page_rect.width, height=orig_page_rect.height)
    page.insert_image(page.rect, stream=jpg_bytes)


def main():
    parser = argparse.ArgumentParser(
        description="Lossless answer-sheet back-side name patcher (12/21 order aware)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().with_name("config.json")
    )
    parser.add_argument("--pdf", type=Path, required=True, help="Source PDF path (read-only)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: <pdf_dir>/output)",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Read-only inspection: classify pages, validate pairing & anomalies, detect blanks, export identity cross-check (NO PDF written)",
    )
    parser.add_argument(
        "--only-pair",
        type=int,
        default=None,
        help="Export 2-page smoke-test PDF (normalized to 12 order) for student pair N (1-based)",
    )
    parser.add_argument(
        "--preview-patched",
        action="store_true",
        help="Generate simulated before/after preview montage for all blank-back students (without writing full PDF)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full batch processing: output normalized 121212 patched PDF + page mapping + audit montages",
    )
    parser.add_argument(
        "--compat-jpeg",
        action="store_true",
        help="Flatten patched name into back RGB pixels and re-encode EVERY page as a single native-200DPI Baseline JPEG (DCTDecode, non-progressive)",
    )
    parser.add_argument(
        "--selective-jpeg",
        action="store_true",
        help="Preserve ALL fronts and skipped backs with byte-identical original JPEG streams; ONLY re-encode patched backs as flattened native-200DPI Baseline JPEG (DCTDecode, non-progressive)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="Baseline JPEG quality for --compat-jpeg / --selective-jpeg mode (default: 85)",
    )
    parser.add_argument(
        "--split-students",
        type=str,
        default="",
        help="Optional comma-separated student counts per split output PDF (e.g. '20,19'), keeping complete student pairs intact",
    )
    parser.add_argument(
        "--split-prefix",
        type=str,
        default="",
        help="Filename prefix for split output PDFs (e.g. '示例班' -> 示例班_上.pdf, 示例班_下.pdf)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=45_000_000,
        help="Target maximum output PDF size in bytes per file (default: 45000000); report/auto-split without downsampling",
    )
    args = parser.parse_args()

    if not args.inspect_only and args.only_pair is None and not args.preview_patched and not args.full:
        parser.error("Specify at least one action: --inspect-only, --only-pair N, --preview-patched, or --full")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    pdf_path = args.pdf.resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"Source PDF not found: {pdf_path}")

    out_dir = (args.output_dir if args.output_dir else (pdf_path.parent / "output")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    render_cfg = cfg["rendering"]
    use_native_jpeg = bool(render_cfg.get("use_native_jpeg", True))
    fallback_dpi = int(render_cfg.get("fallback_dpi", 200))
    blank_thresh = float(cfg["detection"]["back_blank_max_dark_ratio"])
    force_patch = set(int(x) for x in cfg.get("overrides", {}).get("force_patch_pairs", []))
    force_skip = set(int(x) for x in cfg.get("overrides", {}).get("force_skip_pairs", []))

    src_doc = pymupdf.open(pdf_path)
    total_pages = len(src_doc)

    # =========================================================================
    # Phase 1: Independent per-page printed-layout classification (ZERO guessing)
    # =========================================================================
    page_images: list[tuple[Image.Image, str]] = []
    classifications: list[PageClassification] = []

    for i in range(total_pages):
        page = src_doc[i]
        rgb, mode = load_page_native_rgb(
            src_doc, page, use_native_jpeg=use_native_jpeg, fallback_dpi=fallback_dpi
        )
        cls = classify_page_layout(rgb, mode, i + 1, cfg)
        page_images.append((rgb, mode))
        classifications.append(cls)

    pairs, anomalies, pairing_summary = validate_and_pair_pages(classifications, cfg)

    print("=" * 94)
    print(
        f"PDF: {pdf_path.name} | Total Pages: {total_pages} | "
        f"Types: FRONT={pairing_summary['type_counts']['FRONT']}, "
        f"BACK={pairing_summary['type_counts']['BACK']}, "
        f"UNKNOWN={pairing_summary['type_counts']['UNKNOWN']}"
    )
    print(
        f"Detected Scan Order: {pairing_summary['detected_scan_order']} | "
        f"Order Counts: 12={pairing_summary['order_counts']['12']}, 21={pairing_summary['order_counts']['21']} | "
        f"Valid Pairs: {pairing_summary['valid_pairs']}/{pairing_summary['candidate_groups']} | "
        f"Anomalies: {pairing_summary['anomaly_count']}"
    )
    print("=" * 94)

    # =========================================================================
    # Hard-stop safety gate on ANY structural / pairing anomaly
    # =========================================================================
    if not pairing_summary["is_safe_to_process"]:
        print("\n[HARD STOP] Structural or pairing anomaly detected! Automatic processing aborted.")
        for anom in anomalies:
            print(f"  - [{anom['code']}] pages={anom.get('pages', [])} | {anom['detail']}")

        stop_report = {
            "source_pdf": str(pdf_path),
            "status": "ABORTED_ANOMALY",
            "pairing_summary": pairing_summary,
            "anomalies": anomalies,
            "page_classifications": [c.to_dict() for c in classifications],
        }
        stop_report_path = out_dir / "anomaly_stop_report.json"
        stop_report_path.write_text(json.dumps(stop_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved anomaly stop report: {stop_report_path}")
        src_doc.close()
        sys.exit(2)

    # =========================================================================
    # Phase 2: Dynamic localization on validated pairs (always FRONT -> BACK)
    # =========================================================================
    num_students = len(pairs)
    pair_results: list[dict[str, Any]] = []
    page_mapping: list[dict[str, Any]] = []

    for pair in pairs:
        f_idx = pair.front_page_idx
        b_idx = pair.back_page_idx
        f_rgb, f_mode = page_images[f_idx]
        b_rgb, b_mode = page_images[b_idx]
        p_front = src_doc[f_idx]
        p_back = src_doc[b_idx]

        f_loc = localize_front_from_rgb(f_rgb, f_mode, p_front, pair.orig_front_page, cfg)
        b_loc = localize_back_from_rgb(b_rgb, b_mode, p_back, pair.orig_back_page, cfg, front_loc=f_loc)

        stu = pair.student
        if stu in force_patch and stu in force_skip:
            raise ValueError(f"Student {stu} is in both force_patch_pairs and force_skip_pairs")
        if stu in force_patch:
            should_patch = True
            reason = "FORCE_PATCH"
        elif stu in force_skip:
            should_patch = False
            reason = "FORCE_SKIP"
        elif b_loc.dark_ratio <= blank_thresh:
            should_patch = True
            reason = "AUTO_BLANK"
        else:
            should_patch = False
            reason = "AUTO_WRITTEN"

        out_front_page = (stu - 1) * 2 + 1
        out_back_page = (stu - 1) * 2 + 2
        page_mapping.append(
            {
                "output_page": out_front_page,
                "original_page": pair.orig_front_page,
                "student": stu,
                "page_type": "FRONT",
                "pair_original_order": pair.pair_order,
                "patched": False,
            }
        )
        page_mapping.append(
            {
                "output_page": out_back_page,
                "original_page": pair.orig_back_page,
                "student": stu,
                "page_type": "BACK",
                "pair_original_order": pair.pair_order,
                "patched": should_patch,
            }
        )

        pair_results.append(
            {
                "student": stu,
                "pair": pair,
                "front_loc": f_loc,
                "back_loc": b_loc,
                "should_patch": should_patch,
                "decision_reason": reason,
                "front_rgb": f_rgb,
                "back_rgb": b_rgb,
            }
        )

    # Print sorted dark-pixel distribution & warnings
    print(
        f"{'Stu':>3} | {'Ord':>3} | {'Orig F/B':>9} | {'BackSize':>9} | {'BackDark':>9} | {'DarkPx':>6} | "
        f"{'FrontDark':>9} | {'QR-clr':>6} | {'Decision':<12} | Warnings"
    )
    print("-" * 104)
    for item in sorted(pair_results, key=lambda x: x["back_loc"].dark_ratio):
        pair: PairSpec = item["pair"]
        fl: SideLocalization = item["front_loc"]
        bl: SideLocalization = item["back_loc"]
        warns = ",".join(fl.warnings + bl.warnings) or "-"
        qr_s = f"{bl.qr_clearance_px}px" if bl.qr_clearance_px is not None else "N/A"
        print(
            f"{pair.student:3d} | {pair.pair_order:>3} | P{pair.orig_front_page:02d}/P{pair.orig_back_page:02d}  | "
            f"{bl.full_w_px}x{bl.full_h_px} | {bl.dark_ratio*100:8.3f}% | {bl.dark_pixel_count:6d} | "
            f"{fl.dark_ratio*100:8.2f}% | {qr_s:>6} | {item['decision_reason']:<12} | {warns}"
        )
    print("=" * 104)

    patched_list = [x["student"] for x in pair_results if x["should_patch"]]
    skipped_list = [x["student"] for x in pair_results if not x["should_patch"]]
    front_blank_warns = [
        x["student"]
        for x in pair_results
        if any("FRONT_POSSIBLY_BLANK" in w for w in x["front_loc"].warnings)
    ]
    print(f"Blank Back -> To PATCH ({len(patched_list)}): {patched_list}")
    print(f"Written Back -> To SKIP ({len(skipped_list)}): {skipped_list}")
    if front_blank_warns:
        print(f"[WARN] Front possibly blank students: {front_blank_warns}")

    identity_check_note = (
        "Printed 1D barcodes and top-right QR codes on this answer-sheet template are page-template codes "
        "(identical across all students on the same side), not per-student unique IDs. "
        "For written-back students, verify same-student Seat# and Name alignment in identity_cross_check_written.png "
        "to rule out any global 1-page shift."
    )

    # Always prepare identity cross-check montage for written-back students
    written_check_items = [
        {
            "pair": x["pair"],
            "front_loc": x["front_loc"],
            "back_loc": x["back_loc"],
            "front_ctx": crop_front_context(x["front_rgb"], x["front_loc"], draw_box=False),
            "back_before_ctx": crop_back_context(x["back_rgb"], x["back_loc"], draw_qr_guide=False),
        }
        for x in pair_results
        if not x["should_patch"]
    ]
    identity_png_path = out_dir / "identity_cross_check_written.png"
    build_identity_crosscheck_montage(
        written_check_items,
        identity_png_path,
        title=f"Identity Cross-Check ({len(written_check_items)} Written-Back Pairs | Scan Order: {pairing_summary['detected_scan_order']})",
        cols=2,
    )
    print(f"\n[IDENTITY CHECK] Saved written-pair Front vs Back comparison: {identity_png_path}")

    # Save standalone page mapping CSV
    mapping_csv_path = out_dir / "page_mapping.csv"
    write_page_mapping_csv(page_mapping, mapping_csv_path)

    # =========================================================================
    # Mode A: Read-only inspection (--inspect-only)
    # =========================================================================
    if args.inspect_only and args.only_pair is None and not args.preview_patched and not args.full:
        inspect_report = {
            "source_pdf": str(pdf_path),
            "status": "INSPECT_OK",
            "pairing_summary": pairing_summary,
            "anomalies": anomalies,
            "identity_check_note": identity_check_note,
            "identity_crosscheck_image": str(identity_png_path),
            "page_mapping_csv": str(mapping_csv_path),
            "blank_threshold_ratio": blank_thresh,
            "detected_blank_count": len(patched_list),
            "detected_blank_students": patched_list,
            "detected_written_count": len(skipped_list),
            "detected_written_students": skipped_list,
            "front_blank_warnings": front_blank_warns,
            "page_classifications": [c.to_dict() for c in classifications],
            "page_mapping": page_mapping,
            "students": [
                {
                    "student": x["student"],
                    "pair": x["pair"].to_dict(),
                    "should_patch": x["should_patch"],
                    "decision_reason": x["decision_reason"],
                    "front": x["front_loc"].to_dict(),
                    "back": x["back_loc"].to_dict(),
                }
                for x in pair_results
            ],
        }
        rep_path = out_dir / "inspect_report.json"
        rep_path.write_text(json.dumps(inspect_report, ensure_ascii=False, indent=2), encoding="utf-8")
        src_doc.close()
        print(f"[INSPECT ONLY] Saved read-only inspection report: {rep_path}")
        print(f"[INSPECT ONLY] Saved proposed 121212 page mapping CSV: {mapping_csv_path}")
        return

    # =========================================================================
    # Mode B: Smoke-test 2-page PDF (--only-pair N, always output as 12 order)
    # =========================================================================
    smoke_info = None
    if args.only_pair is not None:
        n = args.only_pair
        if not (1 <= n <= num_students):
            raise ValueError(f"--only-pair {n} out of range 1..{num_students}")
        item = pair_results[n - 1]
        pair: PairSpec = item["pair"]
        fl: SideLocalization = item["front_loc"]
        bl: SideLocalization = item["back_loc"]

        smoke_doc = pymupdf.open()
        if args.compat_jpeg:
            orig_front_rect = src_doc[pair.front_page_idx].rect
            orig_back_rect = src_doc[pair.back_page_idx].rect
            append_compat_jpeg_page(smoke_doc, orig_front_rect, item["front_rgb"], quality=args.jpeg_quality)
            if item["should_patch"]:
                name_rgba, _ = extract_transparent_name_rgba(
                    item["front_rgb"], fl.crop_or_paste_rect_px, render_cfg
                )
                back_final_rgb = simulate_patch_on_back_rgb(
                    item["back_rgb"], name_rgba, bl.crop_or_paste_rect_px
                )
            else:
                back_final_rgb = item["back_rgb"]
                print(f"[SMOKE TEST] Notice: Student #{n} back is WRITTEN ({item['decision_reason']}); kept untouched without overwriting.")
            append_compat_jpeg_page(smoke_doc, orig_back_rect, back_final_rgb, quality=args.jpeg_quality)
            smoke_pdf_path = out_dir / f"smoke_test_pair_{n:02d}_compat_q{args.jpeg_quality}.pdf"
        else:
            # Always insert FRONT first (output page 1), BACK second (output page 2)
            smoke_doc.insert_pdf(src_doc, from_page=pair.front_page_idx, to_page=pair.front_page_idx)
            smoke_doc.insert_pdf(src_doc, from_page=pair.back_page_idx, to_page=pair.back_page_idx)

            if item["should_patch"]:
                _, name_png_bytes = extract_transparent_name_rgba(
                    item["front_rgb"], fl.crop_or_paste_rect_px, render_cfg
                )
                smoke_back_page = smoke_doc[1]
                paste_rect_pdf = pixel_rect_to_pdf_rect(
                    bl.crop_or_paste_rect_px, bl.full_w_px, bl.full_h_px, smoke_back_page.rect
                )
                smoke_back_page.insert_image(
                    paste_rect_pdf,
                    stream=name_png_bytes,
                    keep_proportion=True,
                    overlay=True,
                )
            else:
                print(f"[SMOKE TEST] Notice: Student #{n} back is WRITTEN ({item['decision_reason']}); kept untouched without overwriting.")
            smoke_pdf_path = out_dir / f"smoke_test_pair_{n:02d}.pdf"

        assert smoke_pdf_path != pdf_path, "Refusing to overwrite source PDF"
        smoke_doc.save(smoke_pdf_path, garbage=3, deflate=True)
        smoke_doc.close()

        smoke_verify_png = out_dir / f"{smoke_pdf_path.stem}_back_rendered.png"
        smoke_info = verify_smoke_pdf(smoke_pdf_path, bl, smoke_verify_png)
        smoke_info["mode"] = f"compat_jpeg_q{args.jpeg_quality}" if args.compat_jpeg else "lossless_png_overlay"
        smoke_info["pair_original_order"] = pair.pair_order
        smoke_info["output_page_1_orig"] = pair.orig_front_page
        smoke_info["output_page_2_orig"] = pair.orig_back_page
        smoke_info["patched"] = item["should_patch"]
        print(f"\n[SMOKE TEST] Exported 2-page (12-order) PDF: {smoke_pdf_path} ({smoke_info['smoke_pdf_size_kb']} KB)")

    # =========================================================================
    # Mode C: Simulated before/after preview montage (--preview-patched)
    # =========================================================================
    preview_path = None
    if args.preview_patched:
        preview_items = []
        for item in pair_results:
            if not item["should_patch"]:
                continue
            fl: SideLocalization = item["front_loc"]
            bl: SideLocalization = item["back_loc"]
            name_rgba, _ = extract_transparent_name_rgba(
                item["front_rgb"], fl.crop_or_paste_rect_px, render_cfg
            )
            back_after_rgb = simulate_patch_on_back_rgb(
                item["back_rgb"], name_rgba, bl.crop_or_paste_rect_px
            )
            preview_items.append(
                {
                    "pair": item["pair"],
                    "front_loc": fl,
                    "back_loc": bl,
                    "decision_reason": item["decision_reason"],
                    "front_ctx": crop_front_context(item["front_rgb"], fl, draw_box=True),
                    "back_before_ctx": crop_back_context(item["back_rgb"], bl, draw_qr_guide=True),
                    "back_after_ctx": crop_back_context(back_after_rgb, bl, draw_qr_guide=True),
                }
            )
        preview_path = out_dir / f"preview_{len(preview_items)}_patched.png"
        build_patched_audit_montage(
            preview_items,
            preview_path,
            title=f"Simulated Native 200 DPI Patch Preview - {len(preview_items)} Blank-Back Students (Scan Order: {pairing_summary['detected_scan_order']})",
            cols=2,
        )
        print(f"\n[PREVIEW] Saved {len(preview_items)}-student simulated patch montage: {preview_path}")

    # =========================================================================
    # Mode D: Full batch processing (--full), ALWAYS normalized to 121212 order
    # =========================================================================
    full_pdf_path = None
    output_pdf_files: list[dict[str, Any]] = []
    audit_patched_path = None
    audit_skipped_path = None
    if args.full:
        if args.compat_jpeg and args.selective_jpeg:
            raise ValueError("Cannot combine --compat-jpeg and --selective-jpeg")

        patched_audit_items = []
        skipped_audit_items = []

        # Precompute patched back RGB / PNG once per patched student
        for item in pair_results:
            pair: PairSpec = item["pair"]
            fl: SideLocalization = item["front_loc"]
            bl: SideLocalization = item["back_loc"]
            if item["should_patch"]:
                name_rgba, name_png_bytes = extract_transparent_name_rgba(
                    item["front_rgb"], fl.crop_or_paste_rect_px, render_cfg
                )
                back_after_rgb = simulate_patch_on_back_rgb(
                    item["back_rgb"], name_rgba, bl.crop_or_paste_rect_px
                )
                item["name_png_bytes"] = name_png_bytes
                item["back_after_rgb"] = back_after_rgb
                patched_audit_items.append(
                    {
                        "pair": pair,
                        "front_loc": fl,
                        "back_loc": bl,
                        "decision_reason": item["decision_reason"],
                        "front_ctx": crop_front_context(item["front_rgb"], fl, draw_box=True),
                        "back_before_ctx": crop_back_context(item["back_rgb"], bl, draw_qr_guide=True),
                        "back_after_ctx": crop_back_context(back_after_rgb, bl, draw_qr_guide=True),
                    }
                )
            else:
                skipped_audit_items.append(
                    {
                        "pair": pair,
                        "back_loc": bl,
                        "decision_reason": item["decision_reason"],
                        "back_before_ctx": crop_back_context(item["back_rgb"], bl, draw_qr_guide=True),
                    }
                )

        def build_chunk_names(num_chunks: int) -> list[str]:
            prefix = args.split_prefix.strip() if args.split_prefix.strip() else pdf_path.stem
            if num_chunks == 1:
                if args.compat_jpeg:
                    return [f"{prefix}_compat_q{args.jpeg_quality}.pdf"]
                if args.selective_jpeg:
                    return [f"{prefix}_selective_q{args.jpeg_quality}.pdf"]
                return [f"{prefix}_patched.pdf"]
            if num_chunks == 2:
                return [f"{prefix}_上.pdf", f"{prefix}_下.pdf"]
            if num_chunks == 3:
                return [f"{prefix}_上.pdf", f"{prefix}_中.pdf", f"{prefix}_下.pdf"]
            return [f"{prefix}_part{k+1}.pdf" for k in range(num_chunks)]

        def split_balanced(total: int, k: int) -> list[int]:
            base, rem = divmod(total, k)
            return [base + (1 if idx < rem else 0) for idx in range(k)]

        if args.split_students.strip():
            chunk_sizes = [int(x.strip()) for x in args.split_students.split(",") if x.strip()]
            if sum(chunk_sizes) != num_students:
                raise ValueError(
                    f"--split-students {chunk_sizes} sums to {sum(chunk_sizes)}, expected {num_students} students"
                )
        else:
            chunk_sizes = [num_students]

        def write_chunks(sizes: list[int]) -> list[dict[str, Any]]:
            names = build_chunk_names(len(sizes))
            written: list[dict[str, Any]] = []
            offset = 0
            for c_idx, c_size in enumerate(sizes):
                c_items = pair_results[offset : offset + c_size]
                c_path = out_dir / names[c_idx]
                assert c_path != pdf_path, "Refusing to overwrite source PDF"

                cdoc = pymupdf.open()
                for local_i, item in enumerate(c_items):
                    pair: PairSpec = item["pair"]
                    fl: SideLocalization = item["front_loc"]
                    bl: SideLocalization = item["back_loc"]
                    orig_front_rect = src_doc[pair.front_page_idx].rect
                    orig_back_rect = src_doc[pair.back_page_idx].rect

                    if args.compat_jpeg:
                        append_compat_jpeg_page(cdoc, orig_front_rect, item["front_rgb"], quality=args.jpeg_quality)
                        f_action = f"BASELINE_JPEG_Q{args.jpeg_quality}"
                        if item["should_patch"]:
                            append_compat_jpeg_page(cdoc, orig_back_rect, item["back_after_rgb"], quality=args.jpeg_quality)
                            b_action = f"PATCHED_BASELINE_JPEG_Q{args.jpeg_quality}"
                        else:
                            append_compat_jpeg_page(cdoc, orig_back_rect, item["back_rgb"], quality=args.jpeg_quality)
                            b_action = f"BASELINE_JPEG_Q{args.jpeg_quality}"
                    elif args.selective_jpeg:
                        # ALL fronts preserved byte-identically
                        cdoc.insert_pdf(src_doc, from_page=pair.front_page_idx, to_page=pair.front_page_idx)
                        f_action = "ORIGINAL_JPEG_UNTOUCHED"
                        if item["should_patch"]:
                            # ONLY patched backs re-encoded as flattened Baseline JPEG
                            append_compat_jpeg_page(cdoc, orig_back_rect, item["back_after_rgb"], quality=args.jpeg_quality)
                            b_action = f"PATCHED_BASELINE_JPEG_Q{args.jpeg_quality}"
                        else:
                            # ALL skipped backs preserved byte-identically
                            cdoc.insert_pdf(src_doc, from_page=pair.back_page_idx, to_page=pair.back_page_idx)
                            b_action = "ORIGINAL_JPEG_UNTOUCHED"
                    else:
                        cdoc.insert_pdf(src_doc, from_page=pair.front_page_idx, to_page=pair.front_page_idx)
                        cdoc.insert_pdf(src_doc, from_page=pair.back_page_idx, to_page=pair.back_page_idx)
                        f_action = "ORIGINAL_JPEG_UNTOUCHED"
                        if item["should_patch"]:
                            out_back_page = cdoc[-1]
                            paste_rect_pdf = pixel_rect_to_pdf_rect(
                                bl.crop_or_paste_rect_px, bl.full_w_px, bl.full_h_px, out_back_page.rect
                            )
                            out_back_page.insert_image(
                                paste_rect_pdf,
                                stream=item["name_png_bytes"],
                                keep_proportion=True,
                                overlay=True,
                            )
                            b_action = "ORIGINAL_JPEG_PLUS_PNG_OVERLAY"
                        else:
                            b_action = "ORIGINAL_JPEG_UNTOUCHED"

                    # Update page_mapping with exact output file & encoding action
                    g_front_idx = (pair.student - 1) * 2
                    g_back_idx = g_front_idx + 1
                    page_mapping[g_front_idx]["output_file"] = c_path.name
                    page_mapping[g_front_idx]["output_page_in_file"] = local_i * 2 + 1
                    page_mapping[g_front_idx]["encoding_action"] = f_action
                    page_mapping[g_back_idx]["output_file"] = c_path.name
                    page_mapping[g_back_idx]["output_page_in_file"] = local_i * 2 + 2
                    page_mapping[g_back_idx]["encoding_action"] = b_action

                cdoc.save(c_path, garbage=3, deflate=True)
                cdoc.close()
                fbytes = c_path.stat().st_size
                written.append(
                    {
                        "path": str(c_path),
                        "filename": c_path.name,
                        "student_range": [c_items[0]["student"], c_items[-1]["student"]],
                        "student_count": len(c_items),
                        "page_count": len(c_items) * 2,
                        "size_bytes": fbytes,
                        "size_mib": round(fbytes / (1024 * 1024), 2),
                        "within_max_bytes": fbytes < args.max_bytes,
                    }
                )
                offset += c_size
            return written

        output_pdf_files = write_chunks(chunk_sizes)
        # If splitting is enabled and any chunk exceeds max_bytes, automatically increase chunk count without lowering quality
        while args.split_students.strip() and any(not x["within_max_bytes"] for x in output_pdf_files):
            if len(chunk_sizes) >= num_students:
                break
            print(
                f"[SPLIT RETRY] At least one chunk exceeded {args.max_bytes:,} bytes; "
                f"increasing split count from {len(chunk_sizes)} to {len(chunk_sizes)+1} without lowering quality."
            )
            for old_f in output_pdf_files:
                Path(old_f["path"]).unlink(missing_ok=True)
            chunk_sizes = split_balanced(num_students, len(chunk_sizes) + 1)
            output_pdf_files = write_chunks(chunk_sizes)

        if len(output_pdf_files) == 1:
            full_pdf_path = Path(output_pdf_files[0]["path"])

        # Re-write page_mapping.csv now that output_file & encoding_action are populated
        write_page_mapping_csv(page_mapping, mapping_csv_path)

        audit_patched_path = out_dir / "audit_patched.png"
        audit_skipped_path = out_dir / "audit_skipped.png"
        build_patched_audit_montage(
            patched_audit_items,
            audit_patched_path,
            title=f"Audit Patched - {len(patched_audit_items)} Blank-Back Students (Output Order: 121212, Source: {pairing_summary['detected_scan_order']})",
            cols=2,
        )
        build_skipped_audit_montage(
            skipped_audit_items,
            audit_skipped_path,
            title=f"Audit Skipped - {len(skipped_audit_items)} Written-Back Students ([Back Original])",
            cols=3,
        )
        orig_bytes = pdf_path.stat().st_size
        orig_mib = orig_bytes / (1024 * 1024)
        print(f"\n[FULL BATCH] Source: {pdf_path.name} ({orig_bytes:,} bytes / {orig_mib:.2f} MiB)")
        for of in output_pdf_files:
            status_tag = "SIZE OK" if of["within_max_bytes"] else "SIZE EXCEEDED"
            print(
                f"             Output: {of['path']} | Students #{of['student_range'][0]:02d}-#{of['student_range'][1]:02d} "
                f"({of['page_count']} pages) | {of['size_bytes']:,} bytes ({of['size_mib']:.2f} MiB) [{status_tag}]"
            )
        print(f"             Saved audit_patched: {audit_patched_path}")
        print(f"             Saved audit_skipped: {audit_skipped_path}")
        print(f"             Saved page_mapping:  {mapping_csv_path}")

    # Save structured JSON report
    report = {
        "source_pdf": str(pdf_path),
        "status": "COMPLETED",
        "pairing_summary": pairing_summary,
        "anomalies": anomalies,
        "identity_check_note": identity_check_note,
        "identity_crosscheck_image": str(identity_png_path),
        "page_mapping_csv": str(mapping_csv_path),
        "total_pages": total_pages,
        "num_students": num_students,
        "patched_students": patched_list,
        "skipped_students": skipped_list,
        "front_blank_warnings": front_blank_warns,
        "smoke_test": smoke_info,
        "preview_montage": str(preview_path) if preview_path else None,
        "full_pdf": str(full_pdf_path) if full_pdf_path else None,
        "output_pdf_files": output_pdf_files,
        "audit_patched": str(audit_patched_path) if audit_patched_path else None,
        "audit_skipped": str(audit_skipped_path) if audit_skipped_path else None,
        "page_classifications": [c.to_dict() for c in classifications],
        "page_mapping": page_mapping,
        "students": [
            {
                "student": x["student"],
                "pair": x["pair"].to_dict(),
                "should_patch": x["should_patch"],
                "decision_reason": x["decision_reason"],
                "front": x["front_loc"].to_dict(),
                "back": x["back_loc"].to_dict(),
            }
            for x in pair_results
        ],
    }
    report_path = out_dir / "patch_localization_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    src_doc.close()
    print(f"\nSaved full report JSON: {report_path}")


if __name__ == "__main__":
    main()