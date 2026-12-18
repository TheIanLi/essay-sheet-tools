#!/usr/bin/env python3
"""
作文专用版批量构建与自检脚本（仅输出作文页 BACK，彻底排除首页 FRONT）。

核心逻辑：
1. 复用 locator.py 逐页独立印刷版式识别（自动兼容 121212 / 212121），异常立即熔断（exit=2）不产 PDF。
2. 仍读取首页 FRONT 用于提取手写姓名与生成正反面身份核对图，但输出 PDF 中绝不包含首页。
3. 已写姓名的作文页：直接 insert_pdf 保留原 PDF 底层 JPEG 字节（零重编码，SHA-256 完全一致）。
4. 空白作文页：从对应首页提取手写姓名，原生 200 DPI RGB 像素合成，标准 Baseline JPEG (SOF0, quality=95, DCTDecode) 输出。
5. 默认每班单文件 {class_name}_作文.pdf；若超过 max_bytes (45,000,000)，自动按完整学生组拆分，绝不降质或降分辨率。
6. 输出后自动执行全页自检：重跑版式识别确认 FRONT=0 / BACK=N / UNKNOWN=0，逐页校验未修改页 SHA-256、
   修改页 SOF0/DCTDecode/像素宽高/二维码安全差异与文件体积。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image

from locator import (
    PageClassification,
    PairSpec,
    SideLocalization,
    classify_page_layout,
    load_page_native_rgb,
    localize_back_from_rgb,
    localize_front_from_rgb,
    validate_and_pair_pages,
)
from patch_answer_sheets import (
    append_compat_jpeg_page,
    build_identity_crosscheck_montage,
    build_patched_audit_montage,
    build_skipped_audit_montage,
    crop_back_context,
    crop_front_context,
    extract_transparent_name_rgba,
    simulate_patch_on_back_rgb,
)


def parse_jpeg_sof(data: bytes) -> list[str]:
    assert data[:2] == b"\xff\xd8", "Missing JPEG SOI"
    i, n, sofs = 2, len(data), []
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA:
            break
        if i + 2 > n:
            break
        seg_len = int.from_bytes(data[i : i + 2], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            sofs.append(f"SOF{marker - 0xC0}")
        i += seg_len
    return sofs


def split_balanced(total: int, k: int) -> list[int]:
    base, rem = divmod(total, k)
    return [base + (1 if idx < rem else 0) for idx in range(k)]


def chunk_filenames(class_name: str, k: int) -> list[str]:
    if k == 1:
        return [f"{class_name}_作文.pdf"]
    if k == 2:
        return [f"{class_name}_作文_上.pdf", f"{class_name}_作文_下.pdf"]
    if k == 3:
        return [f"{class_name}_作文_上.pdf", f"{class_name}_作文_中.pdf", f"{class_name}_作文_下.pdf"]
    return [f"{class_name}_作文_part{i+1}.pdf" for i in range(k)]


def write_essay_mapping_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "output_file",
        "output_page_in_file",
        "output_page",
        "original_back_page",
        "original_front_page",
        "student",
        "page_type",
        "pair_original_order",
        "patched",
        "encoding_action",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def verify_outputs(
    src_doc: pymupdf.Document,
    output_pdf_files: list[dict[str, Any]],
    page_mapping: list[dict[str, Any]],
    pair_results: list[dict[str, Any]],
    cfg: dict[str, Any],
    max_bytes: int,
) -> dict[str, Any]:
    """Comprehensive post-output self-check on all generated essay-only PDFs."""
    docs = {f["filename"]: pymupdf.open(f["path"]) for f in output_pdf_files}
    total_out_pages = sum(len(d) for d in docs.values())
    assert total_out_pages == len(pair_results) == len(page_mapping)

    type_counts = {"FRONT": 0, "BACK": 0, "UNKNOWN": 0}
    unknown_or_front_pages = []
    untouched_sha_ok = 0
    untouched_sha_fail = 0
    patched_checked = 0
    patched_sofs = set()
    progressive_pages = []
    filters_seen = set()
    img_cnt_bad = []
    max_rect_diff = 0.0
    dim_mismatches = 0
    patched_after_ratios = []
    qr_max_diffs = []
    seen_orig_backs = set()

    for m in page_mapping:
        d = docs[m["output_file"]]
        pn = d[m["output_page_in_file"] - 1]
        po = src_doc[m["original_back_page"] - 1]
        seen_orig_backs.add(m["original_back_page"])

        diff = max(
            abs(po.rect.x0 - pn.rect.x0),
            abs(po.rect.y0 - pn.rect.y0),
            abs(po.rect.x1 - pn.rect.x1),
            abs(po.rect.y1 - pn.rect.y1),
        )
        max_rect_diff = max(max_rect_diff, diff)
        assert pn.rotation == 0, f"Unexpected rotation on output page {m['output_page']}"

        o_imgs = po.get_images(full=True)
        n_imgs = pn.get_images(full=True)
        if len(n_imgs) != 1:
            img_cnt_bad.append((m["output_file"], m["output_page_in_file"], len(n_imgs)))
            continue

        o_base = src_doc.extract_image(o_imgs[0][0])
        n_xref = n_imgs[0][0]
        n_base = d.extract_image(n_xref)
        if (o_base["width"], o_base["height"]) != (n_base["width"], n_base["height"]):
            dim_mismatches += 1

        filt = d.xref_get_key(n_xref, "Filter")
        filters_seen.add(str(filt))

        pil_im = Image.open(io.BytesIO(n_base["image"]))
        rgb = pil_im.convert("RGB")
        cls = classify_page_layout(rgb, "native_jpeg", m["output_page"], cfg)
        type_counts[cls.page_type] = type_counts.get(cls.page_type, 0) + 1
        if cls.page_type != "BACK":
            unknown_or_front_pages.append(
                {"output_page": m["output_page"], "type": cls.page_type, "reason": cls.reason}
            )

        if not m["patched"]:
            h_o = hashlib.sha256(o_base["image"]).digest()
            h_n = hashlib.sha256(n_base["image"]).digest()
            if h_o == h_n:
                untouched_sha_ok += 1
            else:
                untouched_sha_fail += 1
        else:
            patched_checked += 1
            sofs = parse_jpeg_sof(n_base["image"])
            patched_sofs.update(sofs)
            if "SOF2" in sofs or pil_im.info.get("progressive"):
                progressive_pages.append(m["output_page"])

            stu = m["student"]
            bl: SideLocalization = pair_results[stu - 1]["back_loc"]
            x0, y0, x1, y1 = bl.check_rect_px
            g_after = np.asarray(rgb.crop((x0, y0, x1, y1)).convert("L"))
            patched_after_ratios.append((stu, float((g_after < 180).mean())))

            if bl.qr_left_x is not None:
                qx = bl.qr_left_x
                orig_rgb = Image.open(io.BytesIO(o_base["image"])).convert("RGB")
                qr_o = np.asarray(orig_rgb.crop((qx, 60, rgb.width - 10, 260)), dtype=np.int16)
                qr_n = np.asarray(rgb.crop((qx, 60, rgb.width - 10, 260)), dtype=np.int16)
                bin_diff = float(((qr_o.mean(axis=2) < 128) != (qr_n.mean(axis=2) < 128)).mean())
                qr_max_diffs.append((stu, bin_diff))

    for d in docs.values():
        d.close()

    all_under_limit = all(f["size_bytes"] <= max_bytes for f in output_pdf_files)
    summary = {
        "total_output_pages": total_out_pages,
        "unique_original_backs_covered": len(seen_orig_backs),
        "reclassified_type_counts": type_counts,
        "non_back_pages": unknown_or_front_pages,
        "all_pages_single_image": len(img_cnt_bad) == 0,
        "img_cnt_bad": img_cnt_bad,
        "filters_seen": sorted(filters_seen),
        "patched_sofs_seen": sorted(patched_sofs),
        "progressive_pages": progressive_pages,
        "max_rect_diff_pt": round(max_rect_diff, 6),
        "dim_mismatches": dim_mismatches,
        "untouched_sha256_ok": untouched_sha_ok,
        "untouched_sha256_fail": untouched_sha_fail,
        "patched_checked": patched_checked,
        "patched_after_dark_ratio_range": (
            [
                round(min(patched_after_ratios, key=lambda x: x[1])[1], 4),
                round(max(patched_after_ratios, key=lambda x: x[1])[1], 4),
            ]
            if patched_after_ratios
            else None
        ),
        "qr_max_binarized_diff": (
            round(max(qr_max_diffs, key=lambda x: x[1])[1], 6) if qr_max_diffs else None
        ),
        "all_files_within_max_bytes": all_under_limit,
        "passed": (
            type_counts["FRONT"] == 0
            and type_counts["UNKNOWN"] == 0
            and type_counts["BACK"] == total_out_pages
            and len(seen_orig_backs) == total_out_pages
            and untouched_sha_fail == 0
            and dim_mismatches == 0
            and len(img_cnt_bad) == 0
            and len(progressive_pages) == 0
            and all_under_limit
        ),
    }
    return summary


def main():
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Build BACK-only essay PDF with selective Baseline JPEG q95")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().with_name("config.json"))
    parser.add_argument("--pdf", type=Path, required=True, help="Source duplex PDF (read-only)")
    parser.add_argument("--class-name", type=str, required=True, help="Class label, e.g. 示例班")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("output"),
        help="Root output directory for essay-only PDFs and audit subdirs",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--max-bytes", type=int, default=45_000_000)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    pdf_path = args.pdf.resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"Source PDF not found: {pdf_path}")

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    audit_dir = out_root / f"审核_{args.class_name}"
    audit_dir.mkdir(parents=True, exist_ok=True)

    render_cfg = cfg["rendering"]
    use_native_jpeg = bool(render_cfg.get("use_native_jpeg", True))
    fallback_dpi = int(render_cfg.get("fallback_dpi", 200))
    blank_thresh = float(cfg["detection"]["back_blank_max_dark_ratio"])

    src_doc = pymupdf.open(pdf_path)
    total_pages = len(src_doc)

    # 1. Per-page printed-layout classification
    page_images: list[tuple[Image.Image, str]] = []
    classifications: list[PageClassification] = []
    for i in range(total_pages):
        rgb, mode = load_page_native_rgb(
            src_doc, src_doc[i], use_native_jpeg=use_native_jpeg, fallback_dpi=fallback_dpi
        )
        classifications.append(classify_page_layout(rgb, mode, i + 1, cfg))
        page_images.append((rgb, mode))

    pairs, anomalies, pairing_summary = validate_and_pair_pages(classifications, cfg)

    print("=" * 94)
    print(
        f"[{args.class_name}] Source: {pdf_path.name} ({total_pages} pages) | "
        f"Types: FRONT={pairing_summary['type_counts']['FRONT']}, "
        f"BACK={pairing_summary['type_counts']['BACK']}, "
        f"UNKNOWN={pairing_summary['type_counts']['UNKNOWN']} | "
        f"Scan Order: {pairing_summary['detected_scan_order']} | "
        f"Anomalies: {pairing_summary['anomaly_count']}"
    )
    print("=" * 94)

    if not pairing_summary["is_safe_to_process"]:
        print(f"[HARD STOP - {args.class_name}] Anomalies detected; aborting this class without PDF output:")
        for a in anomalies:
            print(f"  - [{a['code']}] pages={a.get('pages', [])} | {a['detail']}")
        stop_rep = {
            "class_name": args.class_name,
            "source_pdf": str(pdf_path),
            "status": "ABORTED_ANOMALY",
            "pairing_summary": pairing_summary,
            "anomalies": anomalies,
            "page_classifications": [c.to_dict() for c in classifications],
        }
        (audit_dir / "anomaly_stop_report.json").write_text(
            json.dumps(stop_rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        src_doc.close()
        sys.exit(2)

    # 2. Dynamic localization & blank detection
    num_students = len(pairs)
    pair_results: list[dict[str, Any]] = []
    patched_audit_items = []
    skipped_audit_items = []
    written_check_items = []

    for pair in pairs:
        f_rgb, f_mode = page_images[pair.front_page_idx]
        b_rgb, b_mode = page_images[pair.back_page_idx]
        p_front = src_doc[pair.front_page_idx]
        p_back = src_doc[pair.back_page_idx]

        f_loc = localize_front_from_rgb(f_rgb, f_mode, p_front, pair.orig_front_page, cfg)
        b_loc = localize_back_from_rgb(b_rgb, b_mode, p_back, pair.orig_back_page, cfg, front_loc=f_loc)

        should_patch = b_loc.dark_ratio <= blank_thresh
        reason = "AUTO_BLANK" if should_patch else "AUTO_WRITTEN"

        back_after_rgb = None
        if should_patch:
            name_rgba, _ = extract_transparent_name_rgba(f_rgb, f_loc.crop_or_paste_rect_px, render_cfg)
            back_after_rgb = simulate_patch_on_back_rgb(b_rgb, name_rgba, b_loc.crop_or_paste_rect_px)
            patched_audit_items.append(
                {
                    "pair": pair,
                    "front_loc": f_loc,
                    "back_loc": b_loc,
                    "decision_reason": reason,
                    "front_ctx": crop_front_context(f_rgb, f_loc, draw_box=True),
                    "back_before_ctx": crop_back_context(b_rgb, b_loc, draw_qr_guide=True),
                    "back_after_ctx": crop_back_context(back_after_rgb, b_loc, draw_qr_guide=True),
                }
            )
        else:
            skipped_audit_items.append(
                {
                    "pair": pair,
                    "back_loc": b_loc,
                    "decision_reason": reason,
                    "back_before_ctx": crop_back_context(b_rgb, b_loc, draw_qr_guide=True),
                }
            )
            written_check_items.append(
                {
                    "pair": pair,
                    "front_loc": f_loc,
                    "back_loc": b_loc,
                    "front_ctx": crop_front_context(f_rgb, f_loc, draw_box=False),
                    "back_before_ctx": crop_back_context(b_rgb, b_loc, draw_qr_guide=False),
                }
            )

        pair_results.append(
            {
                "student": pair.student,
                "pair": pair,
                "front_loc": f_loc,
                "back_loc": b_loc,
                "should_patch": should_patch,
                "decision_reason": reason,
                "back_after_rgb": back_after_rgb,
            }
        )

    patched_students = [x["student"] for x in pair_results if x["should_patch"]]
    skipped_students = [x["student"] for x in pair_results if not x["should_patch"]]
    front_blank_warns = [
        x["student"]
        for x in pair_results
        if any("FRONT_POSSIBLY_BLANK" in w for w in x["front_loc"].warnings)
    ]
    all_warnings = [
        {"student": x["student"], "front": x["front_loc"].warnings, "back": x["back_loc"].warnings}
        for x in pair_results
        if x["front_loc"].warnings or x["back_loc"].warnings
    ]

    # Print concise distribution summary
    blank_ratios = [x["back_loc"].dark_ratio for x in pair_results if x["should_patch"]]
    written_ratios = [x["back_loc"].dark_ratio for x in pair_results if not x["should_patch"]]
    qr_clrs = [x["back_loc"].qr_clearance_px for x in pair_results if x["should_patch"] and x["back_loc"].qr_clearance_px is not None]
    print(f"Blank backs -> PATCH ({len(patched_students)}): {patched_students}")
    print(f"Written backs -> SKIP ({len(skipped_students)}): {skipped_students}")
    if blank_ratios:
        print(f"Back blank dark ratio range:   {min(blank_ratios)*100:.3f}% .. {max(blank_ratios)*100:.3f}%")
    if written_ratios:
        print(f"Back written dark ratio range: {min(written_ratios)*100:.3f}% .. {max(written_ratios)*100:.3f}%")
    if qr_clrs:
        print(f"Patched QR clearance range:    {min(qr_clrs)}px .. {max(qr_clrs)}px")
    if all_warnings:
        print(f"Warnings ({len(all_warnings)}): {all_warnings}")

    # 3. Write BACK-only PDF (1 file by default; auto-split ONLY if > max_bytes)
    def write_essay_chunks(sizes: list[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        names = chunk_filenames(args.class_name, len(sizes))
        written_files: list[dict[str, Any]] = []
        mapping_rows: list[dict[str, Any]] = []
        offset = 0
        global_out_p = 0
        for c_idx, c_size in enumerate(sizes):
            c_items = pair_results[offset : offset + c_size]
            c_path = out_root / names[c_idx]
            assert c_path != pdf_path, "Refusing to overwrite source PDF"

            cdoc = pymupdf.open()
            for local_i, item in enumerate(c_items):
                pair: PairSpec = item["pair"]
                orig_back_rect = src_doc[pair.back_page_idx].rect
                if item["should_patch"]:
                    append_compat_jpeg_page(cdoc, orig_back_rect, item["back_after_rgb"], quality=args.jpeg_quality)
                    enc_action = f"PATCHED_BASELINE_JPEG_Q{args.jpeg_quality}"
                else:
                    cdoc.insert_pdf(src_doc, from_page=pair.back_page_idx, to_page=pair.back_page_idx)
                    enc_action = "ORIGINAL_JPEG_UNTOUCHED"

                global_out_p += 1
                mapping_rows.append(
                    {
                        "output_file": c_path.name,
                        "output_page_in_file": local_i + 1,
                        "output_page": global_out_p,
                        "original_back_page": pair.orig_back_page,
                        "original_front_page": pair.orig_front_page,
                        "student": pair.student,
                        "page_type": "BACK",
                        "pair_original_order": pair.pair_order,
                        "patched": item["should_patch"],
                        "encoding_action": enc_action,
                    }
                )

            cdoc.save(c_path, garbage=3, deflate=True)
            cdoc.close()
            fbytes = c_path.stat().st_size
            written_files.append(
                {
                    "path": str(c_path),
                    "filename": c_path.name,
                    "student_range": [c_items[0]["student"], c_items[-1]["student"]],
                    "student_count": len(c_items),
                    "page_count": len(c_items),
                    "size_bytes": fbytes,
                    "size_mib": round(fbytes / (1024 * 1024), 2),
                    "within_max_bytes": fbytes <= args.max_bytes,
                }
            )
            offset += c_size
        return written_files, mapping_rows

    k_chunks = 1
    output_pdf_files, page_mapping = write_essay_chunks([num_students])
    while any(not f["within_max_bytes"] for f in output_pdf_files) and k_chunks < num_students:
        print(f"[AUTO SPLIT] Output exceeded {args.max_bytes:,} bytes; splitting into {k_chunks+1} parts without lowering quality.")
        for old_f in output_pdf_files:
            Path(old_f["path"]).unlink(missing_ok=True)
        k_chunks += 1
        output_pdf_files, page_mapping = write_essay_chunks(split_balanced(num_students, k_chunks))

    # 4. Export audit montages, CSV, and run full post-output self-check
    audit_patched_path = audit_dir / "audit_patched.png"
    audit_skipped_path = audit_dir / "audit_skipped.png"
    identity_path = audit_dir / "identity_cross_check_written.png"
    mapping_csv_path = audit_dir / "page_mapping.csv"

    build_patched_audit_montage(
        patched_audit_items,
        audit_patched_path,
        title=f"{args.class_name} Audit Patched ({len(patched_audit_items)} Blank Backs | Output: BACK-only, Source: {pairing_summary['detected_scan_order']})",
        cols=2,
    )
    build_skipped_audit_montage(
        skipped_audit_items,
        audit_skipped_path,
        title=f"{args.class_name} Audit Skipped ({len(skipped_audit_items)} Written Backs - Original JPEG Untouched)",
        cols=3,
    )
    build_identity_crosscheck_montage(
        written_check_items,
        identity_path,
        title=f"{args.class_name} Identity Cross-Check ({len(written_check_items)} Written Pairs | Source: {pairing_summary['detected_scan_order']})",
        cols=2,
    )
    write_essay_mapping_csv(page_mapping, mapping_csv_path)

    verify_res = verify_outputs(src_doc, output_pdf_files, page_mapping, pair_results, cfg, args.max_bytes)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    report = {
        "class_name": args.class_name,
        "source_pdf": str(pdf_path),
        "status": "PASSED" if verify_res["passed"] else "VERIFY_FAILED",
        "elapsed_sec": elapsed_sec,
        "pairing_summary": pairing_summary,
        "num_students": num_students,
        "patched_count": len(patched_students),
        "patched_students": patched_students,
        "skipped_count": len(skipped_students),
        "skipped_students": skipped_students,
        "front_blank_warnings": front_blank_warns,
        "warnings": all_warnings,
        "output_pdf_files": output_pdf_files,
        "audit_dir": str(audit_dir),
        "audit_files": {
            "audit_patched": str(audit_patched_path),
            "audit_skipped": str(audit_skipped_path),
            "identity_crosscheck": str(identity_path),
            "page_mapping_csv": str(mapping_csv_path),
        },
        "verification": verify_res,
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
    report_path = audit_dir / "patch_localization_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    src_doc.close()

    print("\n--- POST-OUTPUT SELF-CHECK ---")
    for of in output_pdf_files:
        print(
            f"  PDF: {of['filename']} | pages={of['page_count']} | "
            f"size={of['size_bytes']:,} bytes ({of['size_mib']:.2f} MiB) | <=45MB: {of['within_max_bytes']}"
        )
    print(f"  Re-classified types: {verify_res['reclassified_type_counts']} (FRONT must be 0!)")
    print(f"  Untouched SHA-256 exact match: {verify_res['untouched_sha256_ok']}/{len(skipped_students)} (fail={verify_res['untouched_sha256_fail']})")
    print(f"  Patched SOF: {verify_res['patched_sofs_seen']} | Progressive: {verify_res['progressive_pages']} | Filters: {verify_res['filters_seen']}")
    print(f"  Dim mismatches: {verify_res['dim_mismatches']} | Max rect diff: {verify_res['max_rect_diff_pt']} pt")
    print(f"  Patched post-q{args.jpeg_quality} name dark ratio: {verify_res['patched_after_dark_ratio_range']} | QR max bin diff: {verify_res['qr_max_binarized_diff']}")
    print(f"  VERIFY PASSED: {verify_res['passed']} | Total elapsed: {elapsed_sec:.2f}s")
    print(f"  Audit dir: {audit_dir}")

    if not verify_res["passed"]:
        sys.exit(3)


if __name__ == "__main__":
    main()