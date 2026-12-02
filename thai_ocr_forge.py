#!/usr/bin/env python3
"""Thai OCR & Handwriting Industrial Engine for Data Factory.

1) Downloads REAL Thai Handwriting & OCR image datasets (Parquet shards + raw images
   + companion JSON/CSV ground-truth) with strict license separation & 16 GB RAM safety:
     - free_commercial -> ocr_images/real_commercial/<slug>/ + finetune/thai_ocr/
     - free_sharealike -> ocr_images/eval_sharealike/<slug>/ (evaluation/RAG only)
2) Generates unlimited, 100% CC0-owned Synthetic Thai Handwriting, Medical Slips,
   Logistics Waybills, Multi-Column Financial Tables, Forms, Receipts, and Technical Tables
   using native macOS CoreText complex Thai shaping + 14 SIL OFL Thai fonts + realistic
   handwriting baseline-wave/slant mesh distortion, camera lighting gradients, and paper textures.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
try:
    import fcntl
except Exception:
    fcntl = None
import hashlib
import html
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))
try:
    import corpus_factory as cf
except Exception:
    cf = None

CC0_SAFE_MINING_LICENSES = {"cc0-1.0", "unlicense", "wtfpl", "mit-0"}
_CODE_NOISE_RE = re.compile(
    r"([`{};=<>/\\|\[\]]|→|->|=>|Console\.|\bdef\s+|\bimport\s+|github\.com|http|word_tokenize\(|[A-Za-z0-9]+_[A-Za-z0-9]+)",
    re.I,
)

DOC_TYPES = (
    "handwriting_line",
    "handwriting_form",
    "thai_receipt_invoice",
    "thai_technical_table",
    "thai_medical_slip",
    "thai_logistics_label",
    "thai_financial_table",
)

DEFAULT_STAGING = Path.home() / "OpenBot" / "Shared" / "data-factory-nas"
VENV_PY = Path.home() / "OpenBot" / "Shared" / ".df-venv" / "bin" / "python"
CORETEXT_BIN = Path.home() / "OpenBot" / "Shared" / ".df-venv" / "bin" / "thai_coretext_batch"

OFL_FONTS = {
    "Itim-Regular.ttf": ("Itim", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/itim/Itim-Regular.ttf"),
    "Mali-Regular.ttf": ("Mali", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/mali/Mali-Regular.ttf"),
    "Mali-Medium.ttf": ("Mali", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/mali/Mali-Medium.ttf"),
    "Sriracha-Regular.ttf": ("Sriracha", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/sriracha/Sriracha-Regular.ttf"),
    "Charm-Regular.ttf": ("Charm", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/charm/Charm-Regular.ttf"),
    "Charmonman-Regular.ttf": ("Charmonman", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/charmonman/Charmonman-Regular.ttf"),
    "Pattaya-Regular.ttf": ("Pattaya", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/pattaya/Pattaya-Regular.ttf"),
    "Krub-Regular.ttf": ("Krub", "document", "https://raw.githubusercontent.com/google/fonts/main/ofl/krub/Krub-Regular.ttf"),
    "Kodchasan-Regular.ttf": ("Kodchasan", "handwriting", "https://raw.githubusercontent.com/google/fonts/main/ofl/kodchasan/Kodchasan-Regular.ttf"),
    "Sarabun-Regular.ttf": ("Sarabun", "document", "https://raw.githubusercontent.com/google/fonts/main/ofl/sarabun/Sarabun-Regular.ttf"),
    "Sarabun-Bold.ttf": ("Sarabun", "document", "https://raw.githubusercontent.com/google/fonts/main/ofl/sarabun/Sarabun-Bold.ttf"),
    "Niramit-Regular.ttf": ("Niramit", "document", "https://raw.githubusercontent.com/google/fonts/main/ofl/niramit/Niramit-Regular.ttf"),
    "Kanit-Regular.ttf": ("Kanit", "document", "https://raw.githubusercontent.com/google/fonts/main/ofl/kanit/Kanit-Regular.ttf"),
    "ChakraPetch-Regular.ttf": ("Chakra Petch", "receipt", "https://raw.githubusercontent.com/google/fonts/main/ofl/chakrapetch/ChakraPetch-Regular.ttf"),
}

REAL_THAI_OCR_DATASETS = [
    {
        "dataset": "iapp/thai_handwriting_dataset",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "max_shard_mb": 320,
        "extract_png_samples_per_shard": 35,
        "description": "BEST 2019 + Wang Thai Handwritten Sentences (2,026 writers)",
    },
    {
        "dataset": "sivakorn-su/thai-handwriting-textdisjoint-v1",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "max_shard_mb": 380,
        "extract_png_samples_per_shard": 30,
        "description": "Text-disjoint Thai Handwriting train/test benchmark",
    },
    {
        "dataset": "narawit16/thai-govern-test-ocr",
        "license": "odc-by,cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "eval_only": True,
        "max_shards_per_cycle": 1,
        "max_shard_mb": 380,
        "extract_png_samples_per_shard": 25,
        "description": "Thai Government PDF OCR (Rajakitcha, LawGoTh, Saraban, DLA; VLM/API-drafted + human-verified — eval/RAG only)",
    },
    {
        "dataset": "DuckerMaster/Thai-Synth-Receipts",
        "license": "mit",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 120,
        "description": "14,976 Thai Receipts, Tax Invoices, Thermal Slips & Quotations",
    },
    {
        "dataset": "pepder/thai-ocr-text-images",
        "license": "cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 50,
        "description": "Thai PDF cropped text images + ground truth",
    },
    {
        "dataset": "mekpro/ocr_th",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "max_shard_mb": 380,
        "extract_png_samples_per_shard": 35,
        "description": "4,000 Thai OCR samples across general text, tables/invoices, and official government docs",
    },
    {
        "dataset": "Float16-cloud/ThaiIDCardSynt",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 100,
        "description": "Synthetic Thai ID Card OCR images with structured Thai/English CSV labels (zero real PII)",
    },
    {
        "dataset": "Koreniac/wai-handwrite-lotto-v2",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "max_shards_per_cycle": 3,
        "max_shard_mb": 30,
        "max_pure_digit_sft": 300,
        "extract_png_samples_per_shard": 30,
        "description": "Real Thai handwritten characters, digits & OBB word/number crops (Apache-2.0)",
    },
    {
        "dataset": "ahmedheakl/DocAtlas-Bench",
        "license": "cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "thai_only": True,
        "eval_only": True,
        "max_shards_per_cycle": 2,
        "max_shard_mb": 445,
        "extract_png_samples_per_shard": 40,
        "description": "DocAtlas-Bench Thai full-page document parsing (native DOCX differential rendering, CC-BY-4.0 — eval/RAG only)",
    },
    {
        "dataset": "ahmedheakl/docatlas_instruct",
        "license": "cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "thai_only": True,
        "max_shards_per_cycle": 1,
        "max_shard_mb": 510,
        "extract_png_samples_per_shard": 50,
        "description": "DocAtlas-Instruct Thai full-page document parsing (180k multilingual DOCX differential rendering, CC-BY-4.0, Thai slice only)",
    },
    {
        "dataset": "Delores-Lin/MDPBench",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "thai_only": True,
        "eval_only": True,
        "manifest_json": "MDPBench_public.json",
        "max_images_per_cycle": 80,
        "description": "MDPBench Thai digital & photographed document parsing (shadows/creases/tables/reading-order, Apache-2.0 — eval/RAG only)",
    },
    {
        "dataset": "nvidia/OCR-Synthetic-Multilingual-v2",
        "license": "cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "webdataset_tar_stream",
        "subdir": "data/Thai",
        "thai_only": True,
        "max_shards_per_cycle": 1,
        "max_records_per_cycle": 45,
        "description": "NVIDIA Nemotron-3.5-Parse Thai multi-block synthetic document pages with layout classes & boxes (CC-BY-4.0, Thai slice streamed)",
    },
    {
        "dataset": "Dataclusterlabspvtltd/Multilingual_OCR_Annotation_Dataset",
        "license": "cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "subdir_prefix": "sample/Thai",
        "thai_only": True,
        "max_images_per_cycle": 20,
        "description": "DataCluster Labs Thai real photographed official documents & street billboards with line/polygon OCR annotations (CC-BY-4.0)",
    },
    {
        "dataset": "DatasetMan/PM4Bench-QGO-Train",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "thai_only": True,
        "eval_only": True,
        "max_shards_per_cycle": 0,
        "max_shard_mb": 400,
        "extract_png_samples_per_shard": 40,
        "description": "OpenDataLab PM4Bench-QGO synthetic multilingual OCR corpus with Thai script rows & embedded images (Apache-2.0, eval/RAG-only)",
    },
    {
        "dataset": "Reubencf/Adaption-low-resource-doc-qa",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "parquet_images",
        "thai_only": True,
        "eval_only": True,
        "max_shards_per_cycle": 3,
        "max_shard_mb": 140,
        "extract_png_samples_per_shard": 50,
        "description": "Archive.org scanned Thai magazines & newspapers with OCR/Gemma-4 annotations (held ShareAlike eval/RAG-only due to unfiltered CC-BY-SA pages)",
    },
    {
        "dataset": "Reubencf/adaption-multilingual-doc-qa",
        "license": "cc-by-4.0",
        "bucket": "free_sharealike",
        "kind": "parquet_images",
        "thai_only": True,
        "eval_only": True,
        "max_shards_per_cycle": 2,
        "max_shard_mb": 170,
        "extract_png_samples_per_shard": 40,
        "description": "Archive.org scanned multilingual magazines & newspapers OCR + VQA (Thai slice held eval_sharealike for conservative provenance separation)",
    },
    {
        "dataset": "typhoon-ai/ThaiOCRBench",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "parquet_images",
        "max_shards_per_cycle": 1,
        "max_shard_mb": 400,
        "extract_png_samples_per_shard": 25,
        "description": "Typhoon ThaiOCRBench (ShareAlike — evaluation & RAG only)",
    },
    {
        "dataset": "openthaigpt/thai-ocr-evaluation",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 80,
        "description": "OpenThaiGPT Handwritten & Document OCR Eval (ShareAlike — eval only)",
    },
    {
        "dataset": "botnick/Netra-Thai-Accounting-Synth",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "parquet_images",
        "max_shards_per_cycle": 1,
        "max_shard_mb": 405,
        "extract_png_samples_per_shard": 25,
        "description": "Netra Thai Accounting & Tax Forms Synthetic OCR (ShareAlike — eval & RAG only)",
    },
]

SWIFT_BATCH_RENDERER_SRC = r"""
import AppKit
import CoreText
import Foundation

struct RenderJob: Decodable {
    let out_path: String
    let font_path: String
    let text: String
    let font_size: Double
    let fg: [Double]
    let bg: [Double]
    let line_spacing: Double
    let kern: Double?
    let pad_x: Int
    let pad_y: Int
    let header_lines: [String]?
    let table_rows: [[String]]?
    let col_align: [String]?
    let footer_lines: [String]?
    let layout_decor: String?
    let barcode_seed: String?
}

func makeAttrs(font: NSFont, fgColor: NSColor, lineSpacing: Double, alignment: NSTextAlignment, kern: Double?) -> [NSAttributedString.Key: Any] {
    let para = NSMutableParagraphStyle()
    para.lineSpacing = CGFloat(lineSpacing)
    para.alignment = alignment
    para.lineBreakMode = .byWordWrapping
    var a: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: fgColor,
        .paragraphStyle: para
    ]
    if let k = kern {
        a[.kern] = CGFloat(k)
    }
    return a
}

let args = CommandLine.arguments
guard args.count >= 2 else { exit(2) }
let specData = try Data(contentsOf: URL(fileURLWithPath: args[1]))
let jobs = try JSONDecoder().decode([RenderJob].self, from: specData)

var fontCache: [String: String] = [:]

for job in jobs {
    let fpath = job.font_path
    if fontCache[fpath] == nil {
        let furl = URL(fileURLWithPath: fpath) as CFURL
        CTFontManagerRegisterFontsForURL(furl, .process, nil)
        if let descs = CTFontManagerCreateFontDescriptorsFromURL(furl) as? [CTFontDescriptor],
           let first = descs.first,
           let name = CTFontDescriptorCopyAttribute(first, kCTFontNameAttribute) as? String {
            fontCache[fpath] = name
        } else {
            fontCache[fpath] = "Thonburi"
        }
    }
    let psName = fontCache[fpath] ?? "Thonburi"
    let font = NSFont(name: psName, size: CGFloat(job.font_size)) ?? NSFont.systemFont(ofSize: CGFloat(job.font_size))
    let smallFont = NSFont(name: psName, size: CGFloat(max(13.0, job.font_size * 0.88))) ?? font

    let fgColor = NSColor(
        calibratedRed: CGFloat(job.fg[0]),
        green: CGFloat(job.fg[1]),
        blue: CGFloat(job.fg[2]),
        alpha: 1.0
    )
    let bgColor = NSColor(
        calibratedRed: CGFloat(job.bg[0]),
        green: CGFloat(job.bg[1]),
        blue: CGFloat(job.bg[2]),
        alpha: 1.0
    )
    let attrsLeft = makeAttrs(font: font, fgColor: fgColor, lineSpacing: job.line_spacing, alignment: .left, kern: job.kern)
    let extraV = CGFloat(ceil(job.font_size * 0.48))
    let padX = CGFloat(job.pad_x)
    let padY = CGFloat(job.pad_y)
    let decor = job.layout_decor ?? ""

    if let tRows = job.table_rows, !tRows.isEmpty {
        let numCols = tRows.map { $0.count }.max() ?? 1
        var colWidths = Array(repeating: CGFloat(56.0), count: numCols)
        let cellPadX: CGFloat = 11.0
        let cellPadY: CGFloat = 7.0
        let maxColW: CGFloat = numCols >= 7 ? 260.0 : (numCols >= 5 ? 360.0 : 480.0)

        for r in tRows {
            for (cIdx, cell) in r.enumerated() where cIdx < numCols {
                let ns = cell as NSString
                let b = ns.boundingRect(with: NSSize(width: maxColW, height: 600), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
                colWidths[cIdx] = max(colWidths[cIdx], ceil(b.width) + cellPadX * 2 + 6)
            }
        }
        var rowHeights: [CGFloat] = []
        for r in tRows {
            var rh: CGFloat = ceil(CGFloat(job.font_size) * 1.45) + cellPadY * 2
            for (cIdx, cell) in r.enumerated() where cIdx < numCols {
                let availW = max(36.0, colWidths[cIdx] - cellPadX * 2)
                let b = (cell as NSString).boundingRect(with: NSSize(width: availW, height: 800), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
                rh = max(rh, ceil(b.height) + cellPadY * 2 + extraV * 0.38)
            }
            rowHeights.append(rh)
        }

        let tableW = colWidths.reduce(0, +)
        let hdrLines = job.header_lines ?? []
        let ftrLines = job.footer_lines ?? []
        let hdrText = hdrLines.joined(separator: "\n") as NSString
        let ftrText = ftrLines.joined(separator: "\n") as NSString
        var contentW = max(420.0, tableW)
        if hdrLines.count > 0 {
            let hbProbe = hdrText.boundingRect(with: NSSize(width: 1650, height: 800), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
            contentW = max(contentW, min(numCols >= 7 ? 1720.0 : 1520.0, ceil(hbProbe.width) + 16))
        }
        if contentW > tableW && numCols > 0 {
            let bonus = (contentW - tableW) / CGFloat(numCols)
            for i in 0..<numCols { colWidths[i] += bonus }
        }
        let finalTableW = colWidths.reduce(0, +)
        let hdrB = hdrLines.isEmpty ? NSRect.zero : hdrText.boundingRect(with: NSSize(width: finalTableW, height: 1200), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
        let ftrAttrs = makeAttrs(font: smallFont, fgColor: fgColor, lineSpacing: max(4.0, job.line_spacing * 0.8), alignment: .left, kern: job.kern)
        let ftrB = ftrLines.isEmpty ? NSRect.zero : ftrText.boundingRect(with: NSSize(width: finalTableW, height: 900), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: ftrAttrs)

        let barcodeH: CGFloat = (decor == "waybill_barcode") ? 46.0 : 0.0
        let hdrH: CGFloat = hdrLines.isEmpty ? 0.0 : (ceil(hdrB.height) + extraV * 0.45 + 14.0)
        let tableH: CGFloat = rowHeights.reduce(0, +)
        let ftrH: CGFloat = ftrLines.isEmpty ? 0.0 : (ceil(ftrB.height) + extraV * 0.4 + 14.0)

        let w = max(260, Int(ceil(finalTableW + padX * 2)))
        let h = max(120, Int(ceil(padY * 2 + barcodeH + hdrH + tableH + ftrH + 8.0)))

        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .calibratedRGB, bytesPerRow: 0, bitsPerPixel: 0
        ) else { continue }

        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        bgColor.setFill()
        NSRect(x: 0, y: 0, width: w, height: h).fill()

        let H = CGFloat(h)
        var curTop = padY

        if decor == "waybill_barcode" {
            let seedBytes = Array((job.barcode_seed ?? "TH2600001").utf8)
            var bx = padX + 4.0
            let barTop = curTop + 4.0
            let barH: CGFloat = 30.0
            fgColor.withAlphaComponent(0.88).setFill()
            for idx in 0..<58 {
                let sb = Int(seedBytes[idx % max(1, seedBytes.count)])
                let barW: CGFloat = CGFloat(((sb + idx * 7) % 3) + 1) * 1.85
                let gapW: CGFloat = CGFloat(((sb + idx * 3) % 2) + 1) * 1.55
                if bx + barW < padX + finalTableW * 0.62 {
                    NSRect(x: bx, y: H - barTop - barH, width: barW, height: barH).fill()
                }
                bx += barW + gapW
            }
            curTop += barcodeH
        }

        if !hdrLines.isEmpty {
            if decor == "rx_slip" {
                NSColor(calibratedRed: 0.90, green: 0.95, blue: 0.99, alpha: 1.0).setFill()
                NSRect(x: padX - 4, y: H - curTop - hdrH + 6, width: finalTableW + 8, height: hdrH - 4).fill()
            }
            let hRect = NSRect(x: padX, y: H - curTop - (hdrH - 8.0), width: finalTableW, height: hdrH - 6.0)
            hdrText.draw(with: hRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
            curTop += hdrH
        }

        let tableTop = curTop
        let gridColor = fgColor.withAlphaComponent(decor == "ledger_table" ? 0.42 : 0.55)
        let headerShade = (decor == "rx_slip")
            ? NSColor(calibratedRed: 0.88, green: 0.94, blue: 0.98, alpha: 1.0)
            : NSColor(calibratedRed: CGFloat(max(0.0, job.bg[0] - 0.065)), green: CGFloat(max(0.0, job.bg[1] - 0.06)), blue: CGFloat(max(0.0, job.bg[2] - 0.05)), alpha: 1.0)

        var rowTop = tableTop
        for (rIdx, r) in tRows.enumerated() {
            let rh = rowHeights[rIdx]
            if rIdx == 0 {
                headerShade.setFill()
                NSRect(x: padX, y: H - rowTop - rh, width: finalTableW, height: rh).fill()
            } else if decor == "ledger_table" && rIdx == tRows.count - 1 && tRows.count >= 3 {
                headerShade.withAlphaComponent(0.65).setFill()
                NSRect(x: padX, y: H - rowTop - rh, width: finalTableW, height: rh).fill()
            }

            var cx = padX
            for cIdx in 0..<numCols {
                let cw = colWidths[cIdx]
                let cellTxt = (cIdx < r.count ? r[cIdx] : "") as NSString
                let alignCode = (job.col_align != nil && cIdx < job.col_align!.count) ? job.col_align![cIdx] : "L"
                let nsAlign: NSTextAlignment = (rIdx == 0) ? .center : (alignCode == "R" ? .right : (alignCode == "C" ? .center : .left))
                let cAttrs = makeAttrs(font: font, fgColor: fgColor, lineSpacing: max(3.0, job.line_spacing * 0.72), alignment: nsAlign, kern: job.kern)
                let cRect = NSRect(
                    x: cx + cellPadX,
                    y: H - rowTop - rh + cellPadY * 0.55,
                    width: max(20.0, cw - cellPadX * 2),
                    height: rh - cellPadY * 0.85
                )
                cellTxt.draw(with: cRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: cAttrs)
                cx += cw
            }

            gridColor.setStroke()
            let topLine = NSBezierPath()
            topLine.lineWidth = (rIdx == 0 || rIdx == 1) ? 1.35 : 0.85
            topLine.move(to: NSPoint(x: padX, y: H - rowTop))
            topLine.line(to: NSPoint(x: padX + finalTableW, y: H - rowTop))
            topLine.stroke()
            rowTop += rh
        }

        // Bottom table border (+ double accounting rule for ledger_table)
        gridColor.setStroke()
        let botLine = NSBezierPath()
        botLine.lineWidth = 1.4
        botLine.move(to: NSPoint(x: padX, y: H - rowTop))
        botLine.line(to: NSPoint(x: padX + finalTableW, y: H - rowTop))
        botLine.stroke()
        if decor == "ledger_table" {
            let dblLine = NSBezierPath()
            dblLine.lineWidth = 1.1
            dblLine.move(to: NSPoint(x: padX, y: H - rowTop - 3.0))
            dblLine.line(to: NSPoint(x: padX + finalTableW, y: H - rowTop - 3.0))
            dblLine.stroke()
        }

        // Vertical column dividers
        if decor != "ledger_table" {
            var vx = padX
            for cIdx in 0...numCols {
                let vLine = NSBezierPath()
                vLine.lineWidth = (cIdx == 0 || cIdx == numCols) ? 1.35 : 0.8
                vLine.move(to: NSPoint(x: vx, y: H - tableTop))
                vLine.line(to: NSPoint(x: vx, y: H - rowTop))
                vLine.stroke()
                if cIdx < numCols { vx += colWidths[cIdx] }
            }
        } else {
            var vx = padX
            for cIdx in 0..<numCols {
                vx += colWidths[cIdx]
                if cIdx < numCols - 1 {
                    let vLine = NSBezierPath()
                    vLine.lineWidth = 0.65
                    vLine.move(to: NSPoint(x: vx, y: H - tableTop))
                    vLine.line(to: NSPoint(x: vx, y: H - rowTop))
                    vLine.stroke()
                }
            }
        }

        curTop = rowTop + 10.0
        if !ftrLines.isEmpty {
            let fRect = NSRect(x: padX, y: H - curTop - (ftrH - 6.0), width: finalTableW, height: ftrH - 4.0)
            ftrText.draw(with: fRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: ftrAttrs)
        }

        if decor == "waybill_barcode" {
            fgColor.withAlphaComponent(0.55).setStroke()
            let framePath = NSBezierPath(rect: NSRect(x: padX * 0.55, y: padY * 0.55, width: CGFloat(w) - padX * 1.1, height: CGFloat(h) - padY * 1.1))
            framePath.lineWidth = 1.6
            framePath.stroke()
        }

        NSGraphicsContext.restoreGraphicsState()
        if let png = rep.representation(using: .png, properties: [:]) {
            try? png.write(to: URL(fileURLWithPath: job.out_path))
        }
        continue
    }

    let nsText = job.text as NSString
    let maxRect = NSSize(width: 1650, height: 2600)
    let bounds = nsText.boundingRect(with: maxRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
    let barTopExtra: CGFloat = (decor == "waybill_barcode") ? 44.0 : 0.0
    let w = max(140, Int(ceil(bounds.width)) + job.pad_x * 2 + 12)
    let h = max(68, Int(ceil(bounds.height)) + job.pad_y * 2 + Int(extraV) + Int(barTopExtra))

    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: w,
        pixelsHigh: h,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .calibratedRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else { continue }

    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    bgColor.setFill()
    NSRect(x: 0, y: 0, width: w, height: h).fill()

    if decor == "waybill_barcode" {
        let seedBytes = Array((job.barcode_seed ?? "TH2600001").utf8)
        var bx = padX + 2.0
        let barH: CGFloat = 28.0
        fgColor.withAlphaComponent(0.88).setFill()
        for idx in 0..<54 {
            let sb = Int(seedBytes[idx % max(1, seedBytes.count)])
            let barW: CGFloat = CGFloat(((sb + idx * 7) % 3) + 1) * 1.8
            let gapW: CGFloat = CGFloat(((sb + idx * 5) % 2) + 1) * 1.5
            if bx + barW < CGFloat(w) - padX - 12.0 {
                NSRect(x: bx, y: CGFloat(h) - padY - barH - 2.0, width: barW, height: barH).fill()
            }
            bx += barW + gapW
        }
    }

    let drawRect = NSRect(
        x: padX,
        y: padY + extraV * 0.45,
        width: ceil(bounds.width) + 12,
        height: ceil(bounds.height) + extraV * 0.55
    )
    nsText.draw(with: drawRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrsLeft)
    NSGraphicsContext.restoreGraphicsState()

    if let png = rep.representation(using: .png, properties: [:]) {
        try? png.write(to: URL(fileURLWithPath: job.out_path))
    }
}
"""

THAI_DIGITS_MAP = str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙")
_ASCII_CODE_OR_DIGITS_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9._/-]*\d[A-Za-z0-9._/-]*|\d+-?[A-Za-z][A-Za-z0-9._/-]*|(\d+)"
)


def _to_thai_digits_natural(text):
    """Convert standalone/Thai numerals to Thai digits without mangling ASCII codes like HbA1c, ICD-10, TH26...BKK, or INV-2026."""
    def _repl(m):
        if m.group(1) is not None:
            return m.group(1).translate(THAI_DIGITS_MAP)
        return m.group(0)

    return _ASCII_CODE_OR_DIGITS_RE.sub(_repl, text or "")


_THAI_COMBINING_FOLLOW_RE = re.compile(r"^[\u0e31\u0e33-\u0e3a\u0e47-\u0e4e]")
_THAI_LEADING_VOWELS = set("\u0e40\u0e41\u0e42\u0e43\u0e44")


def _clip_thai_text(text, max_chars=96):
    """Clip Thai prose cleanly at whitespace or grapheme boundaries without leaving broken syllables or dangling leading vowels."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    ws_cut = s.rfind(" ", int(max_chars * 0.55), max_chars + 1)
    if ws_cut > 0:
        return s[:ws_cut].rstrip()
    end = max_chars
    while end < len(s) and _THAI_COMBINING_FOLLOW_RE.match(s[end:]):
        end += 1
    while end > 1 and s[end - 1] in _THAI_LEADING_VOWELS:
        end -= 1
    return s[:end].rstrip()

THAI_RECEIPT_DOMAINS = [
    {
        "stores": [
            "บริษัท ไทยคลาวด์ ดาต้า จำกัด (สำนักงานใหญ่)",
            "สหกรณ์ร้านค้าเทคโนไซเบอร์ จำกัด",
            "หจก. สยามซัพพลาย แอนด์ ฮาร์ดแวร์",
            "บริษัท บูรพา ซีเคียวริตี้ โซลูชันส์ จำกัด",
            "บริษัท นครหลวง พลังงานสะอาด จำกัด (มหาชน)",
        ],
        "items": [
            ("เซิร์ฟเวอร์ SSD NVMe 2TB", 4890.00),
            ("สายแลน Cat6A 10GbE (5 เมตร)", 350.00),
            ("ค่าบริการตรวจสอบช่องโหว่ระบบ (VA)", 15000.00),
            ("ใบอนุญาตใช้งานซอฟต์แวร์วิเคราะห์ข้อมูล", 8500.00),
            ("เครื่องสำรองไฟ UPS 1500VA/900W", 3490.00),
            ("ค่าบริการบำรุงรักษาฐานข้อมูลรายไตรมาส", 12500.00),
            ("อุปกรณ์แปลงสัญญาณ USB-C เป็น HDMI 4K", 490.00),
        ],
    },
    {
        "stores": [
            "ร้านกาแฟบ้านสวน อารีย์",
            "มินิมาร์ท รุ่งเรือง ๒๔ ชั่วโมง",
            "ครัวคุณยาย อาหารตามสั่ง สะพานควาย",
        ],
        "items": [
            ("อเมริกาโน่เย็น ไม่หวาน", 65.00),
            ("ชาเขียวมัทฉะลาเต้ หวานน้อย", 85.00),
            ("ข้าวผัดกะเพราไก่ไข่ดาว", 75.00),
            ("น้ำดื่มบริสุทธิ์ แพ็ค 12 ขวด", 69.00),
            ("ขนมปังโฮลวีตอบสด", 48.00),
        ],
    },
    {
        "stores": [
            "ร้านหนังสือปัญญาชน สยามสแควร์",
            "ศูนย์บริการซ่อมบำรุงอุปกรณ์สำนักงาน กรุงธนบุรี",
            "บริษัท อันดามัน โลจิสติกส์ เอ็กซ์เพรส จำกัด (สาขา 00002)",
        ],
        "items": [
            ("สมุดบันทึกปกแข็ง ขนาด A4", 120.00),
            ("ปากกาลูกลื่นหมึกเจล สีน้ำเงิน", 25.00),
            ("กระดาษถ่ายเอกสาร 80 แกรม (5 รีม)", 625.00),
            ("หมึกพิมพ์เลเซอร์สีดำ ตลับแท้", 1890.00),
            ("แฟ้มเอกสารสันกว้าง ๓ นิ้ว (แพ็ค ๖ ชิ้น)", 340.00),
            ("ค่าขนส่งพัสดุด่วนพิเศษ กรุงเทพฯ-เชียงใหม่", 185.00),
        ],
    },
    {
        "stores": [
            "ร้านขายยาเภสัชกรภูมิไทย (สาขารัชดาภิเษก)",
            "คลินิกทันตกรรมและเวชกรรมปิ่นเกล้า",
            "ศูนย์เวชภัณฑ์และอุปกรณ์การแพทย์สุขสวัสดิ์",
        ],
        "items": [
            ("หน้ากากอนามัยทางการแพทย์ 3 ชั้น (กล่อง 50 ชิ้น)", 95.00),
            ("แอลกอฮอล์เจลทำความสะอาดมือ 75% (450 มล.)", 119.00),
            ("ชุดตรวจคัดกรองแอนติเจนเบื้องต้น (2 ชุด)", 140.00),
            ("วิตามินซี 1000 มก. (กระปุก 60 เม็ด)", 285.00),
            ("ปรอทวัดไข้ดิจิทัลปลายอ่อน", 190.00),
        ],
    },
    {
        "stores": [
            "บริษัท อินเทอร์เน็ตไฟเบอร์ไทย จำกัด (มหาชน)",
            "ศูนย์บริการคลาวด์และพื้นที่ทำงานร่วมสีลม",
        ],
        "items": [
            ("ค่าบริการอินเทอร์เน็ตไฟเบอร์ความเร็ว 1000/500 Mbps", 799.00),
            ("ค่าเช่าห้องประชุมและระบบโสตทัศนูปกรณ์ (ครึ่งวัน)", 2400.00),
            ("ค่าบริการหมายเลข IP คงที่ (Fixed IPv4 รายเดือน)", 500.00),
            ("ค่าบริการสำรองข้อมูลอัตโนมัติบนคลาวด์ 5TB", 1450.00),
        ],
    },
    {
        "stores": [
            "ศูนย์บริการซ่อมบำรุงยานยนต์ธนบุรี ออโต้แคร์",
            "หจก. เจริญกิจวัสดุก่อสร้างและไฟฟ้า บางบัวทอง",
            "ร้านอุปกรณ์ช่างและเครื่องมือวัดอุตสาหกรรม ระยอง",
        ],
        "items": [
            ("น้ำมันเครื่องสังเคราะห์แท้ 100% (4 ลิตร)", 1650.00),
            ("ไส้กรองน้ำมันเครื่องและแหวนรองถ่ายน้ำมัน", 280.00),
            ("ค่าบริการตรวจเช็คระยะและตั้งศูนย์ถ่วงล้อ", 850.00),
            ("สายไฟ THW 2.5 ตร.มม. (ม้วน 100 เมตร)", 1290.00),
            ("เบรกเกอร์กันดูด RCBO 32A มาตรฐาน มอก.", 690.00),
            ("มัลติมิเตอร์ดิจิทัลวัดแรงดันกระแสสลับ-ตรง", 1450.00),
        ],
    },
    {
        "stores": [
            "ศูนย์ถ่ายเอกสารและเข้าเล่มดิจิทัล สามย่าน",
            "สหกรณ์การเกษตรเพื่อการตลาดลูกค้า ชัยนาท",
            "โรงพิมพ์อักษรไทยและบรรจุภัณฑ์ จำกัด (สาขา 00003)",
        ],
        "items": [
            ("พิมพ์เอกสารสีขนาด A4 กระดาษอาร์ตมัน 130 แกรม (50 หน้า)", 350.00),
            ("เข้าเล่มสันกาวปกอ่อนพร้อมเคลือบด้าน", 120.00),
            ("เมล็ดพันธุ์ข้าวหอมมะลิคัดเกรด 105 (ถุง 10 กก.)", 420.00),
            ("ปุ๋ยอินทรีย์อัดเม็ดสูตรบำรุงดิน (กระสอบ 25 กก.)", 380.00),
            ("กล่องลูกฟูก 5 ชั้นสำหรับส่งออกผลไม้ (แพ็ค 20 ใบ)", 560.00),
            ("ค่าบริการสแกนเอกสารความละเอียดสูง 600 DPI (ชุด)", 240.00),
        ],
    },
    {
        "stores": [
            "สถานีอัดประจุยานยนต์ไฟฟ้า พลังงานสะอาดไทย (สาขาบางนา-ตราด)",
            "บริษัท สุริยะพลังงานและโซลาร์เซลล์ จำกัด (สำนักงานใหญ่)",
            "ศูนย์บริการติดตั้งระบบกักเก็บพลังงานและอินเวอร์เตอร์ นนทบุรี",
        ],
        "items": [
            ("ค่าบริการอัดประจุไฟฟ้ากระแสตรง DC Fast Charge (48.5 kWh)", 363.75),
            ("แผงโซลาร์เซลล์ชนิดโมโนคริสตัลไลน์ 550W Tier-1", 3450.00),
            ("ชุดเบรกเกอร์กันฟ้าผ่า DC Surge Protection 1000V", 890.00),
            ("ค่าบริการตรวจเช็คประสิทธิภาพระบบอินเวอร์เตอร์และล้างแผง", 1200.00),
            ("สายไฟโซลาร์เซลล์ PV1-F ขนาด 4 ตร.มม. (ม้วน 50 เมตร)", 1350.00),
            ("มิเตอร์วัดพลังงานไฟฟ้าดิจิทัล 3 เฟส พร้อมเชื่อมต่อ Modbus", 2150.00),
        ],
    },
    {
        "stores": [
            "ศูนย์ตรวจวิเคราะห์คุณภาพสิ่งแวดล้อมและน้ำประปา บูรพาแล็บ",
            "โรงพยาบาลสัตว์และคลินิกเวชภัณฑ์เพื่อการเกษตร นครปฐม",
            "บริษัท สยามห้องเย็นและมาตรฐานอาหาร จำกัด (สาขาสมุทรสาคร)",
        ],
        "items": [
            ("ค่าตรวจวิเคราะห์คุณภาพน้ำดื่มมาตรฐานทางเคมี-จุลชีววิทยา (ชุด)", 1850.00),
            ("ค่าบริการสอบเทียบเครื่องวัดค่าความเป็นกรดด่าง pH Meter", 950.00),
            ("ชุดตรวจสารตกค้างยาฆ่าแมลงในผักผลไม้สด (กล่อง 25 ชุด)", 680.00),
            ("ค่าตรวจเลือดและเคมีคลินิกสัตว์เลี้ยงครบชุด (CBC + Chemistry)", 1120.00),
            ("ค่าบริการเช่าพื้นที่ห้องเย็นควบคุมอุณหภูมิ -18°C (พาเลท/สัปดาห์)", 1450.00),
            ("เครื่องบันทึกอุณหภูมิห้องเย็นอัตโนมัติ USB Data Logger", 790.00),
        ],
    },
    {
        "stores": [
            "โรงแรมเจ้าพระยา แกรนด์ คอนเวนชัน เซ็นเตอร์ (สาขาเจริญกรุง)",
            "บริษัท อันดามัน ทราเวล แอนด์ ทัวร์ เซอร์วิส จำกัด (ใบอนุญาตเลขที่ 11/09842)",
            "ศูนย์ประชุมและแสดงสินค้านานาชาติล้านนา เชียงใหม่",
        ],
        "items": [
            ("ค่าห้องพักประเภทดีลักซ์พร้อมอาหารเช้า (2 คืน)", 4600.00),
            ("ค่าเช่าห้องประชุมสัมมนาพร้อมชุดอาหารว่างและเครื่องดื่ม (30 ท่าน)", 9800.00),
            ("ค่าบริการรถตู้ปรับอากาศรับ-ส่งสนามบินสุวรรณภูมิ (ไป-กลับ)", 1800.00),
            ("ค่าธรรมเนียมออกบัตรโดยสารเครื่องบินเส้นทางภายในประเทศ", 2450.00),
            ("ค่าบริการจัดชุดอุปกรณ์ล่ามแปลภาษาและระบบเสียงห้องบรรยาย", 5200.00),
            ("ค่าเช่าพื้นที่บูธนิทรรศการมาตรฐาน 3x3 เมตร พร้อมป้ายชื่อบริษัท", 8500.00),
        ],
    },
    {
        "stores": [
            "บริษัท บูรพา สมาร์ทบิลดิ้ง แอนด์ ซิเคียวริตี้ จำกัด (สำนักงานใหญ่)",
            "ศูนย์จำหน่ายอุปกรณ์เครือข่ายและกล้องวงจรปิด พันธุ์ทิพย์ งามวงศ์วาน",
            "หจก. อีสานเทเลคอม แอนด์ ไฟเบอร์โซลูชันส์ ขอนแก่น",
        ],
        "items": [
            ("กล้องวงจรปิดไอพีความละเอียด 4K ชนิดกันน้ำ IP67 (รุ่น Dome)", 2850.00),
            ("เครื่องบันทึกภาพเครือข่าย NVR 16 ช่อง รองรับ PoE ในตัว", 6400.00),
            ("ฮาร์ดดิสก์สำหรับงานบันทึกภาพต่อเนื่อง 24 ชม. ความจุ 6TB", 5290.00),
            ("สวิตช์เครือข่าย PoE+ Managed 24 พอร์ต Gigabit SFP", 7850.00),
            ("ชุดควบคุมประตูเข้า-ออกด้วยคีย์การ์ดและสแกนลายนิ้วมือ", 3200.00),
            ("ค่าบริการเดินสายแลน Cat6 ภายในท่อร้อยสายและทดสอบสัญญาณ (จุด)", 650.00),
        ],
    },
    {
        "stores": [
            "สำนักงานบัญชีและตรวจสอบภาษีอากร สยามแอคเคาน์ติ้ง จำกัด",
            "บริษัท นิติธรรมที่ปรึกษากฎหมายและจดทะเบียนธุรกิจ จำกัด (สาขาสาทร)",
            "หจก. ลานนาการบัญชีและวางระบบภาษี เชียงใหม่",
        ],
        "items": [
            ("ค่าบริการทำบัญชีและปิดงบการเงินรายเดือน (นิติบุคคล SME)", 6500.00),
            ("ค่าบริการยื่นแบบภาษีมูลค่าเพิ่ม ภ.พ.๓๐ และภาษีหัก ณ ที่จ่าย", 1500.00),
            ("ค่าธรรมเนียมตรวจสอบบัญชีรับอนุญาต (CPA) ประจำรอบปีบัญชี", 18000.00),
            ("ค่าบริการจดทะเบียนแก้ไขเพิ่มเติมหนังสือบริคณห์สนธิและกรรมการ", 4200.00),
            ("ค่าบริการรับรองลายมือชื่อเอกสารทางกฎหมาย (Notarial Services)", 1800.00),
            ("ค่าบริการวางระบบควบคุมภายในและใบกำกับภาษีอิเล็กทรอนิกส์ (e-Tax)", 9500.00),
        ],
    },
    {
        "stores": [
            "ศูนย์ตรวจวัดสายตาและประกอบแว่นตาทัศนมาตร ปทุมวัน ออพติคอล",
            "คลินิกกายภาพบำบัดและเวชศาสตร์การกีฬา สุขุมวิท รีแฮบ",
            "ร้านแว่นตาและเลนส์เฉพาะทาง อันดามัน วิชัน เซ็นเตอร์ ภูเก็ต",
        ],
        "items": [
            ("เลนส์แว่นตาโปรเกรสซีฟชนิดกรองแสงสีฟ้า 1.67 (คู่)", 4900.00),
            ("กรอบแว่นตาไทเทเนียมน้ำหนักเบาพิเศษพร้อมกล่องและผ้าเช็ดเลนส์", 2650.00),
            ("ค่าตรวจวัดสายตาละเอียดโดยนักทัศนมาตรวิชาชีพ", 450.00),
            ("ค่าบริการรักษาด้วยคลื่นกระแทก (Shockwave Therapy) 1 ครั้ง", 1600.00),
            ("ค่าบริการกายภาพบำบัดลดปวดกล้ามเนื้อคอ-บ่า-ไหล่ (60 นาที)", 1200.00),
            ("แผ่นเจลประคบร้อน-เย็นสำหรับฟื้นฟูกล้ามเนื้อและข้อต่อ", 380.00),
        ],
    },
    {
        "stores": [
            "นิติบุคคลอาคารชุด เดอะ พาร์ควิว รัชดาภิเษก",
            "สำนักงานบริหารจัดการน้ำและสาธารณูปโภคชุมชน นนทบุรี",
            "สหกรณ์เคหสถานและบริหารทรัพย์สินบางนา-ศรีนครินทร์",
        ],
        "items": [
            ("ค่าส่วนกลางอาคารชุดประจำไตรมาส (54.50 ตร.ม.)", 2452.50),
            ("ค่าน้ำประปาประจำรอบบิล (หน่วยที่ 1248-1266 = 18 หน่วย)", 324.00),
            ("ค่าบริการจัดเก็บขยะมูลฝอยและบำบัดน้ำเสียส่วนกลาง", 180.00),
            ("ค่าธรรมเนียมบัตรจอดรถรายเดือนคันที่ ๒ (อาคารจอดรถ B)", 1000.00),
            ("ค่าซ่อมแซมวาล์วน้ำและเปลี่ยนประเก็นท่อน้ำดีภายในห้องชุด", 650.00),
            ("เงินกองทุนสำรองซ่อมบำรุงลิฟต์และระบบไฟฟ้าฉุกเฉิน", 500.00),
        ],
    },
    {
        "stores": [
            "สำนักทะเบียนและประมวลผล สถาบันเทคโนโลยีดิจิทัลสยาม",
            "ศูนย์ทดสอบภาษาและอบรมวิชาชีพวิศวกรรมข้อมูล พญาไท",
            "วิทยาลัยอาชีวศึกษาและนวัตกรรมอุตสาหกรรม ชลบุรี",
        ],
        "items": [
            ("ค่าลงทะเบียนเรียนภาคการศึกษาปลาย (18 หน่วยกิต)", 14500.00),
            ("ค่าธรรมเนียมออกใบรับรองผลการศึกษา (Transcript) ภาษาไทย-อังกฤษ", 200.00),
            ("ค่าบำรุงห้องปฏิบัติการคอมพิวเตอร์และเครือข่ายวิจัย", 1800.00),
            ("ค่าสมัครสอบวัดระดับความรู้ภาษาอังกฤษและทักษะดิจิทัล", 950.00),
            ("ค่าอบรมเชิงปฏิบัติการด้านการวิเคราะห์ข้อมูลและปัญญาประดิษฐ์ (2 วัน)", 4900.00),
            ("ค่าประกันของเสียหายห้องปฏิบัติการวิทยาศาสตร์ (คืนเมื่อสำเร็จการศึกษา)", 1000.00),
        ],
    },
    {
        "stores": [
            "บริษัท แหลมฉบัง คัสตอมส์ แอนด์ เฟรท โบรคเกอร์ จำกัด",
            "ศูนย์กระจายสินค้าและแพ็คพัสดุอีคอมเมิร์ซ บางพลี ฟูลฟิลเมนต์",
            "หจก. เอเชีย ชิปปิ้ง แอนด์ พอร์ต เซอร์วิส สมุทรปราการ",
        ],
        "items": [
            ("ค่าบริการเดินพิธีการศุลกากรขาเข้า (ใบขนสินค้าเลขที่ A026)", 3200.00),
            ("ค่าธรรมเนียมยกตู้สินค้าและลานจอดท่าเรือ (THC / Lift-On)", 4850.00),
            ("ค่าบริการจัดเก็บสินค้าในคลังควบคุมความชื้น (รายพาเลท/เดือน)", 1650.00),
            ("ค่าบริการหยิบ-แพ็ค-ติดฉลากบาร์โค้ดพัสดุอีคอมเมิร์ซ (250 ออเดอร์)", 2750.00),
            ("ค่าประกันภัยการขนส่งสินค้าทางทะเลและทางบก (All Risks)", 1980.00),
            ("ค่าบรรจุภัณฑ์กล่องกันกระแทกและฟิล์มยืดพันพาเลทอุตสาหกรรม", 840.00),
        ],
    },
    {
        "stores": [
            "บริษัท สุริยะคลีนพาวเวอร์ แอนด์ อีวี ชาร์จเจอร์ จำกัด",
            "ศูนย์บริการติดตั้งโซลาร์รูฟท็อปและระบบกักเก็บพลังงาน นนทบุรี",
            "หจก. อีโคกริด วิศวกรรมไฟฟ้าและเครื่องอัดประจุยานยนต์ไฟฟ้า",
        ],
        "items": [
            ("แผงโซลาร์เซลล์ชนิดโมโนคริสตัลไลน์ N-Type 585W (ชุดละ 4 แผง)", 11800.00),
            ("เครื่องอัดประจุยานยนต์ไฟฟ้า Wallbox AC 7.4kW พร้อมสาย Type 2", 18900.00),
            ("ค่าบริการล้างแผงโซลาร์เซลล์และตรวจวัดค่าความต้านทานฉนวน (10 kW)", 2800.00),
            ("ตู้คอมไบเนอร์บ็อกซ์พร้อมอุปกรณ์ป้องกันไฟกระชาก DC Surge 1000V", 3650.00),
            ("ค่าตรวจสอบระบบขนานไฟและยื่นคำขออนุญาตเชื่อมต่อโครงข่าย กฟภ./กฟน.", 4500.00),
            ("สายไฟโซลาร์ PV1-F ขนาด 6 ตร.มม. ทนรังสียูวี (ความยาว 50 เมตร)", 2150.00),
        ],
    },
    {
        "stores": [
            "โรงพยาบาลสัตว์ปทุมวัน-อารีย์ เวชศาสตร์สัตว์เลี้ยง 24 ชั่วโมง",
            "คลินิกสัตวแพทย์ล้านนาแคร์และห้องปฏิบัติการตรวจเลือดสัตว์เลี้ยง",
            "ศูนย์เวชกรรมและศัลยกรรมสัตว์เลี้ยงธนบุรี เพ็ท ฮอสพิทัล",
        ],
        "items": [
            ("ค่าตรวจสุขภาพทั่วไป ฟังเสียงปอด-หัวใจ และชั่งน้ำหนักสัตว์เลี้ยง", 350.00),
            ("วัคซีนรวมป้องกันโรคพิษสุนัขบ้าและโรคลำไส้อักเสบ (พร้อมสมุดวัคซีน)", 680.00),
            ("ค่าตรวจความสมบูรณ์ของเม็ดเลือด (CBC) และค่าเอนไซม์ตับ-ไต (Chem)", 1250.00),
            ("ค่าบริการเอกซเรย์ดิจิทัลช่องอกและช่องท้องจำนวน ๒ ท่า (Digital X-Ray)", 1400.00),
            ("ยาป้องกันพยาธิหนอนหัวใจและเห็บหมัดชนิดเคี้ยวสำหรับสุนัข (1 กล่อง)", 890.00),
            ("ค่าบริการขูดหินปูนด้วยคลื่นอัลตราโซนิกและขัดเคลือบฟันสัตว์เลี้ยง", 2400.00),
        ],
    },
    {
        "stores": [
            "ศูนย์บริการติดตั้งโซลาร์รูฟท็อปและสถานีชาร์จรถยนต์ไฟฟ้า ปทุมธานี",
            "บริษัท บูรพาคลีนเอ็นเนอร์จีและระบบกักเก็บพลังงานแบตเตอรี่ จำกัด",
            "ศูนย์ซ่อมบำรุงอินเวอร์เตอร์และสถานีอัดประจุไฟฟ้าด่วน ลาดกระบัง",
        ],
        "items": [
            ("แผงโซลาร์เซลล์ชนิดโมโนคริสตัลไลน์ N-Type กำลังผลิต 585 วัตต์ (Tier 1)", 3850.00),
            ("เครื่องแปลงกระแสไฟฟ้าไฮบริดอินเวอร์เตอร์ 10 กิโลวัตต์ 3 เฟส (รับประกัน 10 ปี)", 42500.00),
            ("ค่าบริการติดตั้งเครื่องอัดประจุยานยนต์ไฟฟ้า Wallbox 7.4 กิโลวัตต์ พร้อมเดินสายเมน", 9500.00),
            ("ค่าบริการยื่นขออนุญาตขนานไฟฟ้าและตรวจรับรองระบบวิศวกรไฟฟ้า (กฟน./กฟภ.)", 4800.00),
            ("บริการล้างแผงโซลาร์เซลล์ด้วยน้ำปราศจากแร่ธาตุและตรวจวัดภาพถ่ายความร้อน", 2200.00),
            ("อุปกรณ์ป้องกันไฟกระชาก (SPD Type II) และเบรกเกอร์กระแสตรง DC 1000V", 1650.00),
        ],
    },
    {
        "stores": [
            "บริษัท ศรีราชา คูลเชน โลจิสติกส์และคลังสินค้าควบคุมอุณหภูมิ จำกัด",
            "ศูนย์กระจายสินค้าและพิธีการศุลกากรอิเล็กทรอนิกส์ แหลมฉบัง",
            "คลังสินค้าทัณฑ์บนและบริการจัดส่งด่วนควบคุมความเย็น บางนา-ตราด",
        ],
        "items": [
            ("ค่าเช่าพื้นที่คลังสินค้าควบคุมอุณหภูมิ ๒-๘ องศาเซลเซียส (ต่อพาเลท/สัปดาห์)", 850.00),
            ("ค่าบริการเดินพิธีการศุลกากรขาออกอิเล็กทรอนิกส์ (e-Customs Paperless)", 1800.00),
            ("ค่าขนส่งตู้คอนเทนเนอร์ห้องเย็น 20 ฟุต เส้นทางท่าเรือแหลมฉบัง-กรุงเทพฯ", 6400.00),
            ("ค่าบริการบรรจุหีบห่อกันกระแทกและติดฉลากบาร์โค้ดมาตรฐาน GS1 (100 กล่อง)", 1250.00),
            ("ค่าเช่าเครื่องบันทึกอุณหภูมิแบบดิจิทัลพร้อมรายงานกราฟ PDF (Data Logger)", 420.00),
            ("ค่าบริการตรวจปล่อยสินค้าและออกใบรับรองถิ่นกำเนิดสินค้า (Form D / CO)", 950.00),
        ],
    },
    {
        "stores": [
            "ห้องปฏิบัติการสอบเทียบและทดสอบสิ่งแวดล้อม สยามแล็บ (ISO/IEC 17025)",
            "ศูนย์ตรวจวิเคราะห์คุณภาพน้ำ อากาศ และความปลอดภัยอุตสาหกรรม ระยอง",
            "สถาบันทดสอบวัสดุวิศวกรรมและสอบเทียบเครื่องมือวัดความเที่ยงตรงสูง ปทุมธานี",
        ],
        "items": [
            ("ค่าบริการตรวจวิเคราะห์คุณภาพน้ำทิ้งอุตสาหกรรม (BOD, COD, TSS, pH)", 2850.00),
            ("ค่าสอบเทียบเครื่องชั่งวิเคราะห์ความละเอียด 0.1 มก. พร้อมใบรับรอง ISO 17025", 1950.00),
            ("ค่าตรวจวัดฝุ่นละอองขนาดเล็ก PM2.5/PM10 และก๊าซในสถานประกอบการ (4 จุด)", 4500.00),
            ("ค่าบริการตรวจสอบและรับรองความปลอดภัยระบบไฟฟ้าประจำปีโดยสามัญวิศวกร", 6800.00),
            ("ค่าสอบเทียบหัววัดอุณหภูมิและความชื้นสัมพัทธ์ห้องคลีนรูม (Thermo-Hygrometer)", 1450.00),
            ("ค่าทดสอบกำลังอัดแท่งคอนกรีตทรงกระบอกอายุ ๒๘ วัน จำนวน ๓ ก้อน (มยผ.)", 1200.00),
        ],
    },
    {
        "stores": [
            "โรงพิมพ์ออฟเซ็ตและบรรจุภัณฑ์กระดาษคราฟท์ สยามพริ้นท์แพ็ค จำกัด",
            "ศูนย์พิมพ์ดิจิทัล ป้ายไวนิล และฉลากสติกเกอร์บาร์โค้ด พระราม ๒",
            "บริษัท บูรพาบรรจุภัณฑ์ลูกฟูกและงานพิมพ์สี่สีระบบออฟเซ็ต จำกัด",
        ],
        "items": [
            ("กล่องกระดาษลูกฟูก 5 ชั้น พิมพ์เฟล็กโซ 2 สี ขนาด 40x30x25 ซม. (100 ใบ)", 2450.00),
            ("งานพิมพ์ใบปลิวและแผ่นพับกระดาษอาร์ตมัน 160 แกรม พิมพ์ 4 สีสองหน้า (500 ใบ)", 1680.00),
            ("สติกเกอร์พีพีกันน้ำพิมพ์ฉลากสินค้าและบาร์โค้ดแบบม้วน (2,000 ดวง)", 1350.00),
            ("ค่าทำแม่พิมพ์ไดคัทและบล็อกปั๊มนูนฟอยล์ทองสำหรับบรรจุภัณฑ์อาหาร", 2900.00),
            ("ป้ายไวนิลอิงค์เจ็ตความละเอียดสูงพร้อมพับขอบตอกตาไก่ (ขนาด 3.0 x 1.2 เมตร)", 720.00),
            ("สมุดใบกำกับภาษีและใบเสร็จรับเงินแบบมีสำเนาเคมีในตัว 3 ชั้น (20 เล่ม)", 1850.00),
        ],
    },
    {
        "stores": [
            "บริษัท อันดามัน มารีน เฟรท แอนด์ ชิปปิ้ง เอเจนซี จำกัด",
            "สำนักงานตัวแทนออกของและขนส่งสินค้าทางทะเล ท่าเรือกรุงเทพ",
            "ศูนย์บริการเอกสารใบตราส่งสินค้าทางเรือและประกันภัยทางทะเล สมุทรปราการ",
        ],
        "items": [
            ("ค่าธรรมเนียมออกใบตราส่งสินค้าทางเรือ (Bill of Lading / B/L Fee)", 1500.00),
            ("ค่าบริการตรวจปล่อยสินค้าขาเข้าและจัดทำใบขนสินค้าศุลกากร (Import Entry)", 2200.00),
            ("ค่ายกตู้คอนเทนเนอร์หนัก-เปล่าและค่าภาระหน้าท่า (THC 20' Dry Container)", 3400.00),
            ("ค่าบริการส่งข้อมูลบัญชีสินค้าล่วงหน้าทางอิเล็กทรอนิกส์ (e-Manifest)", 650.00),
            ("ค่าเบี้ยประกันภัยขนส่งสินค้าทางทะเลคุ้มครองความเสี่ยงภัยทุกชนิด (All Risks)", 1980.00),
            ("ค่าบริการหัวลากตู้สินค้าจากท่าเรือคลองเตยส่งมอบคลังสินค้าจังหวัดปทุมธานี", 4800.00),
        ],
    },
    {
        "stores": [
            "โรงพยาบาลสัตว์เฉพาะทางสุขุมวิท-ทองหล่อ และศูนย์ตรวจแล็บสัตวแพทย์",
            "คลินิกสัตวแพทย์ล้านนาแคร์ ตรวจสุขภาพและผ่าตัดสัตว์เลี้ยง เชียงใหม่",
            "ศูนย์เวชศาสตร์ฟื้นฟูสัตว์เลี้ยงและวัคซีนมาตรฐานสากล บางนา",
        ],
        "items": [
            ("ค่าตรวจสุขภาพพื้นฐานและตรวจความสมบูรณ์เม็ดเลือดสุนัข/แมว (CBC + Blood Chem)", 950.00),
            ("ค่าวัคซีนรวมป้องกันโรคติดต่อ ๕ โรค และวัคซีนพิษสุนัขบ้าพร้อมสมุดรับรอง", 480.00),
            ("ค่าถ่ายภาพรังสีเอกซเรย์ระบบดิจิทัลช่องอกและช่องท้อง ๒ ท่า (Digital X-Ray)", 1200.00),
            ("ค่าบริการฝังไมโครชิปมาตรฐาน ISO 11784 พร้อมขึ้นทะเบียนสัตว์เลี้ยงดิจิทัล", 650.00),
            ("ค่ายาหยอดป้องกันเห็บหมัดและพยาธิหนอนหัวใจชนิดรายเดือน (ขนาดกลาง)", 420.00),
            ("ค่าบริการขูดหินปูนด้วยเครื่องอัลตราโซนิกและขัดเคลือบฟันสัตว์เลี้ยง", 2400.00),
        ],
    },
    {
        "stores": [
            "บริษัท บูรพา พรีซิชั่น ซีเอ็นซี แอนด์ โรโบติกส์ จำกัด (นิคมอุตสาหกรรมอมตะ)",
            "ศูนย์วิศวกรรมกลึงโลหะความเที่ยงตรงสูงและระบบอัตโนมัติในโรงงาน ชลบุรี",
            "ห้างหุ้นส่วนจำกัด สยามทูลลิ่ง แอนด์ อินดัสเทรียล ออโตเมชัน สมุทรปราการ",
        ],
        "items": [
            ("งานกัดชิ้นส่วนอะลูมิเนียมอัลลอยด์ AL6061 ด้วยเครื่อง CNC 5 แกน (Tolerance ±0.02 มม.)", 3850.00),
            ("ชุดเซ็นเซอร์วัดระยะแบบเลเซอร์อุตสาหกรรม IP67 พร้อมสายสัญญาณ RS-485", 4600.00),
            ("ค่าบริการสอบเทียบแขนกลอุตสาหกรรม 6 แกน และอัปเดตเฟิร์มแวร์ตู้ควบคุม PLC", 5900.00),
            ("ตลับลูกปืนเม็ดกลมร่องลึกความเร็วรอบสูงและชุดซีลกันฝุ่นมาตรฐาน JIS (4 ชุด)", 1720.00),
            ("ดอกเอ็นมิลคาร์ไบด์เคลือบไทเทเนียมขนาด 10 มม. 4 ฟัน สำหรับกัดเหล็กชุบแข็ง", 1480.00),
            ("ค่าบริการชุบแข็งผิวโลหะแบบอโนไดซ์สีดำด้านและตรวจวัดความหนาชั้นผิวด้วยเครื่อง CMM", 2150.00),
        ],
    },
]

THAI_STORES = [s for dom in THAI_RECEIPT_DOMAINS for s in dom["stores"]]
THAI_ITEMS = [it for dom in THAI_RECEIPT_DOMAINS for it in dom["items"]]

THAI_HOSPITALS = [
    "โรงพยาบาลเฉพาะทางเวชศาสตร์ฟื้นฟู ปทุมวัน",
    "คลินิกเวชกรรมสุขใจ การแพทย์และแล็บ",
    "ร้านขายยาเภสัชกรล้านนา เวชภัณฑ์",
    "ศูนย์การแพทย์ปฐมภูมิธนบุรี-บางกอกน้อย",
    "โรงพยาบาลทั่วไปศรีนครินทร์ เวชระเบียนผู้ป่วยนอก",
    "โรงพยาบาลชุมชนนครพิงค์ แผนกตรวจโรคทั่วไป",
    "คลินิกเฉพาะทางอายุรกรรมและหัวใจ ลาดพร้าว",
    "ศูนย์สุขภาพชุมชนอันดามัน-ภูเก็ต แผนกผู้ป่วยนอก",
    "โรงพยาบาลส่งเสริมสุขภาพตำบลบางเขน งานเวชกรรม",
    "โรงพยาบาลชุมชนแม่ริม กลุ่มงานเภสัชกรรมและเวชภัณฑ์",
    "คลินิกเวชกรรมเฉพาะทางโรคระบบทางเดินหายใจ รังสิต",
    "โรงพยาบาลชุมชนสันทราย กลุ่มงานเวชกรรมฟื้นฟูและกายภาพบำบัด",
    "ศูนย์บริการสาธารณสุขบางนา แผนกตรวจสุขภาพและวัคซีนผู้ใหญ่",
]

THAI_DENTAL_CLINICS = [
    "คลินิกทันตกรรมบางกอกสไมล์ สาขาลาดพร้าว",
    "ศูนย์ทันตกรรมเฉพาะทางปิ่นเกล้าและรากฟันเทียม",
    "คลินิกทันตกรรมอารีย์เดนทัลแคร์",
    "ศูนย์ทันตกรรมดิจิทัลสยาม-ปทุมวัน",
    "คลินิกทันตกรรมครอบครัวสุขุมวิท",
]

THAI_EYE_CLINICS = [
    "ศูนย์จักษุและวัดสายตาทัศนมาตร ปทุมวัน",
    "คลินิกเฉพาะทางจักษุวิทยาและเลนส์สายตา อารีย์",
    "ศูนย์ตรวจวัดสายตาและต้อกระจก รัชดาวิชัน",
    "คลินิกจักษุแพทย์และทัศนมาตรครอบครัว บางนา",
]

THAI_DIAGNOSES = [
    ("J02.9 คอหอยอักเสบเฉียบพลัน มีไข้ต่ำและเจ็บคอ ๒ วัน", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("K29.7 กระเพาะอาหารอักเสบ ปวดจุกแน่นลิ้นปี่หลังอาหาร", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("J30.4 โรคจมูกอักเสบจากภูมิแพ้ จามคัดจมูกช่วงเช้า", "แพ้ยากลุ่ม Penicillin (ผื่นคัน)"),
    ("M54.5 อาการปวดกล้ามเนื้อหลังส่วนล่างจากการทำงาน", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("R51 อาการปวดศีรษะจากความเครียดและพักผ่อนน้อย", "แพ้ยา Aspirin และกลุ่ม NSAIDs"),
    ("E11.9 เบาหวานชนิดที่ ๒ ควบคุมระดับน้ำตาลได้ตามเกณฑ์ นัดติดตามผล", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("I10 ความดันโลหิตสูงระยะเริ่มต้น ไม่มีภาวะแทรกซ้อน", "แพ้ยากลุ่ม Sulfa (ลมพิษ)"),
    ("H10.1 เยื่อบุตาอักเสบจากภูมิแพ้ มีอาการคันตาและน้ำตาไหล", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("E78.5 ภาวะไขมันในเลือดสูง ควบคุมอาหารและออกกำลังกายร่วมกับยา", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("L23.9 ผื่นผิวหนังอักเสบจากการสัมผัส มีผื่นแดงคันบริเวณแขนทั้งสองข้าง", "แพ้ยากลุ่ม Amoxicillin (ผื่นลมพิษ)"),
    ("K21.9 โรคกรดไหลย้อน มีอาการแสบร้อนกลางอกหลังรับประทานอาหารมื้อเย็น", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("N39.0 การติดเชื้อทางเดินปัสสาวะส่วนล่าง มีอาการปัสสาวะแสบขัด ๒ วัน", "ปฏิเสธประวัติแพ้ยา (NKDA)"),
    ("H81.1 อาการเวียนศีรษะบ้านหมุนเมื่อเปลี่ยนท่าทาง ไม่มีอาการอ่อนแรง", "แพ้ยากลุ่ม Ibuprofen (ตาบวม)"),
]

THAI_MEDICATIONS = [
    ("Paracetamol 500 mg", "รับประทานครั้งละ 1 เม็ด ทุก 4-6 ชั่วโมง เวลาปวดหรือมีไข้", "20 เม็ด"),
    ("Cetirizine 10 mg", "รับประทานครั้งละ 1 เม็ด วันละ 1 ครั้ง ก่อนนอน", "10 เม็ด"),
    ("Omeprazole 20 mg", "รับประทานครั้งละ 1 แคปซูล วันละ 1 ครั้ง ก่อนอาหารเช้า 30 นาที", "14 แคปซูล"),
    ("ORS ผงเกลือแร่", "ละลายน้ำสุกที่เย็นแล้ว 1 ซอง จิบแทนน้ำบ่อยๆ เมื่ออ่อนเพลีย", "5 ซอง"),
    ("Orphenadrine + Paracetamol", "รับประทานครั้งละ 1 เม็ด วันละ 3 ครั้ง หลังอาหาร เช้า-กลางวัน-เย็น", "15 เม็ด"),
    ("น้ำเกลือล้างจมูก 0.9% NSS 250 ml", "ใช้ล้างโพรงจมูกวันละ 2 ครั้ง เช้า-เย็น", "1 ขวด"),
    ("Amlodipine 5 mg", "รับประทานครั้งละ 1 เม็ด วันละ 1 ครั้ง หลังอาหารเช้า", "30 เม็ด"),
    ("Metformin 500 mg", "รับประทานครั้งละ 1 เม็ด วันละ 2 ครั้ง พร้อมอาหาร เช้า-เย็น", "60 เม็ด"),
    ("Simvastatin 20 mg", "รับประทานครั้งละ 1 เม็ด วันละ 1 ครั้ง ก่อนนอน", "30 เม็ด"),
    ("Artificial Tears 0.3% (น้ำตาเทียม)", "หยอดตาครั้งละ 1-2 หยด วันละ 4 ครั้ง หรือเมื่อรู้สึกเคืองตา", "1 ขวด"),
    ("Triamcinolone Cream 0.1% (15 g)", "ทาบางๆ บริเวณที่มีผื่นคันวันละ 2 ครั้ง เช้า-เย็น หลังอาบน้ำ", "1 หลอด"),
    ("Alginate Suspension (ยาน้ำลดกรดไหลย้อน)", "รับประทานครั้งละ 10 มล. หลังอาหารและก่อนนอน เขย่าขวดก่อนใช้", "1 ขวด"),
    ("Betahistine 16 mg", "รับประทานครั้งละ 1 เม็ด วันละ 3 ครั้ง หลังอาหาร เพื่อลดอาการเวียนศีรษะ", "15 เม็ด"),
    ("Vitamin B Complex (วิตามินบีรวม)", "รับประทานครั้งละ 1 เม็ด วันละ 1 ครั้ง หลังอาหารเช้า", "30 เม็ด"),
]

THAI_CARRIERS = [
    ("สยามเอ็กซ์เพรส พาร์เซล (SiamExpress EMS ด่วนพิเศษ)", "HUB-BKK-04", "พญาไท-จตุจักร"),
    ("อันดามัน โลจิสติกส์ วันเดย์ (Andaman Next-Day)", "HUB-CNX-02", "เมืองเชียงใหม่-สุเทพ"),
    ("บูรพาสปีด ขนส่งด่วนทั่วไทย (Burapha Speed)", "HUB-KKC-01", "เมืองขอนแก่น-มิตรภาพ"),
    ("ดิจิทัลโพสต์ โซลูชันส์ (DigitalPost Track)", "HUB-BKK-09", "คลองเตย-สุขุมวิท"),
    ("ล้านนาคาร์โก้ คูลเชน (Lanna Cold-Chain Express)", "HUB-RYG-03", "มาบตาพุด-เมืองระยอง"),
    ("เจ้าพระยาเฟรท โลจิสติกส์ (ChaoPhraya Freight)", "HUB-AYT-05", "พระนครศรีอยุธยา-โรจนะ"),
    ("อีสานด่วน พาร์เซล ฮับ (IsanDuan Parcel Hub)", "HUB-UDN-06", "เมืองอุดรธานี-โพศรี"),
    ("ทักษิณเอ็กซ์เพรส คาร์โก้ (Thaksin Express Cargo)", "HUB-HDY-07", "หาดใหญ่-กาญจนวนิช"),
]

THAI_DELIVERY_NOTES = [
    "กรุณาโทรแจ้งผู้รับล่วงหน้าก่อนนำจ่าย 15 นาที ห้ามวางตากแดด",
    "ฝากพัสดุไว้ที่ห้องนิติบุคคล อาคาร B ชั้น 1 พร้อมถ่ายรูปหลักฐาน",
    "ระวังสินค้าอิเล็กทรอนิกส์แตกหักง่าย ห้ามโยนหรือวางทับซ้อน",
    "ส่งเฉพาะในเวลาทำการ 09:00-17:30 น. ผู้รับลงชื่อด้วยตนเอง",
    "เอกสารทางราชการสำคัญ ห้ามเปียกน้ำและห้ามพับงอ กรุณานำส่งชั้น ๔",
    "สินค้าควบคุมอุณหภูมิ ๒-๘ องศาเซลเซียส กรุณานำส่งแผนกเภสัชกรรมทันที",
    "พัสดุเก็บเงินปลายทาง (COD) กรุณาตรวจสอบสลิปโอนเงินพร้อมเพย์ก่อนมอบสินค้า",
    "อุปกรณ์ห้องปฏิบัติการสอบเทียบความเที่ยงตรงสูง กรุณาวางตั้งตรงตามลูกศรด้านข้างกล่อง",
]

THAI_FINANCIAL_ACCOUNTS = [
    ("5101-01", "ค่าเช่าเครื่องแม่ข่ายคลาวด์และพื้นที่จัดเก็บข้อมูล"),
    ("5102-04", "ค่าบำรุงรักษาระบบรักษาความปลอดภัยไซเบอร์ (SOC)"),
    ("5201-02", "เงินเดือนและค่าตอบแทนวิศวกรข้อมูลประจำโครงการ"),
    ("5203-07", "ค่าธรรมเนียมตรวจสอบบัญชีและที่ปรึกษากฎหมาย"),
    ("5301-05", "ค่าวัสดุสำนักงานและครุภัณฑ์คอมพิวเตอร์"),
    ("5402-03", "ค่าขนส่งพัสดุและกระจายสินค้าส่วนภูมิภาค"),
    ("5501-09", "ค่าไฟฟ้าและระบบทำความเย็นห้องปฏิบัติการเซิร์ฟเวอร์"),
    ("5503-11", "ค่าบำรุงรักษาเครื่องสำรองไฟและระบบดับเพลิงอัตโนมัติ"),
    ("5601-06", "ค่าฝึกอบรมและพัฒนาทักษะด้านปัญญาประดิษฐ์บุคลากร"),
    ("5604-08", "ค่าลิขสิทธิ์ซอฟต์แวร์บัญชีและระบบจัดเก็บเอกสารอิเล็กทรอนิกส์"),
    ("5701-02", "ค่าบริการเช่าวงจรสื่อสารใยแก้วนำแสงสำรองระหว่างสาขา"),
    ("5705-10", "ค่าสอบเทียบเครื่องมือวัดและรับรองมาตรฐานระบบ ISO/IEC 27001"),
    ("5801-03", "ค่าบริการประกันภัยความเสี่ยงทางไซเบอร์และทรัพย์สินสำนักงาน"),
    ("5804-12", "ค่าธรรมเนียมยื่นแบบแสดงรายการภาษีและอากรแสตมป์อิเล็กทรอนิกส์"),
    ("5901-04", "ค่าบริการพิธีการศุลกากรและค่าธรรมเนียมท่าเรือขนส่งสินค้าระหว่างประเทศ"),
    ("5903-08", "ค่าเช่าพื้นที่คลังสินค้าอัจฉริยะและบริการจัดการคำสั่งซื้ออีคอมเมิร์ซ"),
    ("5906-15", "ค่าธรรมเนียมต่ออายุใบอนุญาตประกอบกิจการและเครื่องหมายรับรอง มอก."),
    ("5910-02", "ค่าบริการจัดเก็บและทำลายเอกสารความลับทางธุรกิจตามมาตรฐาน PDPA"),
    ("5912-07", "ค่าบำรุงรักษาระบบผลิตไฟฟ้าพลังงานแสงอาทิตย์และอินเวอร์เตอร์อาคาร"),
    ("5915-09", "ค่าใช้จ่ายในการวิจัยทดสอบแบบจำลองการรู้จำอักขระและลายมือภาษาไทย"),
    ("5918-04", "ค่าบริการแปลงเอกสารจดหมายเหตุและแบบฟอร์มราชการเป็นข้อมูลดิจิทัล"),
    ("5920-11", "ค่าตรวจสอบเจาะระบบและรับรองสถาปัตยกรรมความปลอดภัย Zero-Trust"),
    ("5922-06", "ค่าบำรุงรักษาสถานีอัดประจุยานยนต์ไฟฟ้าและระบบวัดพลังงานอัจฉริยะ"),
    ("5925-03", "ค่าบริการจัดทำฐานข้อมูลคำศัพท์ภาษาถิ่นและระบบรู้จำเสียงพูดภาษาไทย"),
    ("5928-01", "ค่าบริการสอบเทียบเครื่องตรวจวัดฝุ่นละอองขนาดเล็กและคุณภาพอากาศอาคาร"),
    ("5930-05", "ค่าธรรมเนียมต่ออายุใบรับรองมาตรฐานความปลอดภัยข้อมูลคลาวด์ภาครัฐ"),
    ("5932-08", "ค่าใช้จ่ายในการจัดทำเอกสารคู่มือปฏิบัติงานและชุดข้อมูลทดสอบระบบ OCR"),
    ("5935-12", "ค่าบริการเชื่อมต่อระบบใบกำกับภาษีอิเล็กทรอนิกส์ (e-Tax Invoice & e-Receipt)"),
    ("5938-04", "ค่าบริการสอบเทียบเครื่องมือวัดและตรวจวิเคราะห์สิ่งแวดล้อมมาตรฐาน ISO/IEC 17025"),
    ("5940-09", "ค่าเช่าพื้นที่คลังสินค้าควบคุมอุณหภูมิและบริการขนส่งสินค้าคูลเชน"),
    ("5942-14", "ค่าธรรมเนียมยื่นแบบแสดงรายการข้อมูลประจำปี (แบบ 56-1) และค่าสอบทานงบการเงิน"),
    ("5945-06", "ค่าจัดพิมพ์บรรจุภัณฑ์กระดาษลูกฟูก ฉลากบาร์โค้ด และแบบฟอร์มใบกำกับภาษี"),
    ("5948-11", "ค่าระวางขนส่งสินค้าทางทะเล ค่าธรรมเนียมใบตราส่ง (B/L) และพิธีการศุลกากร"),
    ("5950-03", "ค่าบำรุงรักษาเครื่องจักรกล CNC แขนกลอุตสาหกรรม และระบบควบคุมอัตโนมัติ PLC"),
    ("5952-08", "ค่าตรวจวัดความเที่ยงตรงชิ้นงานด้วยเครื่อง CMM และค่าสอบเทียบเครื่องมือวัด"),
    ("5955-14", "ค่าธรรมเนียมขอรับรองมาตรฐานผลิตภัณฑ์อุตสาหกรรม (มอก.) และระบบคุณภาพ ISO 9001"),
    ("5958-02", "ค่าบริการตรวจสุขภาพประจำปี เวชศาสตร์อาชีวอนามัย และประกันสุขภาพกลุ่มพนักงาน"),
    ("5960-07", "ค่าใช้จ่ายในการวิจัยและพัฒนาชุดข้อมูลเสียงพูดภาษาไทยและระบบอ่านลายมือ OCR"),
]

THAI_NAMES = [
    "นายกิตติพงศ์ วัฒนากุล", "นางสาวพิมพ์ชนก ศรีสุวรรณ", "นายธนภัทร เจริญสุข",
    "ดร.ชญานิศ รัตนโชติ", "นางสาวณัฐธิดา วงศ์สวัสดิ์", "นายศุภณัฐ พงษ์ไพบูลย์",
    "นางกมลวรรณ ทองดี", "นายพีรพัฒน์ อัครเดช", "นางสาววรัญญา จันทร์เพ็ญ",
    "นายณัฐพล อภิวัฒนากูล", "นางสาวกัญญารัตน์ ภูริปัญญา", "ผศ.ดร.ธีรยุทธ วงศ์สุวรรณ",
    "นายปุญญพัฒน์ เศรษฐภักดี", "นางสาวฐิติมา กฤษณามระ", "นายฤทธิรงค์ บุญญฤทธิ์",
    "นางสาวปภาวรินทร์ ลิ้มเจริญ", "นายวชิรวิชญ์ สุขสมบูรณ์", "นางชุติกาญจน์ พิพัฒน์พงศ์",
    "นายเอกลักษณ์ ศิริวัฒน์", "นางสาวอภิญญา นาคประเสริฐ", "นายภานุพงศ์ ดำรงค์เดช",
    "นายจิรภัทร กิตติธรกุล", "นางสาวแพรวา สุวรรณโชติ", "รศ.ดร.พัชรินทร์ ธนากูล",
    "นายสรวิชญ์ บุญประเสริฐ",
]

THAI_STREETS = [
    "๑๒๘/๔๕ ถนนพหลโยธิน แขวงสามเสนใน เขตพญาไท กรุงเทพฯ ๑๐๔๐๐",
    "99 หมู่ 4 ต.สุเทพ อ.เมืองเชียงใหม่ จ.เชียงใหม่ 50200",
    "452/9 ถ.มิตรภาพ ต.ในเมือง อ.เมืองขอนแก่น จ.ขอนแก่น 40000",
    "88 อาคารดิจิทัลพาร์ค ชั้น 14 ถ.สุขุมวิท เขตคลองเตย กทม. 10110",
    "215/18 ถ.กาญจนวนิช ต.หาดใหญ่ อ.หาดใหญ่ จ.สงขลา 90110",
    "๗๗ หมู่ ๓ ต.เสม็ด อ.เมืองชลบุรี จ.ชลบุรี ๒๐๐๐๐",
    "310/2 ถ.ราชดำเนิน ต.พระปฐมเจดีย์ อ.เมืองนครปฐม จ.นครปฐม 73000",
    "54 ซ.ลาดพร้าว 71 แขวงสะพานสอง เขตวังทองหลาง กรุงเทพมหานคร 10310",
    "๑๘๙/๑๒ ถ.สุขุมวิท ต.เนินพระ อ.เมืองระยอง จ.ระยอง ๒๑๐๐๐",
    "64/3 ถ.เพชรเกษม ต.หัวหิน อ.หัวหิน จ.ประจวบคีรีขันธ์ 77110",
    "27/6 ถ.โรจนะ ต.คานหาม อ.อุทัย จ.พระนครศรีอยุธยา 13210",
    "๑๐๕/๘ ถ.เทพกระษัตรี ต.ตลาดใหญ่ อ.เมืองภูเก็ต จ.ภูเก็ต ๘๓๐๐๐",
    "319/4 ถ.โพศรี ต.หมากแข้ง อ.เมืองอุดรธานี จ.อุดรธานี 41000",
    "๒๔๕/๑๐ ถ.สุรนารายณ์ ต.ในเมือง อ.เมืองนครราชสีมา จ.นครราชสีมา ๓๐๐๐๐",
]

THAI_HANDWRITING_SENTENCES = [
    "การตรวจสอบสิทธิ์และการเข้ารหัสข้อมูลช่วยให้ระบบคลาวด์ปลอดภัยจากการโจมตี",
    "กรุณานำส่งเอกสารใบเสร็จรับเงินและใบกำกับภาษีก่อนวันที่ ๒๕ ธันวาคม ๒๕๖๙",
    "ผู้เชี่ยวชาญด้านความมั่นคงปลอดภัยไซเบอร์ตรวจพบช่องโหว่ระดับวิกฤตในระบบเครือข่าย",
    "แบบจำลองภาษาขนาดใหญ่สำหรับภาษาไทยต้องเข้าใจวรรณยุกต์และสระลอยอย่างแม่นยำ",
    "บันทึกการประชุมคณะกรรมการตรวจสอบคุณภาพข้อมูลประจำสัปดาห์ ครั้งที่ ๑๔/๒๕๖๙",
    "การค้นคืนข้อมูลแบบผสมผสานระหว่างเวกเตอร์และคำสำคัญช่วยลดอาการหลอนของโมเดล",
    "โปรดตรวจสอบรหัสอ้างอิงธุรกรรม TR-2026-88419 ก่อนอนุมัติการโอนเงินทุกครั้ง",
    "หมายเหตุ: เอกสารฉบับนี้ใช้สำหรับการทดสอบระบบอ่านลายมือชื่อและข้อความภาษาไทย",
    "ผลการตรวจวัดประสิทธิภาพการแปลงเสียงพูดภาษาไทยเป็นข้อความได้ความแม่นยำร้อยละ ๙๖.๔",
    "แจ้งซ่อมอุปกรณ์เครือข่ายสวิตช์ชั้น ๓ ห้องเซิร์ฟเวอร์ อาคารปฏิบัติการกลาง",
    "โครงการพัฒนาคลังข้อมูลเปิดเพื่อการวิจัยและพัฒนาปัญญาประดิษฐ์เชิงพาณิชย์",
    "ได้รับพัสดุเรียบร้อยแล้ว สภาพกล่องสมบูรณ์ ผู้รับปลายทางลงชื่อกำกับไว้เป็นหลักฐาน",
    "ตามระเบียบสำนักนายกรัฐมนตรีว่าด้วยงานสารบรรณ พ.ศ. ๒๕๒๖ และที่แก้ไขเพิ่มเติม",
    "ขออนุมัติเบิกจ่ายค่าจัดซื้อครุภัณฑ์คอมพิวเตอร์ตามใบเสนอราคาเลขที่ QT-2569-0412",
    "ผู้ป่วยนัดตรวจติดตามอาการแผนกอายุรกรรม เวลา ๐๙.๓๐ น. กรุณางดน้ำและอาหาร ๘ ชั่วโมง",
    "สัญญาอนุญาตแบบเปิด เช่น Apache-2.0, MIT และ CC0-1.0 อนุญาตให้ใช้เชิงพาณิชย์ได้",
    "คำเตือน: ห้ามบันทึกกุญแจลับหรือข้อมูลส่วนบุคคลตามกฎหมาย PDPA ลงในคลังข้อมูลสาธารณะ",
    "ระบบคัดแยกเอกสารราชกิจจานุเบกษาสามารถดึงเลขมาตราและวันที่มีผลบังคับใช้ได้อัตโนมัติ",
    "ตรวจสอบความถูกต้องของพยัญชนะและเครื่องหมายพิเศษ เช่น ญ ฐ ฎ ฏ ฤ ฯลฯ และไม้ไต่คู้ (◌็)",
    "ใบส่งสินค้าชั่วคราว เลขที่ DO-69-1084 คลังสินค้าบางนา ตรวจนับครบถ้วนจำนวน ๑๒ ลัง",
    "สรุปรายงานงบประมาณประจำปีงบประมาณ ๒๕๖๙ หมวดค่าตอบแทน ใช้สอย และวัสดุสำนักงาน",
    "คำร้องขอเปลี่ยนแปลงที่อยู่จัดส่งเอกสารทางไปรษณีย์ลงทะเบียนตอบรับภายใน ๕ วันทำการ",
    "บันทึกคำให้การและหลักฐานประกอบการพิจารณาอนุญาตประกอบกิจการคลังข้อมูลดิจิทัล",
    "การประเมินอัตราความผิดพลาดระดับอักขระ (CER) บนชุดข้อมูลลายมือเขียนภาษาไทยแบบอิสระ",
    "รายการโอนเงินผ่านพร้อมเพย์สำเร็จ ยอดชำระ ๒,๔๕๐.๗๕ บาท เวลา ๑๔:๒๘ น. (ไม่หักภาษี)",
    "คำสั่งแต่งตั้งคณะทำงานพัฒนามาตรฐานข้อมูลเปิดภาครัฐและการเชื่อมโยงระบบ API กลาง",
    "ตรวจวัดอุณหภูมิห้องควบคุมเซิร์ฟเวอร์ ๒๑.๕ องศาเซลเซียส ความชื้นสัมพัทธ์ ๔๘%",
    "รับรองสำเนาถูกต้อง ใช้สำหรับยื่นประกอบการขอจดทะเบียนนิติบุคคลเท่านั้น",
    "ใบแจ้งค่าไฟฟ้าประจำรอบบิลพฤศจิกายน ๒๕๖๙ หน่วยที่ใช้ ๔๑๒ หน่วย ครบกำหนดชำระวันที่ ๑๕",
    "การแปลงเลขไทย ๐๑๒๓๔๕๖๗๘๙ และอักษรย่อทางราชการ เช่น พ.ร.บ. ก.พ. พ.ศ. ต้องแม่นยำ",
    "ตรวจรับงานจ้างพัฒนาระบบอ่านเอกสารอัตโนมัติงวดที่ ๒ ครบถ้วนตามขอบเขตงาน (TOR)",
    "หนังสือยินยอมเปิดเผยข้อมูลเพื่อการตรวจสอบประวัติและยืนยันตัวตนทางอิเล็กทรอนิกส์",
    "บันทึกการเบิกจ่ายวัสดุสิ้นเปลืองห้องปฏิบัติการวิจัย จำนวน ๖ รายการ ลงชื่อผู้เบิกกำกับ",
    "การรู้จำลายมือเขียนภาษาไทยที่มีสระซ้อนและวรรณยุกต์ เช่น ปฏิบัติ ภูมิปัญญา ปุ๊บปั๊บ กุ๊กกิ๊ก",
    "สรุปรายงานอุบัติการณ์ทางไซเบอร์ประจำเดือน ไม่มีเหตุการณ์ละเมิดข้อมูลส่วนบุคคล",
    "ใบรับฝากพัสดุไปรษณีย์ลงทะเบียนในประเทศ น้ำหนัก ๖๕๐ กรัม ค่าบริการ ๔๒.๐๐ บาท",
    "แบบแสดงรายการภาษีมูลค่าเพิ่ม (ภ.พ. ๓๐) ประจำเดือนตุลาคม ยอดขายที่ต้องเสียภาษีสุทธิ",
    "คำชี้แจงประกอบงบการเงินรอบปีบัญชีสิ้นสุดวันที่ ๓๑ ธันวาคม พ.ศ. ๒๕๖๙ (ตรวจสอบแล้ว)",
    "ตารางเวรปฏิบัติงานเจ้าหน้าที่เฝ้าระวังระบบเครือข่ายกะดึก เวลา ๒๒.๐๐ - ๐๖.๐๐ น.",
    "คำขอผ่อนผันการส่งเอกสารฉบับจริงภายใน ๗ วันทำการนับแต่วันที่ยื่นคำร้องออนไลน์",
    "ใบคำร้องขอคัดสำเนาหนังสือรับรองการจดทะเบียนพาณิชย์ จำนวน ๒ ชุด พร้อมตราประทับ",
    "รายการตรวจนับสินค้าคงคลังประจำไตรมาสที่ ๔ พบยอดคงเหลือตรงตามบัญชีคุมสต็อกทุกหมวด",
    "แจ้งเปลี่ยนรหัสผ่านอุปกรณ์เครือข่ายและต่ออายุใบรับรอง TLS ก่อนวันที่ ๓๐ พฤศจิกายน",
    "หนังสือมอบอำนาจให้ดำเนินการยื่นแบบแสดงรายการภาษีหัก ณ ที่จ่ายแทนนิติบุคคล",
    "บันทึกอาการผู้ป่วยแรกรับ ความดันโลหิต ๑๒๔/๗๘ มม.ปรอท ชีพจร ๗๒ ครั้ง/นาที ไม่มีไข้",
    "ใบแจ้งซ่อมเครื่องปรับอากาศห้องประชุมใหญ่ อาคาร ๓ ชั้น ๕ อาการลมไม่เย็นและมีน้ำหยด",
    "สรุปผลทดสอบความเร็วเครือข่ายสำรอง 10Gbps เชื่อมต่อพื้นที่จัดเก็บข้อมูล NAS สำเร็จ",
    "คำร้องขอรับใบกำกับภาษีเต็มรูปแบบ (e-Tax Invoice) ส่งทางไปรษณีย์อิเล็กทรอนิกส์",
    "รายการตรวจสอบคำสะกดที่มีพยัญชนะคล้ายกัน เช่น ฑ ฒ ณ ฌ ศ ษ ส และตัวการันต์ (์)",
    "รายงานการตรวจวัดคุณภาพอากาศภายในอาคาร ค่าฝุ่น PM2.5 เฉลี่ย ๑๔ ไมโครกรัมต่อลูกบาศก์เมตร",
    "หนังสือรับรองการหักภาษี ณ ที่จ่าย ตามมาตรา ๕๐ ทวิ แห่งประมวลรัษฎากร อัตราร้อยละ ๓",
    "ใบคำร้องขอใบรายงานผลการศึกษาฉบับภาษาไทยและภาษาอังกฤษ สำนักทะเบียนและประมวลผล",
    "บันทึกการตรวจรับมอบงานซ่อมบำรุงระบบไฟฟ้าสำรองประจำปี ๒๕๖๙ ผ่านเกณฑ์ความปลอดภัยครบถ้วน",
    "รายการจดทะเบียนโอนกรรมสิทธิ์และรังวัดสอบเขตที่ดินตามโฉนดเลขที่ ๔๒๑๐๘ ตำบลสุเทพ",
    "สัญญาจ้างพัฒนาซอฟต์แวร์อ่านเอกสารอัตโนมัติ กำหนดส่งมอบงวดสุดท้ายภายใน ๔๕ วันปฏิทิน",
    "ใบขนสินค้าขาออกอิเล็กทรอนิกส์ (e-Customs) พิกัดศุลกากร ๘๔๗๑.๓๐ น้ำหนักสุทธิ ๒๘๐ กิโลกรัม",
    "แบบบันทึกการประชุมผู้ถือหุ้นสามัญประจำปี รับรองงบดุลและแต่งตั้งผู้สอบบัญชีรับอนุญาต",
    "สรุปการจำหน่ายเมล็ดพันธุ์ข้าวหอมมะลิและปุ๋ยอินทรีย์ของสหกรณ์การเกษตรประจำฤดูกาลผลิต",
    "บันทึกการจำหน่ายผู้ป่วยออกจากหอผู้ป่วยใน แพทย์นัดตรวจติดตามแผลผ่าตัดในอีก ๑๔ วัน",
    "หมายเหตุการตรวจเช็คพัสดุคลังสินค้าเย็น อุณหภูมิขณะรับเข้า ๔.๒ องศาเซลเซียส ไม่พบความเสียหาย",
    "ใบรับรองการสอบเทียบเครื่องชั่งน้ำหนักดิจิทัล ค่าความคลาดเคลื่อนไม่เกิน ±๐.๐๕ กรัม",
    "คำชี้แจงเรื่องการขอเปลี่ยนแปลงชื่อบัญชีและสาขาธนาคารสำหรับรับโอนเงินค่าจ้างรายเดือน",
    "ทดสอบการอ่านพยัญชนะและเครื่องหมายวรรคตอนไทย ได้แก่ ฤๅษี ฎีกา ปฏิญาณ เฒ่าชรา ฯพณฯ และ ๆ",
    "ขอความอนุเคราะห์ส่งสำเนาใบเสร็จรับเงินฉบับสมบูรณ์เพื่อใช้ประกอบการเบิกจ่ายงบโครงการ",
    "ใบแจ้งค่าไฟฟ้าประจำเดือนพฤศจิกายน ๒๕๖๙ หน่วยที่ใช้ ๔๑๘ หน่วย ยอดชำระสุทธิ ๑,๙๒๔.๕๐ บาท",
    "บันทึกการนัดหมายตรวจสุขภาพช่องปากและขูดหินปูน ณ คลินิกทันตกรรมชุมชน เวลา ๐๙.๓๐ น.",
    "แบบรายงานการตรวจสอบบัญชีสินค้าคงคลังประจำไตรมาสที่ ๔ พบยอดคงเหลือตรงตามสมุดคุมพัสดุ",
    "คำร้องขอผ่อนผันการชำระค่าลงทะเบียนเรียนภาคการศึกษาที่ ๒ ประจำปีการศึกษา ๒๕๖๙",
    "รายการส่งมอบพัสดุด่วนควบคุมอุณหภูมิ ศูนย์คัดแยกจังหวัดขอนแก่น รหัสเส้นทาง KKN-04",
    "หนังสือรับรองผลงานการติดตั้งแผงโซลาร์เซลล์ขนาด ๑๕ กิโลวัตต์ อาคารสำนักงานเทศบาลตำบล",
    "แบบสำรวจปริมาณน้ำฝนและระดับน้ำท่าในลุ่มน้ำเจ้าพระยาตอนล่าง ประจำสัปดาห์ที่ ๓ ของเดือน",
    "บันทึกข้อความขออนุมัติจัดซื้อหมึกพิมพ์และกระดาษเอสี่จำนวน ๒๕ รีม สำหรับงานสารบรรณกลาง",
    "ทดสอบคำศัพท์ที่มีพยัญชนะหายาก เช่น ฆราวาส ฌาปนกิจ ญาติมิตร ฐานันดร ฑีฆายุ ณัฐพล ศิริลักษณ์",
    "ใบรับฝากธนาณัติออนไลน์และไปรษณีย์ลงทะเบียนตอบรับ ปลายทางอำเภอหาดใหญ่ จังหวัดสงขลา",
    "รายงานผลการสอบเทียบหัววัดอุณหภูมิห้องเย็นคลังเวชภัณฑ์ ค่าเบี่ยงเบนเฉลี่ย ๐.๑๒ องศาเซลเซียส",
    "ขอรับรองว่าเอกสารสำเนาใบกำกับภาษีและใบส่งของที่แนบมานี้ถูกต้องตรงกับต้นฉบับทุกประการ",
    "ใบเสร็จค่าบริการอัดประจุยานยนต์ไฟฟ้ากระแสตรง ๔๒.๘ กิโลวัตต์ชั่วโมง สถานีบางปะอิน",
    "แบบคำขอจดทะเบียนสิทธิและนิติกรรมโอนกรรมสิทธิ์ที่ดิน สำนักงานที่ดินจังหวัดนนทบุรี",
    "รายงานผลการตรวจวัดคุณภาพน้ำประปาประจำเดือน ค่าความเป็นกรดด่าง ๗.๒ ผ่านเกณฑ์มาตรฐาน",
    "ใบรับซ่อมอุปกรณ์คอมพิวเตอร์โน้ตบุ๊ก หมายเลขงาน SR-2569-3104 ประเมินอาการภายใน ๓ วันทำการ",
    "สรุปการจ่ายเงินปันผลและเงินเฉลี่ยคืนประจำปีให้แก่สมาชิกสหกรณ์ออมทรัพย์อัตราร้อยละ ๕.๗๕",
    "เอกสารใบกำกับสินค้าและบัญชีบรรจุหีบห่อ (Packing List) ตู้คอนเทนเนอร์ท่าเรือแหลมฉบัง",
    "บันทึกการขึ้นทะเบียนโบราณวัตถุและเอกสารจดหมายเหตุใบลานเพื่อจัดทำคลังข้อมูลดิจิทัล",
    "คำร้องขอรับใบอนุญาตประกอบวิชาชีพวิศวกรรมควบคุมระดับสามัญวิศวกร สาขาวิศวกรรมไฟฟ้า",
    "ใบแจ้งยอดชำระค่าเบี้ยประกันภัยรถยนต์ภาคบังคับ (พ.ร.บ.) และภาษีประจำปีกรมการขนส่งทางบก",
    "แบบบันทึกการตรวจสอบความครบถ้วนของวรรณยุกต์ไทย เช่น กุ้งกิ้ง ปุ๋ยอินทรีย์ พิสูจน์อักษร สัปดาห์",
    "รายงานผลการทดสอบแรงดึงคอนกรีตเสริมเหล็กโครงการก่อสร้างอาคารศูนย์วิจัยชั้นที่ ๔",
    "หนังสือแจ้งผลการพิจารณาอนุมัติสินเชื่อเพื่อผู้ประกอบการวิสาหกิจขนาดกลางและขนาดย่อม",
    "แบบประเมินภาษีที่ดินและสิ่งปลูกสร้าง (ภ.ด.ส. ๖) ประจำปีภาษี ๒๕๖๙ องค์การบริหารส่วนตำบล",
    "ใบรับรองผลการตรวจวิเคราะห์จุลชีววิทยาและโลหะหนักในน้ำประปา ผ่านเกณฑ์มาตรฐานกรมอนามัย",
    "รายงานสรุปการจ่ายเงินปันผลและเงินเฉลี่ยคืนสหกรณ์ออมทรัพย์พนักงาน โอนเข้าบัญชีพร้อมเพย์แล้ว",
    "ใบแจ้งหนี้ค่าบริการพื้นที่ห้องเย็นควบคุมอุณหภูมิ -๑๘ องศาเซลเซียส ท่าเรือประมงสมุทรสาคร",
    "คำร้องขออนุญาตดัดแปลงและต่อเติมอาคารพาณิชย์สามชั้นตามแบบแปลนวิศวกรโครงสร้างรับรอง",
    "บันทึกการตรวจวัดระดับเสียงรบกวนและฝุ่นละอองขนาดเล็กบริเวณเขตก่อสร้างสถานีรถไฟฟ้าสายสีม่วง",
    "หนังสือรับรองถิ่นกำเนิดสินค้า (Certificate of Origin) สำหรับส่งออกผลไม้อบแห้งไปยังประเทศญี่ปุ่น",
    "ใบเสร็จรับเงินค่าธรรมเนียมการจดทะเบียนเครื่องหมายการค้า กรมทรัพย์สินทางปัญญา กระทรวงพาณิชย์",
    "แบบบันทึกการตรวจสอบความสมบูรณ์ของสระและวรรณยุกต์ไทย เช่น ญี่ปุ่น ภูฏาน ปฏิรูป เฌอปราง ฤดูกาล",
    "สรุปยอดการผลิตพลังงานไฟฟ้าจากแผงโซลาร์รูฟท็อปประจำเดือนพฤศจิกายน รวม ๓,๔๘๒ กิโลวัตต์ชั่วโมง",
    "ใบส่งมอบตัวอย่างดินและปุ๋ยอินทรีย์เพื่อวิเคราะห์ค่าธาตุอาหารหลัก เอ็น-พี-เค ห้องปฏิบัติการเกษตร",
    "หนังสือแจ้งกำหนดการปิดปรับปรุงระบบไฟฟ้าแรงสูงชั่วคราวเพื่อเปลี่ยนหม้อแปลงบริเวณถนนวิภาวดีรังสิต",
    "ใบรับรองการตรวจสภาพรถยนต์ประจำปี (ตรอ.) หมายเลขทะเบียน กท ๔๘๒๑ ผ่านเกณฑ์ตรวจวัดควันดำและเสียง",
    "แบบคำขออนุญาตก่อสร้าง ดัดแปลง หรือรื้อถอนอาคาร (ข.๑) ตามพระราชบัญญัติควบคุมอาคาร พ.ศ. ๒๕๒๒",
    "รายงานสรุปการเชื่อมต่อระบบผลิตไฟฟ้าพลังงานแสงอาทิตย์บนหลังคา (Solar Rooftop) ขนานกับโครงข่าย กฟน.",
    "ใบเสร็จรับเงินค่าธรรมเนียมต่อใบอนุญาตขับรถยนต์ส่วนบุคคลชนิด ๕ ปี สำนักงานขนส่งจังหวัดเชียงใหม่",
    "หนังสือแจ้งผลการตรวจรับรองมาตรฐานอาหารปลอดภัย (GMP/HACCP) ประจำปี ๒๕๖๙ โรงงานแปรรูปผลไม้",
    "บันทึกการตรวจเช็คถังดับเพลิงชนิดเคมีแห้งและระบบสัญญาณแจ้งเหตุเพลิงไหม้ประจำเดือนอาคารสำนักงาน",
    "คำร้องขอรับเงินชดเชยค่าสินไหมทดแทนประกันสุขภาพผู้ป่วยนอกตามใบเสร็จรับเงินและใบรับรองแพทย์",
    "รายงานปริมาณการขนถ่ายตู้สินค้าขาเข้า-ขาออก ท่าเรือกรุงเทพ ประจำสัปดาห์ที่ ๔ เดือนพฤศจิกายน ๒๕๖๙",
    "ใบกำกับภาษีอย่างย่อและหลักฐานการชำระค่าบริการทางพิเศษด้วยบัตรอัตโนมัติ ด่านบางนา กม.๖",
    "แบบบันทึกการตรวจสอบการสะกดคำที่มีตัวการันต์และสระประสม เช่น ไปรษณีย์ โทรทัศน์ ศิลปศาสตร์ ปริมาณ",
    "หนังสือรับรองการขึ้นทะเบียนเกษตรกรและแปลงปลูกข้าวหอมมะลิอินทรีย์ พื้นที่รวม ๑๘ ไร่ ๒ งาน",
    "สรุปรายงานการใช้พลังงานไฟฟ้าและค่าน้ำประปาประจำอาคารศูนย์ข้อมูลเพื่อคำนวณค่า PUE รายเดือน",
    "แบบแสดงรายการส่งเงินสมทบกองทุนประกันสังคม (สปส. ๑-๑๐) ประจำงวดเดือนพฤศจิกายน พ.ศ. ๒๕๖๙",
    "ใบเสร็จรับเงินค่าธรรมเนียมการต่ออายุหนังสือเดินทางอิเล็กทรอนิกส์ชนิด ๑๐ ปี กรมการกงสุล",
    "หนังสือรับรองการผ่านการตรวจประเมินมาตรฐานความปลอดภัยทางชีวภาพห้องปฏิบัติการจุลชีววิทยา",
    "บันทึกการตรวจรับมอบอุปกรณ์กล้องวงจรปิดความละเอียดสูงและเครื่องสำรองไฟประจำอาคารคลังสินค้า",
    "คำร้องขอติดตั้งมาตรวัดน้ำประปาขนาด ๑/๒ นิ้ว และเดินท่อเชื่อมต่อประปาภูมิภาคสาขาชลบุรี",
    "ใบลงทะเบียนผู้เข้าพักโรงแรมและสรุปค่าใช้จ่ายห้องประชุมสัมมนา รวมค่าบริการและภาษีมูลค่าเพิ่ม",
    "รายงานผลการตรวจวัดค่าความเข้มแสงสว่างและระดับเสียงในสถานประกอบกิจการตามกฎกระทรวงแรงงาน",
    "ทดสอบการอ่านสระและตัวสะกดภาษาไทยที่ซับซ้อน เช่น พฤหัสบดี อัศจรรย์ นิทรรศการ ภูมิศาสตร์ เศรษฐกิจ",
    "ใบยืนยันการจองตั๋วโดยสารรถไฟด่วนพิเศษชั้น ๑ เส้นทางสถานีกลางกรุงเทพอภิวัฒน์-เชียงใหม่",
    "หนังสือแจ้งผลการยื่นคำขอรับรองมาตรฐานผลิตภัณฑ์ชุมชน (มผช.) จากสำนักงานอุตสาหกรรมจังหวัด",
    "บันทึกการตรวจนับทรัพย์สินถาวรและติดป้ายรหัสครุภัณฑ์ประจำปีงบประมาณ ๒๕๖๙ ครบทุกแผนก",
    "ใบส่งมอบตัวอย่างน้ำเสียหลังระบบบำบัดเพื่อตรวจวิเคราะห์ค่าบีโอดีและซีโอดีตามประกาศกรมควบคุมมลพิษ",
    "ใบเสร็จรับเงินค่าอากรศุลกากรขาเข้าและภาษีมูลค่าเพิ่ม ด่านศุลกากรท่าเรือแหลมฉบัง เลขที่ A026-88412",
    "บันทึกการตรวจรับและส่งมอบพื้นที่เช่าสำนักงานชั้น ๑๒ อาคารสาทร สภาพเครื่องปรับอากาศและระบบไฟฟ้าปกติ",
    "หนังสือรับรองการจดทะเบียนภาษีมูลค่าเพิ่ม (ภ.พ. ๒๐) ของผู้ประกอบการจดทะเบียนในเขตกรุงเทพมหานคร",
    "แบบคำขอขึ้นทะเบียนผู้ประกันตน (สปส. ๑-๐๓) และแจ้งการเปลี่ยนแปลงสถานพยาบาลประจำปี ๒๕๗๐",
    "รายงานผลการสอบเทียบเครื่องวัดอุณหภูมิและความชื้นสัมพัทธ์ห้องปฏิบัติการตามมาตรฐาน ISO/IEC 17025",
    "ใบคำร้องขอคัดหนังสือรับรองนิติบุคคลและบัญชีรายชื่อผู้ถือหุ้น (บอจ. ๕) จากกรมพัฒนาธุรกิจการค้า",
    "สรุปยอดการเบิกจ่ายงบประมาณโครงการวิจัยและพัฒนาระบบรู้จำลายมือเขียนภาษาไทยประจำไตรมาสที่ ๑",
    "ใบส่งมอบงานแปลและรับรองเอกสารทางกฎหมายจากภาษาไทยเป็นภาษาอังกฤษ จำนวน ๑๔ หน้า ครบถ้วนถูกต้อง",
    "บันทึกการตรวจวัดสายตาและสั่งประกอบเลนส์โปรเกรสซีฟ ค่าสายตาสั้นข้างซ้าย -๑.๗๕ ข้างขวา -๒.๐๐",
    "แบบแจ้งย้ายเข้า-ย้ายออกทะเบียนบ้านอิเล็กทรอนิกส์ สำนักทะเบียนอำเภอเมืองเชียงใหม่ จังหวัดเชียงใหม่",
    "รายงานผลการบำรุงรักษาลิฟต์โดยสารและทดสอบระบบเบรกฉุกเฉินประจำเดือนโดยวิศวกรเครื่องกลรับอนุญาต",
    "คำชี้แจงรายการปรับปรุงบัญชีลูกหนี้การค้าและค่าเผื่อหนี้สงสัยจะสูญ ณ วันสิ้นรอบระยะเวลาบัญชี",
    "หนังสือยินยอมหักบัญชีเงินฝากอัตโนมัติสำหรับชำระค่าน้ำประปาและค่าไฟฟ้าส่วนภูมิภาคทุกวันที่ ๒๐",
    "ใบอนุญาตนำเข้าเครื่องมือแพทย์ประเภทวัสดุสิ้นเปลืองทางห้องปฏิบัติการ สำนักงานคณะกรรมการอาหารและยา",
    "ทดสอบการอ่านพยัญชนะและสระประสมภาษาไทย เช่น ฎีกา ฏักกสิลา ฐานะ ฑัณฑสถาน ฒ่าแก่ ณรงค์ ฤกษ์งาม",
    "แบบสรุปผลการฝึกอบรมหลักสูตรการคุ้มครองข้อมูลส่วนบุคคล (PDPA) สำหรับเจ้าหน้าที่ฝ่ายสารสนเทศ",
    "ใบรับฝากเช็คธนาคารกสิกรไทยขีดคร่อมสั่งจ่ายในนามนิติบุคคล ยอดเงิน ๔๘,๕๐๐.๐๐ บาท (รอเรียกเก็บ)",
    "หนังสือแจ้งกำหนดการตรวจสอบความปลอดภัยระบบก๊าซหุงต้มและท่อดับเพลิงประจำอาคารชุดทุก ๖ เดือน",
    "บันทึกข้อตกลงระดับการให้บริการ (SLA) ความพร้อมใช้งานระบบคลาวด์ไม่ต่ำกว่าร้อยละ ๙๙.๙๕ ต่อเดือน",
    "ใบคำร้องขอเปลี่ยนแปลงมิเตอร์ไฟฟ้าจากขนาด ๑๕(๔๕) แอมป์ เป็นขนาด ๓๐(๑๐๐) แอมป์ ชนิด ๓ เฟส",
    "ใบแจ้งหนี้ค่าส่วนกลางอาคารชุดประจำงวดที่ ๔/๒๕๖๙ พื้นที่ ๕๔.๕๐ ตร.ม. ชำระภายในวันที่ ๑๐",
    "คำร้องขอออกใบรับรองผลการศึกษาฉบับภาษาไทยและภาษาอังกฤษ จำนวน ๒ ชุด รับเอกสารทางไปรษณีย์",
    "ใบขนสินค้าขาเข้าด่านศุลกากรท่าเรือแหลมฉบัง พิกัดอัตราศุลกากร ๘๔๗๑.๓๐ ยกเว้นอากรตามสิทธิ์",
    "บันทึกการตรวจนับพัสดุคงคลังประจำเดือนธันวาคม พ.ศ. ๒๕๖๙ ยอดสูญหาย ๐ ชิ้น ตรงตามระบบ WMS",
    "แบบแสดงรายการภาษีเงินได้หัก ณ ที่จ่าย (ภ.ง.ด. ๕๓) ยอดเงินได้พึงประเมิน ๓๒,๐๐๐.๐๐ บาท",
    "หนังสือรับรองการหักภาษี ณ ที่จ่าย ตามมาตรา ๕๐ ทวิ แห่งประมวลรัษฎากร อัตราร้อยละ ๓.๐๐",
    "ใบคำร้องขอผ่อนชำระค่าน้ำประปาส่วนภูมิภาค ประเภทผู้ใช้น้ำที่อยู่อาศัย เลขที่ผู้ใช้น้ำ ๐๔๒-๘๘๑๙",
    "บันทึกผลการตรวจสอบมาตรฐานความมั่นคงปลอดภัยสารสนเทศ ISO/IEC 27001 ไม่พบข้อบกพร่องร้ายแรง",
    "คำสั่งอนุมัติลากิจส่วนตัวและลาพักผ่อนประจำปี ตั้งแต่วันที่ ๑๘ ถึง ๒๐ พฤศจิกายน ๒๕๖๙ (๓ วัน)",
    "ใบส่งตัวอย่างดินและน้ำบาดาลเพื่อตรวจวัดค่าโลหะหนัก ณ ห้องปฏิบัติการกรมวิทยาศาสตร์บริการ",
    "หนังสือมอบหมายให้เจ้าหน้าที่เข้าตรวจรับงานติดตั้งแผงโซลาร์เซลล์ขนาด ๒๐ กิโลวัตต์บนหลังคา",
    "ใบรับรองแพทย์ตรวจสุขภาพประจำปี ความสมบูรณ์ของเม็ดเลือดและเอกซเรย์ปอดอยู่ในเกณฑ์ปกติ",
    "แบบคำขอขึ้นทะเบียนผู้ค้ากับภาครัฐในระบบจัดซื้อจัดจ้างอิเล็กทรอนิกส์ (e-GP) กรมบัญชีกลาง",
    "บันทึกการประชุมรับฟังความคิดเห็นโครงการปรับปรุงระบบระบายน้ำและบำบัดน้ำเสียเทศบาลนคร",
    "ใบแจ้งรายละเอียดการตัดบัตรเครดิตและค่าธรรมเนียมรายปี โปรดตรวจสอบยอดภายใน ๑๕ วันทำการ",
    "รายงานสรุปปริมาณการใช้ไฟฟ้าและลดการปล่อยก๊าซเรือนกระจก (คาร์บอนฟุตพริ้นท์) ประจำปี ๒๕๖๙",
    "หนังสือขออนุญาตใช้สถานที่ห้องประชุมใหญ่เพื่อจัดสัมมนาวิชาการด้านปัญญาประดิษฐ์และภาษาไทย",
    "คำร้องขอแก้ไขตัวสะกดชื่อ-นามสกุลในทะเบียนผู้ถือหุ้นให้ตรงตามบัตรประจำตัวประชาชนฉบับปัจจุบัน",
    "ใบรับฝากเอกสารทางกฎหมายและสัญญาเช่าพื้นที่พาณิชย์ฉบับคู่สัญญา ระยะเวลาเช่า ๓ ปีบริบูรณ์",
    "การทดสอบการรู้จำอักษรควบกล้ำและคำไทยที่มีตัวการันต์ เช่น ฤทธิ์ สิทธิ์ ปฏิบัติการณ์ ศักดิ์ศรี โจทย์",
    "บันทึกการโอนสิทธิ์การเช่าซื้อยานยนต์และเปลี่ยนชื่อผู้ครอบครอง ณ กรมการขนส่งทางบก จตุจักร",
    "ใบสรุปค่าใช้จ่ายการเดินทางไปปฏิบัติงานต่างจังหวัด (ค่าที่พัก เบี้ยเลี้ยง และค่าพาหนะตามจริง)",
    "หนังสือแจ้งผลการตรวจสอบคำขอจดทะเบียนสิทธิบัตรการประดิษฐ์ กรมทรัพย์สินทางปัญญา กระทรวงพาณิชย์",
    "ใบเสร็จรับเงินค่าบริการตรวจเช็คระยะรถยนต์ไฟฟ้า ๔๐,๐๐๐ กิโลเมตร และอัปเดตซอฟต์แวร์แบตเตอรี่",
    "บันทึกการตรวจวัดค่าความเค็มและออกซิเจนละลายน้ำในบ่อเพาะเลี้ยงสัตว์น้ำชายฝั่งจังหวัดสมุทรสงคราม",
    "คำร้องขอคัดสำเนาทะเบียนสมรสและรับรองคำแปลภาษาอังกฤษเพื่อใช้ประกอบการยื่นขอวีซ่า ณ สถานทูต",
    "แบบรายงานผลการซ้อมแผนอพยพหนีไฟประจำปี ๒๕๖๙ อาคารสำนักงานใหญ่ ใช้เวลาอพยพครบถ้วน ๔ นาที ๑๕ วินาที",
    "ใบกำกับภาษีและใบส่งมอบเครื่องสำรองไฟขนาด ๑๐ กิโลโวลต์แอมป์ พร้อมติดตั้งและทดสอบโหลดห้องเซิร์ฟเวอร์",
    "หนังสือยินยอมให้หักเงินเดือนสมทบกองทุนสำรองเลี้ยงชีพในอัตราร้อยละ ๗ ของค่าจ้างพื้นฐานประจำเดือน",
    "บันทึกการสอบทานความถูกต้องของตารางงบกระแสเงินสดและหมายเหตุประกอบงบการเงินไตรมาสที่ ๓ พ.ศ. ๒๕๖๙",
    "ใบคำร้องขอเปลี่ยนมิเตอร์น้ำประปาที่ชำรุดและตรวจสอบท่อรั่วภายในบ้านเลขที่ ๘๘/๑๔ ตำบลบางรักพัฒนา",
    "รายงานการตรวจวิเคราะห์คุณภาพเมล็ดกาแฟคั่วบดอาราบิก้าดอยช้าง ความชื้นร้อยละ ๑๐.๘ ผ่านเกณฑ์ส่งออก",
    "แบบคำขอขึ้นทะเบียนสัตว์เลี้ยงฝังไมโครชิปและรับรองการฉีดวัคซีนป้องกันโรคพิษสุนัขบ้า กรุงเทพมหานคร",
    "ใบรับรองการผ่านการอบรมหลักสูตรความปลอดภัยในการทำงานบนที่สูงและการใช้อุปกรณ์ป้องกันภัยส่วนบุคคล",
    "หนังสือมอบอำนาจให้รับมอบโฉนดที่ดินและชำระค่าธรรมเนียมรังวัดแบ่งแยกแปลงที่ดินสำนักงานที่ดินสาขา",
    "สรุปรายงานการซ่อมบำรุงระบบปรับอากาศแบบรวมศูนย์ (Chiller) และทำความสะอาดคอยล์เย็นประจำไตรมาส",
    "ใบแจ้งผลการประเมินความเสี่ยงทางไซเบอร์และการทดสอบกู้คืนข้อมูลสำรอง (DR Drill) ภายในเวลา ๓๐ นาที",
    "คำชี้แจงเหตุผลความจำเป็นในการขอขยายระยะเวลาส่งมอบงานจ้างพัฒนาฐานข้อมูลภาษาถิ่นไทยอีก ๓๐ วัน",
    "แบบบันทึกการตรวจสอบคำที่มีสระและวรรณยุกต์ซ้อน เช่น เผชิญหน้า ชฎา กฎหมาย วิวัฒนาการ ภูมิปัญญา ปุ๊บปั๊บ",
    "ใบเสร็จรับเงินค่าธรรมเนียมต่ออายุใบอนุญาตประกอบกิจการโรงงาน (ร.ง. ๔) สำนักงานอุตสาหกรรมจังหวัดระยอง",
    "บันทึกการส่งมอบครุภัณฑ์โต๊ะปฏิบัติการและตู้เก็บเอกสารกันไฟจำนวน ๑๒ ชุด สภาพเรียบร้อยใช้งานได้ปกติ",
    "หนังสือรับรองเงินเดือนและอายุงานสำหรับใช้ประกอบการยื่นคำขอสินเชื่อเพื่อที่อยู่อาศัยกับสถาบันการเงิน",
    "ใบกำกับภาษีอิเล็กทรอนิกส์ค่าชาร์จรถยนต์ไฟฟ้ากระแสตรง ๓๘.๔ กิโลวัตต์ชั่วโมง สถานีนครสวรรค์",
    "บันทึกการตรวจสอบระบบแจ้งเหตุเพลิงไหม้และหัวกระจายน้ำดับเพลิงประจำอาคารคลังข้อมูลทุกชั้น",
    "แบบแสดงรายการภาษีเงินได้บุคคลธรรมดา (ภ.ง.ด. ๙๐) ประจำปีภาษี ๒๕๖๙ ยื่นผ่านระบบออนไลน์กรมสรรพากร",
    "หนังสือรับรองการผ่านการตรวจประเมินมาตรฐานเกษตรอินทรีย์ไทยสำหรับสวนลำไยจังหวัดลำพูน",
    "ใบส่งมอบงานติดตั้งระบบเครือข่ายไร้สายความเร็วสูงและจุดกระจายสัญญาณอาคารเรียนรวมชั้น ๕",
    "คำร้องขอคัดสำเนาใบอนุญาตขับรถยนต์สาธารณะและรับรองประวัติผู้ขับขี่สำนักงานขนส่งจังหวัด",
    "รายงานผลการตรวจวัดคุณภาพเสียงรบกวนในห้องประชุมออนไลน์ ค่าเสียงสะท้อนเฉลี่ย ๐.๔๕ วินาที",
    "แบบบันทึกการตรวจสอบคำที่มีพยัญชนะและเครื่องหมายวรรคตอน เช่น ฎีกา ฏักกสิลา ฤๅษี ฌาปนกิจ ฯลฯ",
    "ใบเสร็จรับเงินค่าธรรมเนียมจดทะเบียนจัดตั้งห้างหุ้นส่วนจำกัด กรมพัฒนาธุรกิจการค้า กระทรวงพาณิชย์",
    "บันทึกการตรวจรับพัสดุอุปกรณ์ห้องปฏิบัติการเคมีและเครื่องวัดค่าความเป็นกรดด่างครบถ้วนตามใบสั่งซื้อ",
    "หนังสือแจ้งกำหนดการปิดปรับปรุงระบบประปาส่วนภูมิภาคชั่วคราวเพื่อซ่อมท่อส่งน้ำหลักถนนมิตรภาพ",
    "ใบคำร้องขอเปลี่ยนแปลงผู้รับผลประโยชน์ตามกรมธรรม์ประกันชีวิตแบบสะสมทรัพย์เลขที่ PL-2569-7740",
    "สรุปยอดการผลิตไฟฟ้าจากระบบโซลาร์ฟาร์มชุมชนประจำไตรมาสที่ ๔ รวมทั้งสิ้น ๔๘,๙๒๐ กิโลวัตต์ชั่วโมง",
    "แบบรายงานผลการตรวจวัดระดับน้ำตาลสะสมในเลือดและไขมันประจำปีของพนักงานสำนักงานใหญ่ครบทุกคน",
    "ใบอนุญาตเคลื่อนย้ายเครื่องจักรกลหนักและรถเครนขนาด ๕๐ ตัน ผ่านเส้นทางหลวงพิเศษหมายเลข ๗",
    "บันทึกข้อตกลงความร่วมมือทางวิชาการเพื่อพัฒนาคลังข้อมูลเสียงพูดภาษาถิ่นภาคเหนือและภาคอีสาน",
    "คำชี้แจงการปรับปรุงตารางงบแสดงฐานะการเงินและหมายเหตุประกอบบัญชีสินค้าคงเหลือสิ้นงวดบัญชี",
    "ใบรับรองการสอบเทียบเครื่องวัดแรงดันโลหิตดิจิทัลประจำคลินิกเวชกรรมชุมชนผ่านเกณฑ์กรมวิทยาศาสตร์การแพทย์",
    "หนังสือมอบอำนาจให้ดำเนินการยื่นขอรับรองเครื่องหมายมาตรฐานผลิตภัณฑ์อุตสาหกรรม (มอก.) แทนบริษัท",
    "บันทึกการส่งมอบเอกสารแบบแปลนก่อสร้างอาคารศูนย์วิจัยปัญญาประดิษฐ์ฉบับแก้ไขครั้งที่ ๓ จำนวน ๕ ชุด",
    "แบบแสดงรายการข้อมูลประจำปี (แบบ ๕๖-๑) และรายงานความยั่งยืนของบริษัทจดทะเบียนในตลาดหลักทรัพย์",
    "ใบรับรองผลการสอบเทียบเครื่องวัดอุณหภูมิห้องเย็นคลังเวชภัณฑ์ตามมาตรฐาน ISO/IEC 17025 ครบกำหนดปีหน้า",
    "หนังสือแจ้งผลการตรวจวิเคราะห์คุณภาพน้ำทิ้งอุตสาหกรรม ค่าบีโอดี ๑๒ มก./ลิตร ผ่านเกณฑ์กรมโรงงาน",
    "ใบกำกับภาษีอิเล็กทรอนิกส์ (e-Tax Invoice) ค่าขนส่งตู้คอนเทนเนอร์ห้องเย็นเส้นทางแหลมฉบัง-บางนา",
    "บันทึกการตรวจรับพัสดุอุปกรณ์ห้องปฏิบัติการสอบเทียบและเครื่องตรวจวัดฝุ่น PM2.5 จำนวน ๔ เครื่อง",
    "คำร้องขอใบอนุญาตนำเข้าตัวอย่างเครื่องมือแพทย์เพื่อการวิจัยและทดสอบทางคลินิก สำนักงาน อย.",
    "แบบบันทึกการตรวจสอบความถูกต้องของพยัญชนะหายาก เช่น ฎีกา ฏักกสิลา ฐิติ ฑีฆายุ ฒ่าแก่ ณรงค์ ฌาปนกิจ",
    "ใบเสร็จรับเงินค่าธรรมเนียมออกใบรับรองถิ่นกำเนิดสินค้า (Form D) กรมการค้าต่างประเทศ กระทรวงพาณิชย์",
    "บันทึกการตรวจสุขภาพประจำปีของบุคลากร ผลตรวจความสมบูรณ์ของเม็ดเลือดและคลื่นไฟฟ้าหัวใจปกติ",
    "หนังสือยินยอมเปิดเผยข้อมูลเพื่อการตรวจสอบสถานะผู้ค้าภาครัฐในระบบจัดซื้อจัดจ้างอิเล็กทรอนิกส์ (e-GP)",
    "ใบส่งมอบงานพัฒนาชุดข้อมูลภาษาไทย-อังกฤษแบบคู่ขนานและคลังคำศัพท์สัทอักษรสากล (IPA) จำนวน ๕,๐๐๐ คำ",
    "รายงานสรุปผลการฝึกซ้อมกู้คืนระบบฐานข้อมูลสำรองจากคลังเก็บข้อมูล NAS ภายในระยะเวลาเป้าหมาย ๑๕ นาที",
    "คำชี้แจงรายการปรับปรุงบัญชีค่าเสื่อมราคาสะสมเครื่องจักรและอุปกรณ์ห้องปฏิบัติการประจำไตรมาสที่ ๔",
    "ใบแจ้งหนี้ค่าบริการเช่าพื้นที่คลังสินค้าควบคุมอุณหภูมิ ๒-๘ องศาเซลเซียส จำนวน ๑๘ พาเลท งวดเดือนธันวาคม",
    "บันทึกข้อความขออนุมัติต่ออายุใบรับรองมาตรฐานความมั่นคงปลอดภัยสารสนเทศ ISO/IEC 27001 ประจำปี ๒๕๗๐",
    "แบบคำขอเปลี่ยนแปลงข้อมูลผู้มีอำนาจลงนามสั่งจ่ายเช็คและธุรกรรมธนาคารออนไลน์ในนามนิติบุคคล",
    "ใบรับรองการตรวจวัดระดับเสียงและความเข้มแสงสว่างในสถานประกอบการผ่านเกณฑ์กรมสวัสดิการและคุ้มครองแรงงาน",
    "สรุปผลการประเมินความแม่นยำการรู้จำลายมือภาษาไทยบนใบเสร็จรับเงินและตารางงบการเงิน อัตราผิดพลาดต่ำกว่าร้อยละ ๒",
    "หนังสือมอบอำนาจให้ดำเนินการยื่นแบบแสดงรายการภาษีมูลค่าเพิ่ม (ภ.พ. ๓๐) และชำระภาษีแทนบริษัท",
    "ใบขนสินค้าขาออกอิเล็กทรอนิกส์ (e-Customs) พิกัดศุลกากร ๘๕๔๑.๔๓ แผงเซลล์แสงอาทิตย์ น้ำหนักสุทธิ ๔๒๐ กก.",
    "บันทึกการประชุมคณะทำงานกลั่นกรองสัญญาอนุญาตชุดข้อมูลเปิดเชิงพาณิชย์ (MIT, Apache-2.0, CC-BY-4.0, CC0)",
    "คำร้องขอคัดสำเนาหนังสือรับรองการจดทะเบียนนิติบุคคลและบัญชีรายชื่อผู้ถือหุ้น (บอจ. ๕) ฉบับรับรองออนไลน์",
    "รายงานผลการตรวจเช็คระยะรถยนต์ไฟฟ้า ๖๐,๐๐๐ กิโลเมตร เปลี่ยนถ่ายน้ำมันเกียร์และตรวจสอบชุดแบตเตอรี่แรงดันสูง",
    "ใบส่งคืนสินค้าชำรุดและใบลดหนี้ (Credit Note) เลขที่ CN-2569-0942 เนื่องจากบรรจุภัณฑ์ได้รับความเสียหายระหว่างขนส่ง",
    "แบบทดสอบการรู้จำสระลอยและวรรณยุกต์ซ้อนภาษาไทย เช่น ปุ๊บปั๊บ กุ๊กกิ๊ก ภูมิปัญญา ปฏิบัติการณ์ สัปดาห์ พิสูจน์อักษร",
    "ใบตราส่งสินค้าทางเรือ (Bill of Lading) เลขที่ BKK-2569-44180 ท่าเรือต้นทางแหลมฉบัง ปลายทางโอซาก้า",
    "ใบสั่งพิมพ์บรรจุภัณฑ์กล่องกระดาษลูกฟูก ๕ ชั้น พิมพ์สี่สีจำนวน ๒,๕๐๐ ใบ กำหนดส่งมอบภายใน ๑๐ วันทำการ",
    "หนังสือรับรองผลการตรวจวัดค่าฝุ่นละอองและเสียงในเขตอุตสาหกรรมตามประกาศกรมโรงงานอุตสาหกรรม พ.ศ. ๒๕๖๙",
    "ใบเสร็จรับเงินค่าธรรมเนียมศาลและค่านำหมายศาลแพ่งกรุงเทพใต้ คดีหมายเลขดำที่ พ.๑๔๒๘/๒๕๖๙",
    "แบบแสดงรายการชำระภาษีป้าย (ภ.ป. ๑) ประจำปี ๒๕๖๙ สำนักงานเขตปทุมวัน กรุงเทพมหานคร ยอดชำระ ๓,๒๐๐.๐๐ บาท",
    "รายงานผลการวิเคราะห์คุณภาพน้ำบาดาลและปริมาณธาตุเหล็ก-แมงกานีส ผ่านเกณฑ์มาตรฐานน้ำบริโภคกรมอนามัย",
    "ใบคำร้องขอจดทะเบียนแก้ไขเพิ่มเติมวัตถุประสงค์ของบริษัทจำกัด (บอจ. ๔) ณ กรมพัฒนาธุรกิจการค้า",
    "บันทึกการตรวจรับมอบงานเดินสายใยแก้วนำแสง (Fiber Optic) ระยะทาง ๑,๒๐๐ เมตร เชื่อมต่ออาคารศูนย์ข้อมูล",
    "ใบแจ้งหนี้ค่าภาระหน้าท่า (THC) และค่ายกตู้คอนเทนเนอร์ขนาด ๒๐ ฟุต ท่าเรือคลองเตย ครบกำหนดชำระ ๗ วัน",
    "หนังสือยินยอมให้ใช้สิทธิในผลงานซอฟต์แวร์โอเพนซอร์สภายใต้สัญญาอนุญาต Apache-2.0 และ MIT License",
    "ใบรับรองการฉีดวัคซีนป้องกันไข้หวัดใหญ่ ๔ สายพันธุ์ประจำปี ๒๕๖๙ คลินิกเวชกรรมอาชีวอนามัยโรงพยาบาล",
    "แบบสรุปผลการตรวจสอบการสะกดคำและอักขรวิธีไทย เช่น ฤๅษี ฎีกา ฏักกสิลา ฐานันดร ฑีฆายุ ฒ่าแก่ ณัฐพงศ์ ฌาน",
    "คำร้องขอออกหนังสือรับรองการปลอดหนี้ค่าส่วนกลางอาคารชุดเพื่อใช้ประกอบการจดทะเบียนโอนกรรมสิทธิ์",
    "ใบส่งมอบงานพัฒนาชุดข้อมูลถาม-ตอบคำสั่ง SQL ภาษาไทยและชุดทดสอบการเขียนโปรแกรมภาษาไพธอน (HumanEval-TH)",
    "บันทึกการสอบทานรายการตัดจำหน่ายสินทรัพย์ถาวรและวัสดุสำนักงานชำรุดเสื่อมสภาพประจำปีงบประมาณ ๒๕๖๙",
    "ใบกำกับภาษีและใบเสร็จรับเงินค่าเบี้ยประกันภัยขนส่งสินค้าทางทะเลคุ้มครองความเสี่ยงภัยทุกชนิด (All Risks)",
    "หนังสือแจ้งผลการตรวจรับรองระบบบำบัดน้ำเสียและบ่อดักไขมันอาคารพาณิชย์ผ่านเกณฑ์สำนักการระบายน้ำ",
    "คำชี้แจงรายละเอียดการขอคืนภาษีหัก ณ ที่จ่ายประจำปีภาษี ๒๕๖๙ พร้อมแนบหนังสือรับรองตามมาตรา ๕๐ ทวิ ครบถ้วน",
    "ใบส่งมอบชิ้นส่วนอะลูมิเนียมกลึงซีเอ็นซี ๕ แกน ความคลาดเคลื่อนไม่เกิน ±๐.๐๒ มม. จำนวน ๒๔ ชิ้น",
    "หนังสือรับรองการฉีดวัคซีนป้องกันโรคพิษสุนัขบ้าและหมายเลขไมโครชิปสัตว์เลี้ยง ๙๐๐๑๑๘๐๐๔๒๑๙๕๖๗",
    "บันทึกการตรวจวัดอุณหภูมิและความชื้นสัมพัทธ์ห้องคลีนรูมผลิตชิ้นส่วนอิเล็กทรอนิกส์ ๒๒.๐ องศาเซลเซียส",
    "ใบคำร้องขอจดทะเบียนแก้ไขเพิ่มเติมกรรมการผู้มีอำนาจลงนามผูกพันบริษัท (แบบ บอจ. ๔) กรมพัฒนาธุรกิจการค้า",
    "รายงานสรุปผลการสอบเทียบแขนกลอุตสาหกรรม ๖ แกน และทดสอบเซ็นเซอร์ความปลอดภัยม่านแสงนิรภัยครบทุกจุด",
    "ใบเสร็จรับเงินค่าธรรมเนียมรังวัดแบ่งแยกโฉนดที่ดินและปักหลักเขต สำนักงานที่ดินจังหวัดปทุมธานี สาขาธัญบุรี",
    "แบบบันทึกการตรวจสอบความถูกต้องของพยัญชนะและสระไทย เช่น ฤๅษี ฎีกา ฏักกสิลา ฑีฆายุ ฒ่าแก่ ณัฏฐ์ ฌาปนกิจ",
    "หนังสือแจ้งกำหนดการบำรุงรักษาหม้อแปลงไฟฟ้าแรงสูงและทดสอบเครื่องกำเนิดไฟฟ้าสำรองอาคารสำนักงานใหญ่",
    "ใบแจ้งหนี้ค่าบริการคลังสินค้าทัณฑ์บนและค่าจัดทำใบขนสินค้าขาออกอิเล็กทรอนิกส์ (e-Customs) งวดที่ ๑๒",
    "บันทึกการตรวจรับมอบอุปกรณ์เครื่องวัดความหนาชั้นผิวชุบอโนไดซ์และใบรับรองการสอบเทียบมาตรฐาน ISO/IEC 17025",
    "คำร้องขอผ่อนผันการชำระค่าเช่าพื้นที่พาณิชย์และขอปรับเงื่อนไขสัญญาเช่าระยะยาวประจำปีงบประมาณ ๒๕๗๐",
    "ใบรับรองผลการตรวจวิเคราะห์คุณภาพเมล็ดพันธุ์ข้าวหอมมะลิ ๑๐๕ อัตราความงอกร้อยละ ๙๔ ผ่านเกณฑ์กรมการข้าว",
    "รายงานสรุปการฝึกอบรมหลักสูตรความปลอดภัยในการทำงานกับสารเคมีอันตรายและแนวทางป้องกันอัคคีภัยในโรงงาน",
    "ใบกำกับภาษีและใบส่งสินค้าชุดตลับลูกปืนความเร็วรอบสูงพร้อมซีลกันฝุ่นมาตรฐาน JIS ส่งมอบนิคมอุตสาหกรรมอมตะ",
    "หนังสือยืนยันยอดลูกหนี้การค้าและเจ้าหนี้การค้า ณ วันที่ ๓๑ ธันวาคม พ.ศ. ๒๕๖๙ สำหรับผู้สอบบัญชีรับอนุญาต",
    "บันทึกการตรวจสภาพระบบบำบัดน้ำเสียและค่าความขุ่นน้ำทิ้งประจำสัปดาห์ ค่าพีเอช ๗.๔ อยู่ในเกณฑ์มาตรฐาน",
    "ใบคำร้องขอออกหนังสือรับรองการประกอบธุรกิจของคนต่างด้าวและสำเนาหนังสือบริคณห์สนธิฉบับรับรอง",
    "สรุปผลการประเมินความแม่นยำของแบบจำลองอ่านเอกสารภาษาไทยบนใบกำกับภาษี ใบตราส่ง และตารางงบการเงิน",
    "ใบเสร็จรับเงินค่าบริการตรวจสุขภาพสัตว์เลี้ยงและถ่ายภาพรังสีเอกซเรย์ดิจิทัลช่องอก โรงพยาบาลสัตว์เฉพาะทาง",
    "แบบแสดงรายการยื่นขอรับสิทธิประโยชน์ส่งเสริมการลงทุน (BOI) สำหรับโครงการพัฒนาซอฟต์แวร์และคลังข้อมูลเปิด",
]


def _hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    if shutil.which("hf"):
        try:
            r = subprocess.run(["hf", "auth", "token"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip().startswith("hf_"):
                return r.stdout.strip()
        except Exception:
            pass
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.exists():
        return tok_file.read_text(encoding="utf-8", errors="replace").strip()
    return ""


def _http_bytes(url, headers=None, timeout=30):
    hdrs = {"User-Agent": "data-factory-ocr/2.2 (+https://github.com/Boom-Vitt/data-factory)"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _http_download_stream(url, dst_path, headers=None, timeout=240):
    hdrs = {"User-Agent": "data-factory-ocr/2.2 (+https://github.com/Boom-Vitt/data-factory)"}
    if headers:
        hdrs.update(headers)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp_path, "wb") as wf:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                wf.write(chunk)
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def ensure_ofl_fonts(staging_dir):
    font_dir = Path(staging_dir) / "state" / "fonts_ofl"
    font_dir.mkdir(parents=True, exist_ok=True)
    available = []
    for fname, (family, style, url) in OFL_FONTS.items():
        fpath = font_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 10000:
            try:
                fpath.write_bytes(_http_bytes(url, timeout=15))
            except Exception:
                continue
        if fpath.exists() and fpath.stat().st_size >= 10000:
            available.append({"file": str(fpath), "family": family, "style": style})
    # Only fall back to macOS system fonts if zero SIL OFL fonts could be obtained
    if not available:
        for sys_font in ("/System/Library/Fonts/Supplemental/Thonburi.ttc", "/System/Library/Fonts/Supplemental/Ayuthaya.ttf", "/System/Library/Fonts/Supplemental/Sathu.ttf"):
            if Path(sys_font).exists():
                available.append({"file": sys_font, "family": Path(sys_font).stem, "style": "document"})
    return available


def _ensure_coretext_binary():
    if sys.platform != "darwin" or not shutil.which("swiftc"):
        return None
    src_sha = hashlib.sha256(SWIFT_BATCH_RENDERER_SRC.encode("utf-8")).hexdigest()[:16]
    sha_file = CORETEXT_BIN.with_suffix(".sha256")
    if (
        CORETEXT_BIN.exists()
        and os.access(str(CORETEXT_BIN), os.X_OK)
        and sha_file.exists()
        and sha_file.read_text(encoding="utf-8", errors="replace").strip() == src_sha
    ):
        return CORETEXT_BIN
    CORETEXT_BIN.parent.mkdir(parents=True, exist_ok=True)
    src_path = CORETEXT_BIN.with_suffix(".swift")
    src_path.write_text(SWIFT_BATCH_RENDERER_SRC, encoding="utf-8")
    try:
        r = subprocess.run(["swiftc", "-O", str(src_path), "-o", str(CORETEXT_BIN)], capture_output=True, text=True, timeout=60)
        src_path.unlink(missing_ok=True)
        if r.returncode == 0 and CORETEXT_BIN.exists():
            sha_file.write_text(src_sha + "\n", encoding="utf-8")
            return CORETEXT_BIN
    except Exception:
        src_path.unlink(missing_ok=True)
    return None


def _is_clean_thai_prose(sent):
    s = (sent or "").strip()
    if not (24 <= len(s) <= 130):
        return False
    if not re.search(r"[\u0e01-\u0e2e]{5,}", s):
        return False
    if _CODE_NOISE_RE.search(s):
        return False
    return True


def _mine_clean_thai_sentences(staging_dir, max_Pool=250):
    pool = list(THAI_HANDWRITING_SENTENCES)
    seen = set(pool)
    rag_th = Path(staging_dir) / "rag" / "thai_nlp_code" / "chunks.jsonl"
    if rag_th.exists():
        try:
            for line in rag_th.read_text(encoding="utf-8", errors="replace").splitlines()[-180:]:
                obj = json.loads(line)
                if obj.get("license_bucket") != "free_commercial":
                    continue
                # Strict CC0 provenance: only mine attribution-free public-domain texts for CC0 synthetic OCR
                lic = str(obj.get("license") or "").strip().lower()
                if lic not in CC0_SAFE_MINING_LICENSES:
                    continue
                txt = obj.get("text", "")
                for sent in re.split(r"[\r\n]+", txt):
                    sent = sent.strip()
                    if sent not in seen and _is_clean_thai_prose(sent):
                        seen.add(sent)
                        pool.append(sent)
                        if len(pool) >= max_Pool:
                            return pool
        except Exception:
            pass
    return pool


def _build_synthetic_sample(idx, rng, thai_pool):
    mode = rng.choices(
        list(DOC_TYPES),
        weights=[0.25, 0.15, 0.15, 0.11, 0.12, 0.11, 0.11],
        k=1,
    )[0]
    use_thai_digits = rng.random() < 0.35

    if mode == "handwriting_line":
        n_lines = rng.choice([1, 1, 2, 2, 3])
        chosen = rng.sample(thai_pool, k=min(n_lines, len(thai_pool)))
        if use_thai_digits:
            chosen = [_to_thai_digits_natural(ln) for ln in chosen]
        text = "\n".join(chosen)
        return {
            "doc_type": "handwriting_line",
            "preferred_style": "handwriting",
            "text": text,
            "markdown": text,
            "structured": {"lines": chosen},
            "paper": rng.choice(["ruled", "grid", "cream", "white"]),
        }

    if mode == "handwriting_form":
        person = rng.choice(THAI_NAMES)
        addr = rng.choice(THAI_STREETS)
        day = rng.randint(1, 28)
        month = rng.choice(["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"])
        year = rng.randint(2567, 2570)
        note = rng.choice(thai_pool)
        amt = f"{rng.randint(250, 98500):,}.{rng.choice(['00', '25', '50', '75'])}"
        variant = rng.choice([
            "application",
            "saraban_memo",
            "shipping_slip",
            "utility_bill_notice",
            "bank_transfer_slip",
            "purchase_request",
            "tax_withholding_cert",
            "academic_transcript_request",
            "leave_request_form",
            "petty_cash_voucher",
            "customs_export_declaration",
            "warranty_repair_ticket",
            "land_tax_assessment",
            "cooperative_dividend_slip",
            "vehicle_tax_compulsory_insurance",
            "building_permit_inspection",
            "social_security_contribution_form",
            "hotel_guest_folio_registration",
            "customs_import_duty_receipt",
            "property_lease_handover_form",
            "warehouse_goods_receipt_note",
        ])
        if variant == "warehouse_goods_receipt_note":
            doc_no = f"GRN-{year}-{rng.randint(100000, 999999)}"
            po_ref = f"PO-{year}-{rng.randint(10000, 99999)}"
            wh_site = rng.choice([
                "คลังสินค้ากลางบางนา-ตราด กม. ๑๘ (อาคาร B2)",
                "คลังพัสดุดิจิทัล นิคมอุตสาหกรรมลาดกระบัง โซน ๓",
                "ศูนย์กระจายสินค้าภูมิภาค วังน้อย จ.พระนครศรีอยุธยา",
            ])
            supplier = rng.choice(THAI_STORES)
            item_name, u_price = rng.choice(THAI_ITEMS)
            ord_qty = rng.randint(6, 30)
            acc_qty = ord_qty - rng.choice([0, 0, 1])
            grn_tot = round(acc_qty * u_price, 2)
            amt = f"{grn_tot:,.2f}"
            lines = [
                f"ใบตรวจรับพัสดุเข้าคลังสินค้า (Goods Receipt Note) เลขที่: {doc_no}",
                f"อ้างอิงใบสั่งซื้อ: {po_ref} | วันที่รับเข้าคลัง: {day} {month} พ.ศ. {year}",
                f"สถานที่รับมอบ: {wh_site} | ผู้ส่งมอบสินค้า: {supplier}",
                f"รายการพัสดุ: {item_name} | สั่งซื้อ: {ord_qty} หน่วย | รับจริงผ่านเกณฑ์ QC: {acc_qty} หน่วย",
                f"ราคาต่อหน่วย: {u_price:,.2f} บาท | มูลค่ารับเข้าคลังสุทธิ: {amt} บาท",
                f"ผู้ตรวจรับพัสดุ: {person} | หมายเหตุคลัง: {_clip_thai_text(note, 74)}",
            ]
        elif variant == "customs_import_duty_receipt":
            doc_no = f"CUST-{year}-{rng.randint(100000, 999999)}"
            port_name = rng.choice([
                "สำนักงานศุลกากรท่าเรือแหลมฉบัง",
                "สำนักงานศุลกากรตรวจสินค้าท่าอากาศยานสุวรรณภูมิ",
                "สำนักงานศุลกากรท่าเรือกรุงเทพ",
            ])
            hs_code = rng.choice(["8471.30.20", "8517.62.49", "9027.89.90", "8504.40.90"])
            cif_val = float(rng.randint(85, 640) * 1000)
            duty_amt = round(cif_val * 0.05, 2)
            vat_imp = round((cif_val + duty_amt) * 0.07, 2)
            tot_imp = round(duty_amt + vat_imp, 2)
            amt = f"{tot_imp:,.2f}"
            company = rng.choice(THAI_STORES)
            lines = [
                f"ใบเสร็จรับเงินค่าอากรศุลกากรขาเข้า (กศก. ๑๒๒) เลขที่: {doc_no}",
                f"หน่วยงาน: {port_name} | วันที่ชำระ: {day} {month} {year}",
                f"ผู้นำเข้า: {company} | ตัวแทนออกของ: {person}",
                f"พิกัดศุลกากร (HS Code): {hs_code} | ราคา CIF ประเมิน: {cif_val:,.2f} บาท",
                f"อากรขาเข้า (5%): {duty_amt:,.2f} บาท | ภาษีมูลค่าเพิ่ม (7%): {vat_imp:,.2f} บาท | รวมชำระสุทธิ: {amt} บาท",
                f"สถานที่รับมอบสินค้า: {addr}",
            ]
        elif variant == "property_lease_handover_form":
            doc_no = f"LSE-{year}-{rng.randint(10000, 99999)}"
            bldg = rng.choice([
                "อาคารสาทร ดิจิทัล ทาวเวอร์ ชั้น ๑๒ ยูนิต 1204",
                "อาคารพหลโยธิน บิสซิเนส พาร์ค ชั้น ๘ ยูนิต 802",
                "อาคารสุขุมวิท ออฟฟิศ สแควร์ ชั้น ๑๕ ยูนิต 1506",
            ])
            area_m2 = rng.randint(65, 320)
            rent_m = float(area_m2 * rng.choice([550, 650, 750]))
            deposit = round(rent_m * 3.0, 2)
            amt = f"{deposit:,.2f}"
            company = rng.choice(THAI_STORES)
            lines = [
                f"บันทึกการตรวจรับและส่งมอบพื้นที่เช่าสำนักงาน เลขที่สัญญา: {doc_no}",
                f"สถานที่เช่า: {bldg} | พื้นที่ใช้สอย: {area_m2} ตร.ม.",
                f"ผู้เช่า: {company} | ผู้รับมอบพื้นที่: {person} | วันที่: {day} {month} {year}",
                f"ค่าเช่ารายเดือน: {rent_m:,.2f} บาท | เงินประกันการเช่า (๓ เดือน): {amt} บาท",
                f"เลขมาตรวัดไฟฟ้าแรกรับ: {rng.randint(10200, 89500)} หน่วย | กุญแจและคีย์การ์ด: ๔ ชุด (ครบถ้วน)",
                f"หมายเหตุสภาพพื้นที่และที่อยู่ติดต่อ: {_clip_thai_text(note, 72)} ({addr})",
            ]
        elif variant == "social_security_contribution_form":
            doc_no = f"SSO110-{year}-{rng.randint(100000, 999999)}"
            emp_code = f"10-{rng.randint(1000000, 9999999)}-{rng.randint(0, 9)}"
            insured_cnt = rng.randint(8, 65)
            total_wage = float(insured_cnt * rng.randint(13500, 15000))
            emp_contrib = round(total_wage * 0.05, 2)
            tot_contrib = round(emp_contrib * 2.0, 2)
            amt = f"{tot_contrib:,.2f}"
            company = rng.choice(THAI_STORES)
            lines = [
                f"แบบแสดงรายการส่งเงินสมทบกองทุนประกันสังคม (สปส. ๑-๑๐) เลขที่รับ: {doc_no}",
                f"สถานประกอบการ: {company} | เลขที่บัญชีนายจ้าง: {emp_code}",
                f"ประจำงวดค่าจ้างเดือน: {month} พ.ศ. {year} | วันที่ยื่นแบบ: {day} {month} {year}",
                f"ผู้ยื่นรายการ/ฝ่ายบุคคล: {person} | จำนวนผู้ประกันตน: {insured_cnt} คน | ค่าจ้างรวม: {total_wage:,.2f} บาท",
                f"เงินสมทบส่วนผู้ประกันตน (5%): {emp_contrib:,.2f} บาท | ส่วนนายจ้าง (5%): {emp_contrib:,.2f} บาท | รวมนำส่ง: {amt} บาท",
                f"สถานที่ตั้งสถานประกอบการ: {addr}",
            ]
        elif variant == "hotel_guest_folio_registration":
            doc_no = f"HTL-{year}-{rng.randint(100000, 999999)}"
            hotel_name = rng.choice([
                "โรงแรมเจ้าพระยา แกรนด์ คอนเวนชัน เซ็นเตอร์ (สาขาเจริญกรุง)",
                "โรงแรมล้านนา เฮอริเทจ รีสอร์ท เชียงใหม่",
                "โรงแรมอันดามัน บีช วิลล่า แอนด์ สปา ภูเก็ต",
            ])
            room_no = f"{rng.randint(3, 18)}{rng.randint(1, 24):02d}"
            nights = rng.randint(1, 4)
            rate = float(rng.choice([1850, 2400, 3200, 4500]))
            room_tot = round(rate * nights, 2)
            svc_charge = round(room_tot * 0.10, 2)
            vat_h = round((room_tot + svc_charge) * 0.07, 2)
            grand_h = round(room_tot + svc_charge + vat_h, 2)
            amt = f"{grand_h:,.2f}"
            lines = [
                f"ใบลงทะเบียนผู้เข้าพักและสรุปรายการค่าที่พัก (Guest Folio) เลขที่: {doc_no}",
                f"สถานประกอบการโรงแรม: {hotel_name} | หมายเลขห้องพัก: {room_no}",
                f"ชื่อผู้เข้าพัก: {person} | เข้าพักวันที่: {day} {month} {year} (จำนวน {nights} คืน)",
                f"ที่อยู่ผู้เข้าพัก/ออกใบกำกับภาษี: {addr}",
                f"ค่าห้องพัก ({nights} คืน x {rate:,.2f}): {room_tot:,.2f} | ค่าบริการ 10%: {svc_charge:,.2f} | VAT 7%: {vat_h:,.2f} | รวมสุทธิ: {amt} บาท",
                f"หมายเหตุแขกผู้เข้าพัก: {_clip_thai_text(note, 78)}",
            ]
        elif variant == "vehicle_tax_compulsory_insurance":
            doc_no = f"DLT-{year}-{rng.randint(100000, 999999)}"
            plate_prefix = rng.choice(["กท", "ขก", "ชม", "นบ", "ชบ", "สข"])
            plate_no = f"{rng.randint(1, 9)}{plate_prefix} {rng.randint(1000, 9999)}"
            prb_no = f"PRB-{year}-{rng.randint(1000000, 9999999)}"
            tax_amt = rng.choice(["1,450.00", "2,180.00", "3,250.50", "890.00"])
            prb_amt = rng.choice(["645.21", "967.28", "1,182.35"])
            lines = [
                f"ใบเสร็จรับเงินค่าภาษีรถยนต์ประจำปีและ พ.ร.บ. คุ้มครองผู้ประสบภัยจากรถ เลขที่: {doc_no}",
                f"กรมการขนส่งทางบก | วันที่ชำระ: {day} {month} {year} | หมายเลขทะเบียน: {plate_no}",
                f"ผู้ครอบครองรถ: {person} | กรมธรรม์ พ.ร.บ. เลขที่: {prb_no}",
                f"ที่อยู่ตามเล่มทะเบียน: {addr}",
                f"ค่าภาษีรถประจำปี: {tax_amt} บาท | ค่าเบี้ย พ.ร.บ.: {prb_amt} บาท | ตรวจสภาพ (ตรอ.): ผ่านเกณฑ์",
                f"หมายเหตุนายทะเบียน: {_clip_thai_text(note, 78)}",
            ]
        elif variant == "building_permit_inspection":
            doc_no = f"อ1-{year}-{rng.randint(1000, 9999)}"
            area_sqm = rng.randint(120, 1850)
            bldg_type = rng.choice(["อาคารสำนักงาน คสล. ๓ ชั้น", "คลังสินค้าโครงสร้างเหล็กชั้นเดียว", "อาคารพาณิชย์ดัดแปลง ๔ ชั้น"])
            local_org = rng.choice(["สำนักการโยธา กรุงเทพมหานคร", "เทศบาลนครนนทบุรี", "เทศบาลเมืองศรีราชา", "เทศบาลนครหาดใหญ่"])
            lines = [
                f"ใบอนุญาตก่อสร้างและดัดแปลงอาคาร (แบบ อ.๑) เลขที่: {doc_no}",
                f"เจ้าพนักงานท้องถิ่น: {local_org} | ออกให้ ณ วันที่: {day} {month} {year}",
                f"ผู้รับใบอนุญาต: {person} | ประเภทอาคาร: {bldg_type}",
                f"สถานที่ก่อสร้าง: {addr}",
                f"พื้นที่ใช้สอยรวม: {area_sqm:,} ตารางเมตร | ค่าธรรมเนียมใบอนุญาต: {amt} บาท",
                f"เงื่อนไขความปลอดภัยและวิศวกรผู้ควบคุมงาน: {_clip_thai_text(note, 72)}",
            ]
        elif variant == "land_tax_assessment":
            doc_no = f"ภดส6-{year}-{rng.randint(10000, 99999)}"
            deed_no = f"{rng.randint(12000, 98999)}"
            land_use = rng.choice(["ที่อยู่อาศัย (อัตรา 0.02%)", "ประกอบพาณิชยกรรม (อัตรา 0.30%)", "เกษตรกรรม (ยกเว้นตามเกณฑ์)"])
            appraised = rng.randint(850_000, 12_500_000)
            local_org = rng.choice(["เทศบาลนครนนทบุรี", "เทศบาลนครเชียงใหม่", "องค์การบริหารส่วนตำบลบางพลี", "สำนักงานเขตพญาไท"])
            lines = [
                f"แบบแจ้งการประเมินภาษีที่ดินและสิ่งปลูกสร้าง (ภ.ด.ส. 6) เลขที่: {doc_no}",
                f"องค์กรปกครองส่วนท้องถิ่น: {local_org} | ปีภาษี พ.ศ. {year}",
                f"ผู้เสียภาษี: {person} | โฉนดที่ดินเลขที่: {deed_no}",
                f"ที่ตั้งทรัพย์สิน: {addr}",
                f"ประเภทการใช้ประโยชน์: {land_use} | ราคาประเมินทุนทรัพย์: {appraised:,}.00 บาท",
                f"ยอดภาษีที่ต้องชำระภายใน {day} {month} {year}: {amt} บาท | หมายเหตุ: {_clip_thai_text(note, 72)}",
            ]
        elif variant == "cooperative_dividend_slip":
            doc_no = f"COOP-{year}-{rng.randint(100000, 999999)}"
            mem_no = f"M-{rng.randint(10000, 99999)}"
            div_rate = rng.choice(["5.50%", "5.75%", "6.00%", "6.25%"])
            rebate_rate = rng.choice(["10.0%", "12.5%", "15.0%"])
            share_bal = rng.randint(50_000, 680_000)
            lines = [
                f"ใบแจ้งการจ่ายเงินปันผลและเงินเฉลี่ยคืนประจำปี สหกรณ์ออมทรัพย์ เลขที่: {doc_no}",
                f"ประจำปีบัญชี พ.ศ. {year} | วันที่โอนเข้าบัญชี: {day} {month} {year}",
                f"ชื่อสมาชิก: {person} | เลขทะเบียนสมาชิก: {mem_no}",
                f"ทุนเรือนหุ้นสะสม ณ สิ้นปี: {share_bal:,}.00 บาท | อัตราเงินปันผล: {div_rate} | เฉลี่ยคืน: {rebate_rate}",
                f"ยอดโอนสุทธิเข้าบัญชีธนาคาร: {amt} บาท (ที่อยู่สมาชิก: {addr})",
                f"หมายเหตุสหกรณ์: {_clip_thai_text(note, 88)}",
            ]
        elif variant == "customs_export_declaration":
            doc_no = f"EXP-{year}-{rng.randint(100000, 999999)}"
            hs_code = rng.choice(["8471.30.20", "8541.43.00", "1006.30.40", "9018.90.90"])
            port = rng.choice(["ท่าเรือแหลมฉบัง จ.ชลบุรี", "ท่าอากาศยานสุวรรณภูมิ", "ด่านศุลกากรกรุงเทพ (คลองเตย)"])
            exporter = rng.choice(THAI_STORES)
            net_kg = round(rng.uniform(18.5, 480.0), 1)
            lines = [
                f"ใบขนสินค้าขาออกอิเล็กทรอนิกส์ (e-Customs Export) เลขที่: {doc_no}",
                f"วันที่ยื่นใบขน: {day} {month} พ.ศ. {year} | ด่านตรวจปล่อย: {port}",
                f"ผู้ส่งออก (Exporter): {exporter} | ตัวแทนออกของ: {person}",
                f"พิกัดอัตราศุลกากร (HS Code): {hs_code} | น้ำหนักสุทธิ: {net_kg:,.1f} กก.",
                f"มูลค่าสินค้าตามราคา FOB: {amt} บาท (สกุลเงินบาทไทย — ผ่านพิธีการตรวจปล่อยแล้ว)",
                f"หมายเหตุบรรจุหีบห่อ: {_clip_thai_text(note, 92)}",
            ]
        elif variant == "warranty_repair_ticket":
            doc_no = f"SRV-{year}-{rng.randint(10000, 99999)}"
            center = rng.choice(THAI_STORES)
            dev_name = rng.choice([
                "เครื่องพิมพ์ใบเสร็จความร้อน Thermal 80mm",
                "เครื่องสแกนเอกสารความเร็วสูง Duplex 600 DPI",
                "ชุดอินเวอร์เตอร์โซลาร์เซลล์ Hybrid 5kW",
                "เครื่องสำรองไฟฟ้า True Online UPS 3kVA",
            ])
            serial = f"SN-{rng.randint(24, 26)}{rng.randint(100000, 999999)}"
            w_stat = rng.choice(["อยู่ในระยะรับประกันศูนย์ (ไม่คิดค่าแรง)", "นอกประกัน (เสนอราคาก่อนซ่อม)"])
            lines = [
                f"ใบรับซ่อมอุปกรณ์และตรวจสอบอาการ (Service Ticket) เลขที่: {doc_no}",
                f"ศูนย์บริการ: {center} | วันที่รับเครื่อง: {day} {month} พ.ศ. {year}",
                f"ชื่อลูกค้าผู้ส่งซ่อม: {person} | ที่อยู่จัดส่งคืน: {addr}",
                f"รุ่นอุปกรณ์: {dev_name} | หมายเลขเครื่อง: {serial}",
                f"สถานะการรับประกัน: {w_stat} | ประเมินค่าอะไหล่เบื้องต้น: {amt} บาท",
                f"อาการชำรุดที่แจ้ง: {_clip_thai_text(note, 92)}",
            ]
        elif variant == "leave_request_form":
            doc_no = f"LV-{year}-{rng.randint(10000, 99999)}"
            leave_kind = rng.choice(["ใบลาป่วย (Sick Leave)", "ใบลากิจส่วนตัว (Personal Leave)", "ใบลาพักผ่อนประจำปี (Annual Leave)"])
            leave_days = rng.randint(1, 5)
            end_day = min(28, day + leave_days - 1)
            dept = rng.choice(["ฝ่ายวิศวกรรมข้อมูล", "สำนักเทคโนโลยีดิจิทัล", "กองคลังและพัสดุ", "ศูนย์ปฏิบัติการความมั่นคงไซเบอร์"])
            deputy = rng.choice([n for n in THAI_NAMES if n != person])
            lines = [
                f"แบบใบลาปฏิบัติงาน ({leave_kind}) เลขที่รับ: {doc_no}",
                f"เขียนที่: {dept} | วันที่ยื่นใบลา: {day} {month} พ.ศ. {year}",
                f"ข้าพเจ้า: {person} | สังกัดหน่วยงาน: {dept}",
                f"ขอลาตั้งแต่วันที่: {day} {month} {year} ถึงวันที่ {end_day} {month} {year} (รวม {leave_days} วันทำการ)",
                f"ผู้ปฏิบัติงานแทนระหว่างลา: {deputy} | ที่อยู่ติดต่อได้: {addr}",
                f"เหตุผลการลา: {_clip_thai_text(note, 94)}",
            ]
        elif variant == "petty_cash_voucher":
            doc_no = f"PCV-{year}-{rng.randint(10000, 99999)}"
            dept = rng.choice(["ฝ่ายบริหารทั่วไป", "กองพัสดุและจัดซื้อ", "ฝ่ายปฏิบัติการระบบเครือข่าย", "ศูนย์วิจัยปัญญาประดิษฐ์"])
            item_name, u_price = rng.choice(THAI_ITEMS)
            qty = rng.randint(1, 3)
            pc_amt = round(min(4950.0, u_price * qty), 2)
            amt = f"{pc_amt:,.2f}"
            approver = rng.choice([n for n in THAI_NAMES if n != person])
            lines = [
                f"ใบสำคัญจ่ายเงินสดย่อย (Petty Cash Voucher) เลขที่: {doc_no}",
                f"วันที่จ่ายเงิน: {day} {month} พ.ศ. {year} | แผนกที่เบิก: {dept}",
                f"จ่ายให้แก่ (ผู้รับเงิน): {person} | ผู้อนุมัติวงเงินสดย่อย: {approver}",
                f"รายการค่าใช้จ่าย: {item_name} (จำนวน {qty} รายการ)",
                f"จำนวนเงินจ่ายสุทธิ: {amt} บาท (แนบใบเสร็จรับเงินฉบับจริงประกอบแล้ว)",
                f"หมายเหตุการเบิกจ่าย: {_clip_thai_text(note, 92)}",
            ]
        elif variant == "tax_withholding_cert":
            doc_no = f"WHT50-{year}-{rng.randint(10000, 99999)}"
            payer = rng.choice(THAI_STORES)
            gross_val = round(rng.uniform(3500.0, 85000.0), 2)
            wht_rate = rng.choice([1, 2, 3, 5])
            wht_val = round(gross_val * wht_rate / 100.0, 2)
            amt = f"{wht_val:,.2f}"
            income_type = rng.choice(["ค่าจ้างทำของ (มาตรา 40(2))", "ค่าบริการวิชาชีพอิสระ (มาตรา 40(6))", "ค่าเช่าทรัพย์สินและอุปกรณ์", "ค่าบริการขนส่งและโลจิสติกส์"])
            lines = [
                f"หนังสือรับรองการหักภาษี ณ ที่จ่าย (มาตรา 50 ทวิ) เลขที่: {doc_no}",
                f"ผู้มีหน้าที่หักภาษี ณ ที่จ่าย: {payer}",
                f"ผู้ถูกหักภาษี ณ ที่จ่าย: {person} | ที่อยู่: {addr}",
                f"ประเภทเงินได้พึงประเมิน: {income_type} | วันที่จ่าย: {day} {month} {year}",
                f"จำนวนเงินที่จ่าย: {gross_val:,.2f} บาท | อัตราหัก {wht_rate}% | ภาษีที่หักนำส่ง: {wht_val:,.2f} บาท",
                f"หมายเหตุผู้จ่ายเงิน: {_clip_thai_text(note, 94)}",
            ]
        elif variant == "academic_transcript_request":
            doc_no = f"REG-{year}-{rng.randint(10000, 99999)}"
            sid = f"6{rng.randint(5, 9)}{rng.randint(10000000, 99999999)}"
            faculty = rng.choice(["คณะวิศวกรรมศาสตร์", "คณะวิทยาศาสตร์และเทคโนโลยี", "คณะนิติศาสตร์", "คณะพาณิชยศาสตร์และการบัญชี"])
            copies = rng.randint(1, 5)
            lines = [
                f"คำร้องขอใบรายงานผลการศึกษา (Transcript Request) เลขที่: {doc_no}",
                f"วันที่ยื่นคำร้อง: {day} {month} พ.ศ. {year} | สำนักทะเบียนและประมวลผล",
                f"ชื่อ-สกุลนักศึกษา: {person} | รหัสนักศึกษา: {sid}",
                f"สังกัดคณะ: {faculty} | จำนวนที่ขอคัดสำเนา: {copies} ฉบับ (ภาษาไทย/อังกฤษ)",
                f"ที่อยู่จัดส่งเอกสาร: {addr}",
                f"ค่าธรรมเนียมรวม: {copies * 100:.2f} บาท | หมายเหตุ: {_clip_thai_text(note, 88)}",
            ]
        elif variant == "purchase_request":
            doc_no = f"PR-{year}-{rng.randint(10000, 99999)}"
            dept = rng.choice(["ฝ่ายวิศวกรรมข้อมูล", "ศูนย์ปฏิบัติการเครือข่าย", "กองพัสดุและจัดซื้อ", "ฝ่ายวิจัยปัญญาประดิษฐ์"])
            vendor = rng.choice(THAI_STORES)
            item_name, _ = rng.choice(THAI_ITEMS)
            qty = rng.randint(1, 10)
            lines = [
                f"ใบขอซื้อพัสดุและอุปกรณ์ (Purchase Request) เลขที่: {doc_no}",
                f"วันที่ขอซื้อ: {day} {month} พ.ศ. {year} | หน่วยงาน: {dept}",
                f"ผู้ขอเบิกจัดซื้อ: {person} | ผู้จำหน่ายที่เสนอ: {vendor}",
                f"รายการสินค้า: {item_name} (จำนวน {qty} หน่วย)",
                f"งบประมาณประมาณการรวม: {amt} บาท (รอผู้มีอำนาจลงนามอนุมัติ)",
                f"เหตุผลความจำเป็น: {_clip_thai_text(note, 96)}",
            ]
        elif variant == "saraban_memo":
            doc_no = f"ศธ 0512.{rng.randint(10, 99)}/{rng.randint(100, 9999)}"
            dept = rng.choice(["สำนักเทคโนโลยีดิจิทัล", "กองคลังและพัสดุ", "ฝ่ายวิจัยและพัฒนาข้อมูลเปิด", "ศูนย์ปฏิบัติการความมั่นคงไซเบอร์"])
            lines = [
                f"บันทึกข้อความ ส่วนราชการ: {dept}",
                f"ที่: {doc_no}  วันที่: {day} {month} พ.ศ. {year}",
                f"เรื่อง: ขออนุมัติเบิกจ่ายและรับรองเอกสารโครงการ",
                f"เรียน: ผู้อำนวยการ{dept}",
                f"ผู้เสนอเรื่อง: {person} | วงเงิน: {amt} บาท",
                f"รายละเอียด: {_clip_thai_text(note, 98)}",
            ]
        elif variant == "shipping_slip":
            doc_no = f"TH-SHIP-{rng.randint(2567, 2570)}-{rng.randint(10000, 99999)}"
            weight = f"{rng.uniform(0.3, 18.5):.2f}"
            lines = [
                f"ใบนำส่งพัสดุ (Delivery Note) เลขที่: {doc_no}",
                f"วันที่จัดส่ง: {day} {month} พ.ศ. {year}",
                f"ผู้รับปลายทาง: {person}",
                f"ที่อยู่จัดส่ง: {addr}",
                f"น้ำหนักสุทธิ: {weight} กก. | เก็บเงินปลายทาง: {amt} บาท",
                f"หมายเหตุผู้ส่ง: {_clip_thai_text(note, 98)}",
            ]
        elif variant == "utility_bill_notice":
            doc_no = f"UTIL-{year}-{rng.randint(100000, 999999)}"
            prev_u = rng.randint(1200, 8400)
            used_u = rng.randint(85, 680)
            curr_u = prev_u + used_u
            lines = [
                f"ใบแจ้งค่าสาธารณูปโภค (ไฟฟ้า/น้ำประปา) เลขที่ใบแจ้ง: {doc_no}",
                f"รอบบิลประจำเดือน: {month} พ.ศ. {year} | ครบกำหนดชำระ: {min(28, day + 7)} {month} {year}",
                f"ชื่อผู้ใช้บริการ: {person}",
                f"สถานที่ติดตั้งมิเตอร์: {addr}",
                f"เลขมิเตอร์ครั้งก่อน: {prev_u:,} | ครั้งหลัง: {curr_u:,} | ใช้ไป: {used_u:,} หน่วย",
                f"ยอดรวมที่ต้องชำระทั้งสิ้น (รวม VAT 7%): {amt} บาท",
            ]
        elif variant == "bank_transfer_slip":
            doc_no = f"PPAY-{year}-{rng.randint(1000000, 9999999)}"
            hr = rng.randint(7, 22)
            mn = rng.randint(10, 59)
            payee_org = rng.choice(THAI_STORES)
            lines = [
                f"หลักฐานการโอนเงินอิเล็กทรอนิกส์ (PromptPay Slip) สำเร็จ",
                f"รหัสอ้างอิงรายการ (Ref): {doc_no} | วันที่: {day} {month} {year} เวลา {hr:02d}:{mn:02d} น.",
                f"จากบัญชี: {person} (xxx-x-x{rng.randint(1000, 9999)}-x)",
                f"ไปยังบัญชีรับโอน: {payee_org}",
                f"จำนวนเงินโอน: {amt} บาท | ค่าธรรมเนียม: 0.00 บาท",
                f"บันทึกช่วยจำ: {_clip_thai_text(note, 92)}",
            ]
        else:
            doc_no = f"TH-FRM-{rng.randint(2567, 2570)}-{rng.randint(10000, 99999)}"
            lines = [
                f"แบบฟอร์มบันทึกข้อมูล เลขที่: {doc_no}",
                f"วันที่: {day} {month} พ.ศ. {year}",
                f"ชื่อผู้ยื่นคำขอ: {person}",
                f"ที่อยู่ติดต่อ: {addr}",
                f"จำนวนเงินรวม: {amt} บาท",
                f"หมายเหตุ: {_clip_thai_text(note, 98)}",
            ]
        if use_thai_digits:
            lines = [_to_thai_digits_natural(ln) for ln in lines]
            doc_no = _to_thai_digits_natural(doc_no)
            amt = _to_thai_digits_natural(amt)
        raw = "\n".join(lines)
        return {
            "doc_type": "handwriting_form",
            "preferred_style": "handwriting",
            "text": raw,
            "markdown": f"### {lines[0]}\n" + "\n".join(f"- {ln}" for ln in lines[1:]),
            "structured": {"doc_no": doc_no, "applicant": person, "amount_thb": amt, "variant": variant},
            "paper": rng.choice(["ruled", "dotted_form", "cream", "white"]),
        }

    if mode == "thai_receipt_invoice":
        dom = rng.choice(THAI_RECEIPT_DOMAINS)
        store = rng.choice(dom["stores"])
        inv_id = f"INV-{rng.randint(2025, 2027)}-{rng.randint(100000, 999999)}"
        # Synthetic juristic-entity prefix (0105599...) so it never collides with citizen IDs [1-8]\d{12}
        tax_id = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
        items = rng.sample(dom["items"], k=rng.randint(2, min(4, len(dom["items"]))))
        subtotal = 0.0
        item_lines = []
        md_rows = ["| รายการ | จำนวน | ราคาต่อหน่วย | รวม |", "|---|---:|---:|---:|"]
        for name, unit_price in items:
            qty = rng.randint(1, 4)
            line_tot = qty * unit_price
            subtotal += line_tot
            item_lines.append(f"{name} x{qty}    {line_tot:,.2f}")
            md_rows.append(f"| {name} | {qty} | {unit_price:,.2f} | {line_tot:,.2f} |")
        vat = round(subtotal * 0.07, 2)
        grand = round(subtotal + vat, 2)
        lines = [
            store,
            f"เลขประจำตัวผู้เสียภาษี: {tax_id}",
            f"ใบกำกับภาษีอย่างย่อ #{inv_id}",
            "----------------------------------------",
            *item_lines,
            "----------------------------------------",
            f"ยอดรวมก่อนภาษี: {subtotal:,.2f} บาท",
            f"ภาษีมูลค่าเพิ่ม 7%: {vat:,.2f} บาท",
            f"ยอดสุทธิ (Total): {grand:,.2f} บาท",
        ]
        raw = "\n".join(lines)
        md = f"## {store}\n- เลขผู้เสียภาษี: `{tax_id}`\n- เลขที่ใบเสร็จ: `{inv_id}`\n\n" + "\n".join(md_rows) + f"\n\n**ยอดสุทธิ: {grand:,.2f} บาท** (รวม VAT {vat:,.2f} บาท)"
        return {
            "doc_type": "thai_receipt_invoice",
            "preferred_style": rng.choice(["receipt", "document", "handwriting"]),
            "text": raw,
            "markdown": md,
            "structured": {"merchant": store, "invoice_id": inv_id, "tax_id": tax_id, "subtotal": subtotal, "vat": vat, "total": grand},
            "paper": rng.choice(["thermal", "white", "cream"]),
        }

    if mode == "thai_medical_slip":
        hosp = rng.choice(THAI_HOSPITALS)
        hn = f"HN-{rng.randint(66, 69)}-{rng.randint(100000, 999999)}"
        patient = rng.choice(THAI_NAMES)
        diag, allergy = rng.choice(THAI_DIAGNOSES)
        sys_bp = rng.randint(108, 138)
        dia_bp = rng.randint(68, 88)
        pulse = rng.randint(64, 92)
        temp_c = round(rng.uniform(36.4, 38.2), 1)
        weight_kg = round(rng.uniform(48.0, 84.5), 1)
        day = rng.randint(1, 28)
        month = rng.choice(["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."])
        year = rng.randint(2568, 2570)
        doc_lic = f"ว.{rng.randint(21000, 78999)}"
        med_variant = rng.choice([
            "opd_rx",
            "clinical_lab_slip",
            "medical_certificate",
            "pharmacy_label",
            "appointment_slip",
            "ipd_discharge_summary",
            "vaccination_record",
            "er_triage_referral_slip",
            "dental_treatment_claim_slip",
            "physical_therapy_rehab_slip",
            "ophthalmic_optometry_rx_slip",
            "hemodialysis_session_slip",
            "antenatal_anc_followup_slip",
            "radiology_imaging_report_slip",
        ])
        if med_variant in ("ipd_discharge_summary", "er_triage_referral_slip", "hemodialysis_session_slip", "antenatal_anc_followup_slip", "radiology_imaging_report_slip") and hosp.startswith(("ร้านขายยา", "คลินิก")):
            hosp = rng.choice([h for h in THAI_HOSPITALS if h.startswith(("โรงพยาบาล", "ศูนย์การแพทย์"))])
        if med_variant == "antenatal_anc_followup_slip":
            anc_id = f"ANC-{year}-{rng.randint(10000, 99999)}"
            patient = rng.choice([
                "นางสาวพิมพ์ชนก ศรีสุวรรณ",
                "นางกัญญาณัฐ วงศ์สวัสดิ์",
                "นางสาวชนิกานต์ เจริญสุข",
                "นางปาริชาติ เลิศรัตนกุล",
                "นางสาวณัฐณิชา เกียรติดำรง",
                "นางสุภัสสรา อัศวเมธี",
            ])
            ga_weeks = rng.randint(16, 37)
            gravida_para = rng.choice(["G1P0", "G2P1", "G3P2"])
            fhs_bpm = rng.randint(132, 156)
            fundal_cm = ga_weeks + rng.choice([-1, 0, 1])
            urine_screen = rng.choice(["Albumin: Negative / Sugar: Negative", "Albumin: Trace / Sugar: Negative"])
            supp_rx = rng.choice([
                "Triferdine 1 เม็ด หลังอาหารเช้า + Calcium Carbonate 1,000 มก. หลังอาหารเที่ยง",
                "Obimin-AZ 1 เม็ด หลังอาหารเช้า + Folic Acid 5 มก. วันละ 1 เม็ด",
                "Ferrous Fumarate 200 มก. 1 เม็ด + แคลเซียมเสริมสร้างกระดูกทารกวันละ 1 เม็ด",
            ])
            next_wks = 2 if ga_weeks >= 30 else 4
            hdr_lines = [
                f"{hosp} (คลินิกฝากครรภ์คุณภาพ)",
                f"ใบบันทึกการฝากครรภ์และคัดกรองสุขภาพมารดา-ทารก (ANC Slip) | เลขที่: {anc_id} | HN: {hn}",
                f"ชื่อผู้ฝากครรภ์: {patient} ({gravida_para}) | วันที่ตรวจ: {day} {month} {year} | สูติแพทย์ ({doc_lic}) | แพ้ยา: {allergy}",
            ]
            tbl_rows = [
                ["อายุครรภ์ / ครรภ์ที่", "ความดัน / น้ำหนักมารดา", "ยอดมดลูก / หัวใจทารก", "ผลตรวจปัสสาวะคัดกรอง", "ยาบำรุงครรภ์และการนัดหมาย"],
                [f"GA {ga_weeks} สัปดาห์ ({gravida_para})", f"BP {sys_bp}/{dia_bp} mmHg / {weight_kg} กก.", f"FH {fundal_cm} ซม. / FHS {fhs_bpm} ครั้ง/นาที", urine_screen, f"{supp_rx} (นัดอีก {next_wks} สัปดาห์)"],
            ]
            if ga_weeks >= 28:
                ftr_lines = ["คำแนะนำมารดาตั้งครรภ์: นับลูกดิ้นทุกวันหลังมื้ออาหาร หากลูกดิ้นน้อยกว่า 10 ครั้งใน 12 ชั่วโมงให้มาพบแพทย์ทันที"]
            else:
                ftr_lines = ["คำแนะนำมารดาตั้งครรภ์: รับประทานยาบำรุงครรภ์สม่ำเสมอ หากมีเลือดออกผิดปกติ ปวดท้องรุนแรง หรือน้ำเดินก่อนกำหนดให้มาพบแพทย์ทันที"]
            lines = [
                *hdr_lines,
                f"อายุครรภ์: GA {ga_weeks} สัปดาห์ ({gravida_para}) | BP {sys_bp}/{dia_bp} mmHg | น้ำหนัก {weight_kg} กก. | ยอดมดลูก {fundal_cm} ซม. | หัวใจทารก {fhs_bpm} ครั้ง/นาที",
                f"ผลปัสสาวะ: {urine_screen} | ยาบำรุงครรภ์: {supp_rx} | นัดตรวจอีก {next_wks} สัปดาห์",
                *ftr_lines,
            ]
            md = (
                f"## {hosp} (คลินิกฝากครรภ์คุณภาพ)\n"
                f"- **เลขบันทึกฝากครรภ์**: `{anc_id}` | **HN**: `{hn}` | **มารดา**: {patient} (`{gravida_para}`) | **สูติแพทย์**: `{doc_lic}`\n"
                f"- **วันที่ตรวจ**: {day} {month} {year} | **ประวัติแพ้ยา**: {allergy}\n\n"
                "| อายุครรภ์ / ครรภ์ที่ | ความดัน / น้ำหนักมารดา | ยอดมดลูก / หัวใจทารก | ผลตรวจปัสสาวะคัดกรอง | ยาบำรุงครรภ์และการนัดหมาย |\n"
                "|---|---|---|---|\n".replace("|---|---|---|---|", "|---|---|---|---|---|")
                + f"| GA {ga_weeks} สัปดาห์ ({gravida_para}) | BP {sys_bp}/{dia_bp} mmHg / {weight_kg} กก. | FH {fundal_cm} ซม. / FHS {fhs_bpm} ครั้ง/นาที | {urine_screen} | {supp_rx} (นัดอีก {next_wks} สัปดาห์) |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["C", "R", "R", "C", "L"]
            struct_payload = {"hospital": hosp, "anc_id": anc_id, "hn": hn, "patient": patient, "variant": med_variant, "ga_weeks": ga_weeks, "fhs_bpm": fhs_bpm, "fundal_cm": fundal_cm}
        elif med_variant == "radiology_imaging_report_slip":
            rad_id = f"RAD-{year}-{rng.randint(10000, 99999)}"
            rad_studies = [
                (
                    "เอกซเรย์ทรวงอกท่าตรง (Chest PA Upright)",
                    "เนื้อปอดทั้งสองข้างใส ไม่พบรอยฝ้าทึบหรือก้อนผิดปกติ เงาหัวใจขนาดปกติ (CTR 0.46) มุมชายปอดชัดเจน",
                    "ไม่พบรอยโรคปอดอักเสบเฉียบพลันหรือภาวะน้ำในช่องเยื่อหุ้มปอด (Normal Chest Radiography)",
                ),
                (
                    "อัลตราซาวด์ช่องท้องส่วนบน (Ultrasound Upper Abdomen)",
                    "ตับขนาดปกติ ขอบเรียบ เนื้อตับสะท้อนเสียงเพิ่มขึ้นเล็กน้อย ถุงน้ำดีผนังไม่หนา ไม่พบนิ่ว ท่อน้ำดีไม่ขยาย",
                    "ไขมันพอกตับระดับเล็กน้อย (Mild Hepatic Steatosis) ไม่พบนิ่วในถุงน้ำดีหรือท่อน้ำดีอุดตัน",
                ),
                (
                    "ตรวจวัดความหนาแน่นมวลกระดูก (Bone Mineral Density DXA)",
                    "กระดูกสันหลังส่วนเอว L1-L4 ค่า T-score = -0.8 SD และคอกระดูกต้นขาซ้าย ค่า T-score = -0.9 SD",
                    "ความหนาแน่นมวลกระดูกอยู่ในเกณฑ์ปกติตามช่วงวัย (Normal Bone Mineral Density)",
                ),
            ]
            study_name, rad_finding, rad_impr = rng.choice(rad_studies)
            hdr_lines = [
                f"{hosp} (กลุ่มงานรังสีวิทยาและภาพวินิจฉัย)",
                f"ใบรายงานผลตรวจทางรังสีวินิจฉัย (Radiology Report) | เลขที่ตรวจ: {rad_id} | HN: {hn}",
                f"ผู้รับการตรวจ: {patient} | วันที่ตรวจ: {day} {month} {year} | รังสีแพทย์ผู้แปลผล ({doc_lic})",
            ]
            tbl_rows = [
                ["รายการตรวจทางรังสีวิทยา", "สิ่งที่ตรวจพบ (Radiologic Findings)", "สรุปความเห็นรังสีแพทย์ (Impression)"],
                [study_name, rad_finding, rad_impr],
            ]
            ftr_lines = [f"ประวัติแพ้สารทึบรังสี/แพ้ยา: {allergy} | รายงานผลผ่านระบบ PACS ยืนยันความถูกต้องเรียบร้อยแล้ว"]
            lines = [
                *hdr_lines,
                f"รายการตรวจ: {study_name}",
                f"สิ่งที่ตรวจพบ: {rad_finding}",
                f"สรุปความเห็นรังสีแพทย์: {rad_impr}",
                *ftr_lines,
            ]
            md = (
                f"## {hosp} (กลุ่มงานรังสีวิทยาและภาพวินิจฉัย)\n"
                f"- **เลขที่ตรวจรังสี**: `{rad_id}` | **HN**: `{hn}` | **ผู้รับการตรวจ**: {patient} | **รังสีแพทย์**: `{doc_lic}`\n"
                f"- **วันที่ตรวจ**: {day} {month} {year} | **ประวัติแพ้ยา/สารทึบรังสี**: {allergy}\n\n"
                "| รายการตรวจทางรังสีวิทยา | สิ่งที่ตรวจพบ (Radiologic Findings) | สรุปความเห็นรังสีแพทย์ (Impression) |\n"
                "|---|---|---|\n"
                f"| {study_name} | {rad_finding} | {rad_impr} |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["L", "L", "L"]
            struct_payload = {"hospital": hosp, "rad_id": rad_id, "hn": hn, "patient": patient, "variant": med_variant, "modality": study_name, "impression": rad_impr}
        elif med_variant == "hemodialysis_session_slip":
            hd_id = f"HD-{year}-{rng.randint(10000, 99999)}"
            hd_hosp = rng.choice([h for h in THAI_HOSPITALS if h.startswith(("โรงพยาบาลทั่วไป", "โรงพยาบาลชุมชน", "ศูนย์การแพทย์"))])
            dry_wt = round(rng.uniform(50.0, 76.0), 1)
            uf_goal_ml = rng.choice([1800, 2000, 2200, 2500, 2800])
            uf_actual_ml = uf_goal_ml - rng.choice([0, 0, 50, 100])
            pre_wt = round(dry_wt + (uf_goal_ml / 1000.0), 2)
            post_wt = round(pre_wt - (uf_actual_ml / 1000.0), 2)
            qb_rate = rng.choice([280, 300, 320, 350])
            post_sys = max(104, sys_bp - rng.randint(4, 14))
            post_dia = max(64, dia_bp - rng.randint(2, 8))
            access_type = rng.choice(["AVF แขนซ้าย (Left Radiocephalic)", "AVF แขนขวา (Right Brachiocephalic)", "AVG แขนซ้าย"])
            hdr_lines = [
                f"{hd_hosp} (หน่วยไตเทียม)",
                f"ใบบันทึกการฟอกเลือดด้วยเครื่องไตเทียม (Hemodialysis Record) | เลขที่: {hd_id} | HN: {hn}",
                f"ผู้ป่วย: {patient} | วันที่ฟอกเลือด: {day} {month} {year} (รอบ 4.0 ชม.) | แพทย์โรคไต ({doc_lic}) | เส้นเลือด: {access_type}",
            ]
            tbl_rows = [
                ["พารามิเตอร์คลินิก", "ก่อนฟอก (Pre-HD)", "หลังฟอก (Post-HD)", "ค่าตั้งเครื่อง / เป้าหมาย", "ผลการประเมิน"],
                ["น้ำหนักตัวผู้ป่วย (Weight)", f"{pre_wt:.2f} กก.", f"{post_wt:.2f} กก.", f"Dry Weight {dry_wt:.1f} กก.", "ตามเกณฑ์เป้าหมาย"],
                ["ปริมาตรดึงน้ำสุทธิ (UF Volume)", "0 มล.", f"{uf_actual_ml:,} มล.", f"UF Goal {uf_goal_ml:,} มล.", "สมดุลสารน้ำปกติ"],
                ["ความดันโลหิต / อัตราไหลเลือด", f"{sys_bp}/{dia_bp} mmHg", f"{post_sys}/{post_dia} mmHg", f"Qb {qb_rate} / Qd 500 มล./นาที", "สัญญาณชีพคงที่"],
            ]
            ftr_lines = [f"ห้ามวัดความดันหรือเจาะเลือดแขนข้างที่มีเส้นฟอกเลือด ({access_type}) | นัดฟอกเลือดครั้งถัดไปตามตารางประจำสัปดาห์"]
            lines = [
                *hdr_lines,
                f"น้ำหนักก่อนฟอก: {pre_wt:.2f} กก. | หลังฟอก: {post_wt:.2f} กก. | Dry Weight: {dry_wt:.1f} กก. | ดึงน้ำสุทธิ: {uf_actual_ml:,}/{uf_goal_ml:,} มล.",
                f"ความดันโลหิตก่อนฟอก: {sys_bp}/{dia_bp} mmHg | หลังฟอก: {post_sys}/{post_dia} mmHg | Qb {qb_rate} / Qd 500 มล./นาที",
                *ftr_lines,
            ]
            md = (
                f"## {hd_hosp} (หน่วยไตเทียม)\n"
                f"- **เลขที่ใบบันทึกไตเทียม**: `{hd_id}` | **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **แพทย์โรคไต**: `{doc_lic}`\n"
                f"- **วันที่ฟอกเลือด**: {day} {month} {year} (4.0 ชม.) | **เส้นเลือดฟอกไต**: {access_type}\n\n"
                "| พารามิเตอร์คลินิก | ก่อนฟอก (Pre-HD) | หลังฟอก (Post-HD) | ค่าตั้งเครื่อง / เป้าหมาย | ผลการประเมิน |\n"
                "|---|---:|---:|---:|---|\n"
                f"| น้ำหนักตัวผู้ป่วย (Weight) | {pre_wt:.2f} กก. | {post_wt:.2f} กก. | Dry Weight {dry_wt:.1f} กก. | ตามเกณฑ์เป้าหมาย |\n"
                f"| ปริมาตรดึงน้ำสุทธิ (UF Volume) | 0 มล. | {uf_actual_ml:,} มล. | UF Goal {uf_goal_ml:,} มล. | สมดุลสารน้ำปกติ |\n"
                f"| ความดันโลหิต / อัตราไหลเลือด | {sys_bp}/{dia_bp} mmHg | {post_sys}/{post_dia} mmHg | Qb {qb_rate} / Qd 500 มล./นาที | สัญญาณชีพคงที่ |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["L", "R", "R", "R", "C"]
            struct_payload = {
                "hospital": hd_hosp,
                "hd_id": hd_id,
                "hn": hn,
                "patient": patient,
                "variant": med_variant,
                "dry_weight_kg": dry_wt,
                "pre_weight_kg": pre_wt,
                "post_weight_kg": post_wt,
                "uf_actual_ml": uf_actual_ml,
                "uf_goal_ml": uf_goal_ml,
            }
        elif med_variant == "ophthalmic_optometry_rx_slip":
            opt_id = f"OPT-{year}-{rng.randint(10000, 99999)}"
            opt_lic = f"นทัศน์.{rng.randint(1010, 4999)}"
            eye_hosp = hosp if hosp.startswith(("โรงพยาบาลทั่วไป", "ศูนย์การแพทย์")) else rng.choice(THAI_EYE_CLINICS)
            od_sph = rng.choice(["-1.25", "-2.00", "-2.75", "-3.50", "+1.00", "+1.50"])
            os_sph = rng.choice(["-1.50", "-2.25", "-2.75", "-3.25", "+1.25", "+1.75"])
            od_cyl = rng.choice(["-0.50", "-0.75", "-1.00", "-1.25", "0.00"])
            os_cyl = rng.choice(["-0.50", "-0.75", "-1.25", "0.00"])
            od_ax = str(rng.choice([90, 95, 165, 175, 180])) if od_cyl != "0.00" else "-"
            os_ax = str(rng.choice([85, 90, 170, 175, 180])) if os_cyl != "0.00" else "-"
            lens_spec = rng.choice([
                "เลนส์มัลติโค้ทกรองแสงสีฟ้า ย่อบาง Index 1.60 ป้องกันรังสี UV400",
                "เลนส์โปรเกรสซีฟไร้รอยต่อ มุมมองกว้างพิเศษ Index 1.67 เคลือบกันรอยขีดข่วน",
                "เลนส์เปลี่ยนสีอัตโนมัติเมื่อออกแดด (Photochromic Gray) Index 1.56",
            ])
            add_pwr = rng.choice(["+1.25", "+1.75", "+2.00", "+2.25"]) if "โปรเกรสซีฟ" in lens_spec else rng.choice(["-", "+1.25", "+1.75"])
            pd_half = round(rng.uniform(30.5, 33.5), 1)
            pd_tot = round(pd_half * 2.0, 1)
            hdr_lines = [
                eye_hosp,
                f"ใบตรวจวัดสายตาและสั่งตัดเลนส์แว่นตา (Optometry Rx) | เลขที่: {opt_id} | HN: {hn}",
                f"ผู้รับบริการ: {patient} | วันที่วัดสายตา: {day} {month} {year} | นักทัศนมาตร ({opt_lic}) | PD รวม: {pd_tot:.1f} มม.",
            ]
            tbl_rows = [
                ["ข้างตา (Eye)", "ค่าสายตา (SPH)", "สายตาเอียง (CYL)", "องศาเอียง (AXIS)", "ค่าอ่านใกล้ (ADD)", "ระยะรูม่านตา (PD)"],
                ["ตาขวา (OD)", f"{od_sph} D", f"{od_cyl} D", f"{od_ax}°" if od_ax != "-" else "-", add_pwr, f"{pd_half:.1f} มม."],
                ["ตาซ้าย (OS)", f"{os_sph} D", f"{os_cyl} D", f"{os_ax}°" if os_ax != "-" else "-", add_pwr, f"{pd_half:.1f} มม."],
            ]
            ftr_lines = [f"ชนิดเลนส์ที่สั่งตัด: {lens_spec} | แนะนำตรวจวัดสายตาซ้ำทุก 12 เดือน"]
            lines = [
                *hdr_lines,
                f"ตาขวา (OD): SPH {od_sph} D, CYL {od_cyl} D, AXIS {od_ax}, ADD {add_pwr}, PD {pd_half:.1f} มม.",
                f"ตาซ้าย (OS): SPH {os_sph} D, CYL {os_cyl} D, AXIS {os_ax}, ADD {add_pwr}, PD {pd_half:.1f} มม.",
                *ftr_lines,
            ]
            md = (
                f"## {eye_hosp}\n"
                f"- **เลขที่ใบวัดสายตา**: `{opt_id}` | **HN**: `{hn}` | **ผู้รับบริการ**: {patient} | **นักทัศนมาตร**: `{opt_lic}`\n"
                f"- **วันที่วัดสายตา**: {day} {month} {year} | **ระยะห่างรูม่านตารวม (PD)**: `{pd_tot:.1f} มม.`\n\n"
                "| ข้างตา (Eye) | ค่าสายตา (SPH) | สายตาเอียง (CYL) | องศาเอียง (AXIS) | ค่าอ่านใกล้ (ADD) | ระยะรูม่านตา (PD) |\n"
                "|---|---:|---:|---:|---:|---:|\n"
                f"| ตาขวา (OD) | {od_sph} D | {od_cyl} D | {od_ax + '°' if od_ax != '-' else '-'} | {add_pwr} | {pd_half:.1f} มม. |\n"
                f"| ตาซ้าย (OS) | {os_sph} D | {os_cyl} D | {os_ax + '°' if os_ax != '-' else '-'} | {add_pwr} | {pd_half:.1f} มม. |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["C", "R", "R", "C", "C", "R"]
            struct_payload = {"hospital": eye_hosp, "opt_id": opt_id, "hn": hn, "patient": patient, "variant": med_variant, "od_sph": od_sph, "os_sph": os_sph, "pd_total_mm": pd_tot}
        elif med_variant == "dental_treatment_claim_slip":
            dent_id = f"DNT-{year}-{rng.randint(10000, 99999)}"
            dent_lic = f"ท.{rng.randint(11000, 34999)}"
            dent_hosp = hosp if hosp.startswith(("โรงพยาบาลทั่วไป", "โรงพยาบาลชุมชน", "ศูนย์การแพทย์")) else rng.choice(THAI_DENTAL_CLINICS)
            proc_pool = [
                ("#16, #26", "ขูดหินปูนทั้งปากและขัดฟันขจัดคราบจุลินทรีย์ (Full-Mouth Scaling)", 900.0),
                ("#36", "อุดฟันวัสดุสีเหมือนฟันชนิดบ่มด้วยแสง 2 ด้าน (Composite Filling)", 1200.0),
                ("#48", "ถอนฟันกรามซี่ในร่วมกับยาชาเฉพาะที่และผ้าก๊อซห้ามเลือด", 1500.0),
                ("#24", "เคลือบหลุมร่องฟันและทาฟลูออไรด์วานิชป้องกันฟันผุ", 650.0),
                ("#38", "เอกซเรย์ฟิล์มเล็กในช่องปาก (Periapical X-Ray) และตรวจประเมินรากฟัน", 350.0),
            ]
            picked_dent = rng.sample(proc_pool, k=2)
            tot_dent = round(sum(x[2] for x in picked_dent), 2)
            sso_claim = round(min(900.0, tot_dent), 2)
            copay_thb = round(max(0.0, tot_dent - sso_claim), 2)
            hdr_lines = [
                dent_hosp,
                f"ใบแจ้งรายการรักษาทันตกรรมและใช้สิทธิประกันสังคม | เลขที่: {dent_id} | HN: {hn}",
                f"ผู้รับบริการ: {patient} | วันที่รักษา: {day} {month} {year} | ทันตแพทย์ ({dent_lic}) | แพ้ยา: {allergy}",
            ]
            tbl_rows = [["ตำแหน่งซี่ฟัน", "รายการหัตถการทันตกรรม", "ค่ารักษา (บาท)", "เบิกประกันสังคม", "ชำระส่วนเกิน"]]
            md_tbl = [
                "| ตำแหน่งซี่ฟัน | รายการหัตถการทันตกรรม | ค่ารักษา (บาท) | เบิกประกันสังคม | ชำระส่วนเกิน |",
                "|---|---|---:|---:|---:|",
            ]
            body_lines = []
            rem_sso = sso_claim
            for t_pos, p_desc, p_fee in picked_dent:
                use_sso = round(min(rem_sso, p_fee), 2)
                rem_sso = round(rem_sso - use_sso, 2)
                row_copay = round(p_fee - use_sso, 2)
                tbl_rows.append([t_pos, p_desc, f"{p_fee:,.2f}", f"{use_sso:,.2f}", f"{row_copay:,.2f}"])
                md_tbl.append(f"| `{t_pos}` | {p_desc} | {p_fee:,.2f} | {use_sso:,.2f} | {row_copay:,.2f} |")
                body_lines.append(f"{t_pos} {p_desc}: {p_fee:,.2f} บาท (เบิก ม.33/39 {use_sso:,.2f}, ชำระเอง {row_copay:,.2f})")
            tbl_rows.append(["รวมสุทธิ", "รวมค่ารักษาทันตกรรมและยอดชำระส่วนเกินสุทธิ", f"{tot_dent:,.2f}", f"{sso_claim:,.2f}", f"{copay_thb:,.2f}"])
            md_tbl.append(f"| **รวมสุทธิ** | **รวมค่ารักษาทันตกรรมและยอดชำระส่วนเกินสุทธิ** | **{tot_dent:,.2f}** | **{sso_claim:,.2f}** | **{copay_thb:,.2f}** |")
            ftr_lines = [f"สิทธิประกันสังคม มาตรา 33/39 เบิกตรง {sso_claim:,.2f} บาท | ผู้ป่วยชำระส่วนเกินสุทธิ {copay_thb:,.2f} บาท"]
            lines = [*hdr_lines, *body_lines, *ftr_lines]
            md = (
                f"## {dent_hosp}\n"
                f"- **เลขที่ใบทันตกรรม**: `{dent_id}` | **HN**: `{hn}` | **ผู้รับบริการ**: {patient} | **ทันตแพทย์**: `{dent_lic}`\n"
                f"- **วันที่รักษา**: {day} {month} {year} | **ประวัติแพ้ยา**: {allergy}\n\n"
                + "\n".join(md_tbl)
                + f"\n\n*{ftr_lines[0]}*"
            )
            col_align = ["C", "L", "R", "R", "R"]
            struct_payload = {"hospital": dent_hosp, "dental_id": dent_id, "hn": hn, "patient": patient, "variant": med_variant, "total_fee_thb": tot_dent, "sso_claim_thb": sso_claim, "copay_thb": copay_thb}
        elif med_variant == "physical_therapy_rehab_slip":
            pt_id = f"PT-{year}-{rng.randint(10000, 99999)}"
            pt_lic = f"กภ.{rng.randint(10500, 28999)}"
            rehab_hosp = hosp if not hosp.startswith("ร้านขายยา") else "โรงพยาบาลเฉพาะทางเวชศาสตร์ฟื้นฟู ปทุมวัน"
            vas_pre = rng.randint(5, 8)
            vas_post = max(1, vas_pre - rng.randint(2, 4))
            pt_pool = [
                ("ประคบแผ่นความร้อนชื้น (Hydrocollator Hot Pack)", "กล้ามเนื้อหลังส่วนล่างและสะบัก", "20 นาที", "กล้ามเนื้อคลายตัวดี"),
                ("อัลตราซาวด์บำบัดคลื่นลึก (Ultrasound 1 MHz, 1.2 W/cm²)", "จุดกดเจ็บเอ็นข้อไหล่และบ่า", "8 นาที", "ลดปวดตึงเฉพาะจุด"),
                ("กระตุ้นไฟฟ้าลดปวดผ่านผิวหนัง (TENS 100 Hz)", "แนวเส้นประสาทเอว-สะโพก", "15 นาที", "อาการชาร้าวลดลง"),
                ("ดึงกระดูกสันหลังส่วนเอวด้วยเครื่องอัตโนมัติ (Pelvic Traction)", "ระดับข้อต่อ L4-L5", "15 นาที", "พิสัยก้มเงยดีขึ้น"),
                ("ฝึกยืดเหยียดกล้ามเนื้อและปรับสมดุลท่าทาง (Therapeutic Exercise)", "แกนกลางลำตัวและคอ-บ่า", "15 นาที", "ทำท่าบริหารเองได้ถูกต้อง"),
            ]
            picked_pt = rng.sample(pt_pool, k=3)
            hdr_lines = [
                rehab_hosp,
                f"ใบบันทึกหัตถการกายภาพบำบัดและเวชศาสตร์ฟื้นฟู | เลขที่: {pt_id} | HN: {hn}",
                f"ผู้ป่วย: {patient} | วันที่บำบัด: {day} {month} {year} | นักกายภาพบำบัด ({pt_lic}) | VAS ก่อน-หลัง: {vas_pre}/10 -> {vas_post}/10",
            ]
            tbl_rows = [["หัตถการทางกายภาพบำบัด (Modality)", "ตำแหน่งที่รักษา", "ระยะเวลา", "การตอบสนองหลังรักษา"]]
            md_tbl = [
                "| หัตถการทางกายภาพบำบัด (Modality) | ตำแหน่งที่รักษา | ระยะเวลา | การตอบสนองหลังรักษา |",
                "|---|---|---:|---|",
            ]
            body_lines = []
            for m_mod, m_area, m_dur, m_resp in picked_pt:
                tbl_rows.append([m_mod, m_area, m_dur, m_resp])
                md_tbl.append(f"| {m_mod} | {m_area} | {m_dur} | {m_resp} |")
                body_lines.append(f"{m_mod} ({m_area}, {m_dur}) — {m_resp}")
            ftr_lines = [f"สัญญาณชีพหลังทำกายภาพบำบัด: BP {sys_bp}/{dia_bp} mmHg, PR {pulse}/นาที ไม่มีอาการหน้ามืด | นัดฟื้นฟูต่อเนื่องสัปดาห์หน้า"]
            lines = [*hdr_lines, *body_lines, *ftr_lines]
            md = (
                f"## {rehab_hosp}\n"
                f"- **เลขบันทึกกายภาพบำบัด**: `{pt_id}` | **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **นักกายภาพบำบัด**: `{pt_lic}`\n"
                f"- **วันที่บำบัด**: {day} {month} {year} | **ระดับความปวด (VAS)**: `{vas_pre}/10 -> {vas_post}/10`\n\n"
                + "\n".join(md_tbl)
                + f"\n\n*{ftr_lines[0]}*"
            )
            col_align = ["L", "L", "C", "L"]
            struct_payload = {"hospital": rehab_hosp, "pt_id": pt_id, "hn": hn, "patient": patient, "variant": med_variant, "vas_pre": vas_pre, "vas_post": vas_post}
        elif med_variant == "vaccination_record":
            vac_id = f"VAC-{year}-{rng.randint(10000, 99999)}"
            vaccines_pool = [
                ("วัคซีนไข้หวัดใหญ่ชนิด 4 สายพันธุ์ (Quadrivalent Influenza)", "ฉีดเข้ากล้ามเนื้อต้นแขนซ้าย (IM)", "เข็มประจำปี"),
                ("วัคซีนป้องกันบาดทะยัก-คอตีบ-ไอกรน (Tdap Booster)", "ฉีดเข้ากล้ามเนื้อต้นแขนขวา (IM)", "เข็มกระตุ้น 10 ปี"),
                ("วัคซีนไวรัสตับอักเสบบีชนิดรีคอมบิแนนท์ (rHBV 20 mcg)", "ฉีดเข้ากล้ามเนื้อเดลทอยด์ (IM)", "เข็มที่ 2/3"),
                ("วัคซีนป้องกันโรคปอดอักเสบนิวโมคอคคัส (PCV20)", "ฉีดเข้ากล้ามเนื้อต้นแขนซ้าย (IM)", "เข็มเดียว"),
            ]
            vac_name, route_site, dose_seq = rng.choice(vaccines_pool)
            lot_no = f"LOT-{rng.choice(['TH', 'EU', 'KR'])}{rng.randint(25, 27)}-{rng.randint(1000, 9999)}"
            next_month = rng.choice(["ม.ค.", "มี.ค.", "มิ.ย.", "ก.ย.", "พ.ย."])
            booster_txt = f"{rng.randint(1, 28)} {next_month} {year + 1}"
            hdr_lines = [
                hosp,
                f"ใบรับรองการได้รับวัคซีนและสร้างเสริมภูมิคุ้มกันโรค | เลขทะเบียน: {vac_id} | HN: {hn}",
                f"ผู้รับวัคซีน: {patient} | วันที่ฉีด: {day} {month} {year} | แพทย์/ผู้สั่ง ({doc_lic}) | ประวัติแพ้ยา: {allergy}",
            ]
            tbl_rows = [
                ["ชื่อวัคซีนที่ได้รับ", "หมายเลขรุ่นผลิต (Lot)", "เข็มที่ / วิธีฉีด", "นัดเข็มถัดไป"],
                [vac_name, lot_no, f"{dose_seq} — {route_site}", booster_txt],
            ]
            ftr_lines = [f"สังเกตอาการหลังฉีดครบ 30 นาทีแล้ว ไม่พบอาการไม่พึงประสงค์เฉียบพลัน (BP {sys_bp}/{dia_bp} mmHg, T {temp_c} °C)"]
            lines = [
                *hdr_lines,
                f"วัคซีน: {vac_name} | Lot: {lot_no} | {dose_seq} ({route_site}) | นัดถัดไป: {booster_txt}",
                *ftr_lines,
            ]
            md = (
                f"## {hosp}\n"
                f"- **เลขทะเบียนวัคซีน**: `{vac_id}` | **HN**: `{hn}` | **ผู้รับวัคซีน**: {patient} | **แพทย์**: `{doc_lic}`\n"
                f"- **วันที่ฉีด**: {day} {month} {year} | **ประวัติแพ้ยา**: {allergy}\n\n"
                "| ชื่อวัคซีนที่ได้รับ | หมายเลขรุ่นผลิต (Lot) | เข็มที่ / วิธีฉีด | นัดเข็มถัดไป |\n"
                "|---|---|---|---|---|\n".replace("|---|---|---|---|---|", "|---|---|---|---|")
                + f"| {vac_name} | `{lot_no}` | {dose_seq} — {route_site} | {booster_txt} |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["L", "C", "L", "C"]
            struct_payload = {"hospital": hosp, "vac_id": vac_id, "hn": hn, "patient": patient, "variant": med_variant, "vaccine": vac_name, "lot_no": lot_no, "dose": dose_seq}
        elif med_variant == "er_triage_referral_slip":
            er_id = f"ER-{year}-{rng.randint(10000, 99999)}"
            esi_lvl = rng.choice(["ESI ระดับ 2 (เร่งด่วนมาก)", "ESI ระดับ 3 (เร่งด่วนปานกลาง)", "ESI ระดับ 4 (กึ่งเร่งด่วน)"])
            spo2 = rng.randint(96, 100)
            pain_sc = rng.randint(1, 6)
            dest_unit = rng.choice(["แผนกอายุรกรรมผู้ป่วยนอก", "ห้องสังเกตอาการระยะสั้น (OU)", "คลินิกศัลยกรรมออร์โธปิดิกส์"])
            hdr_lines = [
                hosp,
                f"ใบคัดกรองผู้ป่วยฉุกเฉินและส่งต่อรักษา (ER Triage Slip) เลขที่: {er_id} | HN: {hn}",
                f"ผู้ป่วย: {patient} | วันที่-เวลาคัดกรอง: {day} {month} {year} {rng.randint(7, 22):02d}:{rng.randint(10, 59):02d} น. | แพทย์เวร ({doc_lic})",
            ]
            diag_clean = _clip_thai_text(diag.split(" ", 1)[-1], 68)
            tbl_rows = [
                ["ระดับคัดกรอง (Triage)", "สัญญาณชีพแรกรับ", "อาการสำคัญแรกรับ", "หน่วยงานรับส่งต่อ"],
                [esi_lvl, f"BP {sys_bp}/{dia_bp}, PR {pulse}, SpO2 {spo2}%, Pain {pain_sc}/10", diag_clean, dest_unit],
            ]
            ftr_lines = [f"ประวัติแพ้ยา: {allergy} | ความรู้สึกตัว GCS E4V5M6 (15 คะแนน) ส่งต่อพร้อมบันทึกทางการพยาบาลครบถ้วน"]
            lines = [
                *hdr_lines,
                f"ระดับคัดกรอง: {esi_lvl} | BP {sys_bp}/{dia_bp} mmHg, PR {pulse}/min, SpO2 {spo2}%, Pain {pain_sc}/10",
                f"อาการแรกรับ: {diag_clean} -> ส่งต่อ: {dest_unit}",
                *ftr_lines,
            ]
            md = (
                f"## {hosp}\n"
                f"- **เลขคัดกรองฉุกเฉิน**: `{er_id}` | **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **แพทย์เวร**: `{doc_lic}`\n\n"
                "| ระดับคัดกรอง (Triage) | สัญญาณชีพแรกรับ | อาการสำคัญแรกรับ | หน่วยงานรับส่งต่อ |\n"
                "|---|---|---|---|\n"
                f"| {esi_lvl} | BP {sys_bp}/{dia_bp}, PR {pulse}, SpO2 {spo2}%, Pain {pain_sc}/10 | {diag_clean} | {dest_unit} |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["C", "L", "L", "L"]
            struct_payload = {"hospital": hosp, "er_id": er_id, "hn": hn, "patient": patient, "variant": med_variant, "triage": esi_lvl, "spo2": spo2, "destination": dest_unit}
        elif med_variant == "appointment_slip":
            apt_id = f"APT-{year}-{rng.randint(10000, 99999)}"
            next_day = rng.randint(1, 28)
            next_month = rng.choice(["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."])
            clinic_dept = rng.choice(["คลินิกอายุรกรรมทั่วไป ชั้น 2", "คลินิกโรคหัวใจและหลอดเลือด ชั้น 3", "คลินิกต่อมไร้ท่อและเบาหวาน ชั้น 2", "คลินิกเวชศาสตร์ฟื้นฟูและกายภาพบำบัด"])
            time_slot = rng.choice(["08:30 - 10:00 น.", "09:30 - 11:30 น.", "13:00 - 15:00 น."])
            prep_instr = rng.choice([
                "งดน้ำและอาหารอย่างน้อย 8-12 ชั่วโมงก่อนเจาะเลือดตอนเช้า (จิบน้ำเปล่าได้เล็กน้อย)",
                "นำซองยาเดิมและสมุดบันทึกความดันโลหิตมาแสดงต่อแพทย์ทุกครั้ง",
                "กรุณามายื่นบัตรที่จุดคัดกรองสัญญาณชีพก่อนเวลานัดอย่างน้อย 30 นาที",
            ])
            diag_short = _clip_thai_text(diag.split(" ", 1)[-1], 68)
            hdr_lines = [
                hosp,
                f"ใบนัดตรวจติดตามอาการผู้ป่วยนอก (Appointment Slip) เลขที่นัด: {apt_id} | HN: {hn}",
                f"ชื่อผู้ป่วย: {patient} | แพทย์ผู้นัดตรวจ ({doc_lic}) | วันที่ออกใบนัด: {day} {month} {year}",
            ]
            tbl_rows = [
                ["คลินิก / แผนกที่นัดตรวจ", "วันและเวลานัดหมาย", "รายการตรวจล่วงหน้า", "การเตรียมตัวก่อนพบแพทย์"],
                [clinic_dept, f"{next_day} {next_month} {year} ({time_slot})", diag_short, prep_instr],
            ]
            ftr_lines = [f"ประวัติแพ้ยา: {allergy} | หากไม่สามารถมาตามนัดได้ กรุณาแจ้งเลื่อนนัดล่วงหน้าอย่างน้อย 2 วันทำการ"]
            lines = [
                *hdr_lines,
                f"แผนกนัดตรวจ: {clinic_dept} | วันนัด: {next_day} {next_month} {year} เวลา {time_slot}",
                f"การเตรียมตัว: {prep_instr}",
                *ftr_lines,
            ]
            md = (
                f"## {hosp}\n"
                f"- **เลขที่ใบนัด**: `{apt_id}` | **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **แพทย์ผู้นัด**: `{doc_lic}`\n"
                f"- **วันที่ออกใบนัด**: {day} {month} {year}\n\n"
                "| คลินิก / แผนกที่นัดตรวจ | วันและเวลานัดหมาย | รายการตรวจล่วงหน้า | การเตรียมตัวก่อนพบแพทย์ |\n"
                "|---|---|---|---|\n"
                f"| {clinic_dept} | {next_day} {next_month} {year} ({time_slot}) | {diag_short} | {prep_instr} |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["L", "C", "L", "L"]
            struct_payload = {"hospital": hosp, "apt_id": apt_id, "hn": hn, "patient": patient, "variant": med_variant, "clinic": clinic_dept, "appointment_date": f"{next_day} {next_month} {year}", "time_slot": time_slot}
        elif med_variant == "ipd_discharge_summary":
            an_no = f"AN-{year}-{rng.randint(10000, 99999)}"
            stay_days = rng.randint(2, 6)
            adm_day = max(1, day - stay_days)
            fee_items = [
                ("ค่าห้องพักผู้ป่วยในและค่าอาหารทางการแพทย์", stay_days, 1800.0 * stay_days),
                ("ค่ายาและสารน้ำทางหลอดเลือดดำ", 1, float(rng.randint(14, 48) * 100)),
                ("ค่าตรวจวิเคราะห์ทางห้องปฏิบัติการและรังสีวิทยา", 1, float(rng.randint(12, 36) * 100)),
                ("ค่าธรรมเนียมแพทย์เยี่ยมตรวจและหัตถการ", stay_days, 900.0 * stay_days),
            ]
            tot_fee = sum(x[2] for x in fee_items)
            hdr_lines = [
                hosp,
                f"ใบสรุปการจำหน่ายผู้ป่วยในและค่ารักษาพยาบาล | AN: {an_no} | HN: {hn}",
                f"ผู้ป่วย: {patient} | รับไว้: {adm_day} {month} {year} ถึง {day} {month} {year} ({stay_days} วัน) | แพทย์ ({doc_lic})",
                f"การวินิจฉัยหลัก: {diag} | ประวัติแพ้ยา: {allergy}",
            ]
            tbl_rows = [["หมวดค่ารักษาพยาบาล (IPD Charge Category)", "จำนวนหน่วย/วัน", "จำนวนเงิน (บาท)"]]
            md_tbl = ["| หมวดค่ารักษาพยาบาล (IPD Charge Category) | จำนวนหน่วย/วัน | จำนวนเงิน (บาท) |", "|---|---:|---:|"]
            body_lines = []
            for f_name, f_qty, f_amt in fee_items:
                tbl_rows.append([f_name, str(f_qty), f"{f_amt:,.2f}"])
                md_tbl.append(f"| {f_name} | {f_qty} | {f_amt:,.2f} |")
                body_lines.append(f"{f_name} ({f_qty}): {f_amt:,.2f} บาท")
            tbl_rows.append(["รวมค่ารักษาพยาบาลสุทธิทั้งสิ้น", "-", f"{tot_fee:,.2f}"])
            md_tbl.append(f"| **รวมค่ารักษาพยาบาลสุทธิทั้งสิ้น** | **-** | **{tot_fee:,.2f}** |")
            ftr_lines = [f"สถานะการจำหน่าย: อาการดีขึ้น แพทย์อนุญาตให้กลับบ้านได้ | ยอดชำระสุทธิ {tot_fee:,.2f} บาท"]
            lines = [*hdr_lines, *body_lines, *ftr_lines]
            md = (
                f"## {hosp}\n"
                f"- **AN**: `{an_no}` | **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **แพทย์**: `{doc_lic}`\n"
                f"- **วันนอนโรงพยาบาล**: {adm_day} {month} {year} ถึง {day} {month} {year} ({stay_days} วัน)\n"
                f"- **การวินิจฉัยหลัก**: {diag} | **ประวัติแพ้ยา**: {allergy}\n\n"
                + "\n".join(md_tbl)
                + f"\n\n*{ftr_lines[0]}*"
            )
            col_align = ["L", "C", "R"]
            struct_payload = {"hospital": hosp, "an": an_no, "hn": hn, "patient": patient, "variant": med_variant, "stay_days": stay_days, "total_fee_thb": tot_fee}
        elif med_variant == "clinical_lab_slip":
            lab_rows_raw = [
                ("FBS (น้ำตาลในเลือดหลังงดอาหาร)", f"{rng.randint(84, 128)} mg/dL", "70 - 99 mg/dL", rng.choice(["ปกติ", "เฝ้าระวัง"])),
                ("HbA1c (น้ำตาลสะสมเฉลี่ย)", f"{rng.uniform(5.1, 6.6):.1f} %", "4.0 - 5.6 %", rng.choice(["ปกติ", "ติดตามผล"])),
                ("LDL-Cholesterol (ไขมันแอลดีแอล)", f"{rng.randint(92, 158)} mg/dL", "< 130 mg/dL", rng.choice(["ปกติ", "ควบคุมอาหาร"])),
                ("eGFR (การทำงานของไต)", f"{rng.uniform(78.0, 108.0):.1f}", "> 60 mL/min", "ปกติ"),
            ]
            hdr_lines = [
                hosp,
                f"ใบรายงานผลตรวจทางห้องปฏิบัติการคลินิก | เลขที่เวชระเบียน: {hn}",
                f"วันที่ตรวจ: {day} {month} {year} | ชื่อผู้ป่วย: {patient} | แพทย์ผู้ส่งตรวจ ({doc_lic})",
                f"สัญญาณชีพ: BP {sys_bp}/{dia_bp} mmHg | ชีพจร {pulse}/นาที | น้ำหนัก {weight_kg} กก.",
            ]
            tbl_rows = [["รายการตรวจวิเคราะห์ (Test)", "ผลตรวจ", "ค่าอ้างอิงมาตรฐาน", "แปลผล"]]
            md_tbl = ["| รายการตรวจวิเคราะห์ (Test) | ผลตรวจ | ค่าอ้างอิงมาตรฐาน | แปลผล |", "|---|---:|---:|---|"]
            body_lines = []
            for tname, val_s, ref_s, flag_s in lab_rows_raw:
                tbl_rows.append([tname, val_s, ref_s, flag_s])
                md_tbl.append(f"| {tname} | {val_s} | {ref_s} | {flag_s} |")
                body_lines.append(f"{tname}: {val_s} (ค่าอ้างอิง {ref_s}) [{flag_s}]")
            ftr_lines = [f"ประวัติแพ้ยา: {allergy} | ผู้รับรองผลแล็บ: นักเทคนิคการแพทย์เวรปฏิบัติการ"]
            lines = [*hdr_lines, *body_lines, *ftr_lines]
            md = (
                f"## {hosp}\n"
                f"- **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **วันที่**: {day} {month} {year} | **แพทย์**: `{doc_lic}`\n"
                f"- **สัญญาณชีพ**: BP `{sys_bp}/{dia_bp} mmHg`, Pulse `{pulse}/min`, น้ำหนัก `{weight_kg} กก.`\n"
                f"- **ประวัติแพ้ยา**: {allergy}\n\n"
                + "\n".join(md_tbl)
                + f"\n\n*{ftr_lines[0]}*"
            )
            col_align = ["L", "R", "R", "C"]
            struct_payload = {"hospital": hosp, "hn": hn, "patient": patient, "variant": med_variant, "allergy": allergy, "labs": [{"test": a, "result": b, "ref": c, "status": d} for a, b, c, d in lab_rows_raw]}
        elif med_variant == "medical_certificate":
            cert_id = f"MC-{year}-{rng.randint(10000, 99999)}"
            rest_days = rng.randint(1, 5)
            end_day = min(28, day + rest_days - 1)
            hdr_lines = [
                hosp,
                f"ใบรับรองแพทย์ (Medical Certificate) เลขที่: {cert_id} | HN: {hn}",
                f"วันที่ตรวจ: {day} {month} {year} | ชื่อผู้รับการตรวจ: {patient} | แพทย์ผู้ตรวจ ({doc_lic})",
            ]
            exam_rows = [
                ("สัญญาณชีพแรกรับ", f"BP {sys_bp}/{dia_bp} mmHg, ชีพจร {pulse}/นาที, อุณหภูมิ {temp_c} °C, น้ำหนัก {weight_kg} กก."),
                ("การวินิจฉัยโรค", diag),
                ("ประวัติการแพ้ยา", allergy),
                ("ความเห็นแพทย์", f"เห็นสมควรให้หยุดพักรักษาตัว {rest_days} วัน ({day} - {end_day} {month} {year})"),
            ]
            tbl_rows = [["หัวข้อการตรวจประเมิน", "รายละเอียดความเห็นทางการแพทย์"]]
            md_tbl = ["| หัวข้อการตรวจประเมิน | รายละเอียดความเห็นทางการแพทย์ |", "|---|---|"]
            body_lines = []
            for k_ex, v_ex in exam_rows:
                tbl_rows.append([k_ex, v_ex])
                md_tbl.append(f"| {k_ex} | {v_ex} |")
                body_lines.append(f"{k_ex}: {v_ex}")
            ftr_lines = [f"ลงชื่อแพทย์ผู้ตรวจรักษา ({doc_lic}) — เอกสารรับรองสุขภาพเพื่อประกอบการลาป่วย/เบิกสวัสดิการ"]
            lines = [*hdr_lines, *body_lines, *ftr_lines]
            md = (
                f"## {hosp}\n"
                f"- **ใบรับรองแพทย์เลขที่**: `{cert_id}` | **HN**: `{hn}` | **วันที่ตรวจ**: {day} {month} {year}\n"
                f"- **ผู้รับการตรวจ**: {patient} | **แพทย์ผู้ตรวจ**: `{doc_lic}`\n\n"
                + "\n".join(md_tbl)
                + f"\n\n*{ftr_lines[0]}*"
            )
            col_align = ["L", "L"]
            struct_payload = {"hospital": hosp, "cert_id": cert_id, "hn": hn, "patient": patient, "variant": med_variant, "diagnosis": diag, "rest_days": rest_days}
        elif med_variant == "pharmacy_label":
            drug, sig, qty_txt = rng.choice(THAI_MEDICATIONS)
            rx_no = f"RX-{year}-{rng.randint(100000, 999999)}"
            caution = rng.choice([
                "ดื่มน้ำตามมากๆ และเก็บยาในที่แห้งพ้นแสงแดด",
                "หากมีอาการผื่นคัน หน้ามืด หรือบวมตามใบหน้า ให้หยุดยาและพบแพทย์ทันที",
                "ห้ามปรับขนาดยาเอง และควรรับประทานยาให้ตรงเวลาสม่ำเสมอ",
            ])
            hdr_lines = [
                f"{hosp} — ฉลากซองยาผู้ป่วยนอก (Pharmacy Label)",
                f"เลขใบสั่งยา: {rx_no} | HN: {hn} | วันที่จ่ายยา: {day} {month} {year}",
                f"ชื่อผู้ป่วย: {patient} | ประวัติแพ้ยา: {allergy}",
            ]
            tbl_rows = [
                ["ชื่อยาและขนาดความแรง", "จำนวนจ่าย", "วิธีรับประทาน / วิธีใช้", "คำเตือนพิเศษ"],
                [drug, qty_txt, sig, caution],
            ]
            ftr_lines = ["ตรวจสอบความถูกต้องโดยเภสัชกรเวรปฏิบัติการ | โปรดอ่านฉลากก่อนใช้ยาทุกครั้ง"]
            lines = [
                *hdr_lines,
                f"ชื่อยา: {drug} | จำนวนจ่าย: {qty_txt}",
                f"วิธีใช้: {sig}",
                f"คำเตือนพิเศษ: {caution}",
                *ftr_lines,
            ]
            md = (
                f"## {hosp} — ฉลากซองยาผู้ป่วยนอก (Pharmacy Label)\n"
                f"- **เลขใบสั่งยา**: `{rx_no}` | **HN**: `{hn}` | **วันที่จ่ายยา**: {day} {month} {year}\n"
                f"- **ชื่อผู้ป่วย**: {patient} | **ประวัติแพ้ยา**: {allergy}\n\n"
                "| ชื่อยาและขนาดความแรง | จำนวนจ่าย | วิธีรับประทาน / วิธีใช้ | คำเตือนพิเศษ |\n"
                "|---|---:|---|---|\n"
                f"| {drug} | {qty_txt} | {sig} | {caution} |\n\n"
                f"*{ftr_lines[0]}*"
            )
            col_align = ["L", "R", "L", "L"]
            struct_payload = {"hospital": hosp, "rx_no": rx_no, "hn": hn, "patient": patient, "variant": med_variant, "drug": drug, "quantity": qty_txt, "dosage": sig, "caution": caution}
        else:
            meds = rng.sample(THAI_MEDICATIONS, k=rng.randint(2, 4))
            hdr_lines = [
                hosp,
                f"ใบสั่งจ่ายยาผู้ป่วยนอก (OPD Prescription) | เลขที่เวชระเบียน: {hn}",
                f"วันที่ตรวจ: {day} {month} {year} | ชื่อผู้ป่วย: {patient} | แพทย์ผู้ตรวจ ({doc_lic})",
                f"สัญญาณชีพ: BP {sys_bp}/{dia_bp} mmHg | ชีพจร {pulse}/นาที | อุณหภูมิ {temp_c} °C | น้ำหนัก {weight_kg} กก.",
                f"การวินิจฉัย: {diag} | ประวัติแพ้ยา: {allergy}",
            ]
            tbl_rows = [["ลำดับ", "รายการยาและเวชภัณฑ์", "วิธีใช้ยา (Sig.)", "จำนวน"]]
            med_lines = []
            md_meds = ["| รายการยาและเวชภัณฑ์ | วิธีใช้ยา | จำนวน |", "|---|---|---:|"]
            for m_idx, (drug, sig, qty_txt) in enumerate(meds, 1):
                med_lines.append(f"{m_idx}) {drug} — {sig} [{qty_txt}]")
                tbl_rows.append([str(m_idx), drug, sig, qty_txt])
                md_meds.append(f"| {drug} | {sig} | {qty_txt} |")
            ftr_lines = ["คำแนะนำเภสัชกร: รับประทานยาตามแพทย์สั่งอย่างเคร่งครัด หากมีผื่นคันหรือหายใจติดขัดให้พบแพทย์ทันที"]
            lines = [*hdr_lines, "รายการยาที่ได้รับ:", *med_lines, *ftr_lines]
            md = (
                f"## {hosp}\n"
                f"- **HN**: `{hn}` | **ผู้ป่วย**: {patient} | **วันที่**: {day} {month} {year}\n"
                f"- **สัญญาณชีพ**: BP `{sys_bp}/{dia_bp} mmHg`, Pulse `{pulse}/min`, Temp `{temp_c} °C`, น้ำหนัก `{weight_kg} กก.`\n"
                f"- **การวินิจฉัย**: {diag}\n"
                f"- **ประวัติแพ้ยา**: {allergy}\n\n"
                + "\n".join(md_meds)
                + f"\n\n*{ftr_lines[0]}*"
            )
            col_align = ["C", "L", "L", "R"]
            struct_payload = {
                "hospital": hosp,
                "hn": hn,
                "patient": patient,
                "variant": med_variant,
                "diagnosis": diag,
                "allergy": allergy,
                "medications": [{"drug": d, "dosage": s, "quantity": q} for d, s, q in meds],
            }
        if use_thai_digits:
            lines = [_to_thai_digits_natural(ln) for ln in lines]
            hdr_lines = [_to_thai_digits_natural(ln) for ln in hdr_lines]
            tbl_rows = [[_to_thai_digits_natural(c) for c in r] for r in tbl_rows]
            ftr_lines = [_to_thai_digits_natural(ln) for ln in ftr_lines]
            md = _to_thai_digits_natural(md)
        return {
            "doc_type": "thai_medical_slip",
            "preferred_style": rng.choice(["handwriting", "document"]),
            "text": "\n".join(lines),
            "markdown": md,
            "structured": struct_payload,
            "paper": rng.choice(["medical_rx", "cream", "white", "ruled"]),
            "header_lines": hdr_lines,
            "table_rows": tbl_rows,
            "col_align": col_align,
            "footer_lines": ftr_lines,
            "layout_decor": "rx_slip",
        }

    if mode == "thai_logistics_label":
        carrier, hub, zone = rng.choice(THAI_CARRIERS)
        track_no = f"TH{rng.randint(26, 27)}{rng.randint(100000000, 999999999)}BKK"
        route_code = f"{zone}-{rng.randint(10, 99):02d}"
        sender, recipient = rng.sample(THAI_NAMES, k=2)
        src_addr, dst_addr = rng.sample(THAI_STREETS, k=2)
        weight_kg = round(rng.uniform(0.25, 12.80), 2)
        dim_box = rng.choice(["กล่อง S (20x30x11 ซม.)", "กล่อง M (30x45x20 ซม.)", "ซองกันกระแทก A4", "กล่องควบคุมอุณหภูมิ 2-8°C"])
        is_cod = rng.random() < 0.55
        cod_amt = round(rng.randint(120, 6800) + rng.choice([0, 0, 50]), 2) if is_cod else 0.0
        cod_line = f"เก็บเงินปลายทาง (COD): {cod_amt:,.2f} บาท" if is_cod else "ชำระค่าสินค้าแล้ว (ไม่ต้องเก็บเงินปลายทาง / NON-COD)"
        note = rng.choice(THAI_DELIVERY_NOTES)
        office_tel = f"02-555-{rng.randint(1000, 9999)}"
        waybill_variant = rng.choice([
            "standard_waybill",
            "sorting_manifest_label",
            "cold_chain_temp_waybill",
            "return_rma_waybill",
            "cross_dock_pallet_waybill",
            "same_day_messenger_pod",
            "dangerous_goods_hazmat_waybill",
            "bonded_customs_transit_waybill",
            "smart_locker_pickup_waybill",
            "port_cfs_lcl_consolidation_waybill",
            "airport_airfreight_awb_label",
            "agricultural_coop_cold_lot_waybill",
        ])
        sla_slot = rng.choice(["รอบนำจ่ายด่วนก่อน 12:00 น.", "นำจ่ายมาตรฐานภายใน 18:00 น.", "ควบคุมอุณหภูมิความเย็นตลอดสายส่ง"])
        hdr_lines = [
            f"{carrier}",
            f"เลขพัสดุ (Tracking): {track_no} | ศูนย์คัดแยก: {hub} [{route_code}]",
        ]
        if waybill_variant == "airport_airfreight_awb_label":
            awb_no = f"131-BKK-{rng.randint(1000000, 9999999)}"
            flight_no = f"{rng.choice(['TG', 'WE', 'FD', 'PG'])}{rng.randint(102, 689)}"
            air_sector = rng.choice([
                "BKK (สุวรรณภูมิ) -> CNX (เชียงใหม่)",
                "BKK (สุวรรณภูมิ) -> HKT (ภูเก็ต)",
                "DMK (ดอนเมือง) -> HDY (หาดใหญ่)",
                "BKK (สุวรรณภูมิ) -> KKC (ขอนแก่น)",
            ])
            chg_wt = round(max(weight_kg, weight_kg * rng.uniform(1.08, 1.35)), 2)
            xray_code = f"RA-XRAY-OK-{rng.randint(10, 99)}"
            hdr_lines.append(f"ใบตราส่งสินค้าทางอากาศยาน (Airfreight AWB): {awb_no} | เที่ยวบิน: {flight_no}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับคลังสนามบิน (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["เลขใบตราส่ง AWB", "เที่ยวบิน / เส้นทางบิน", "น้ำหนักจริง / คิดค่าระวาง", "รหัสตรวจเอ็กซเรย์นิรภัย", "เงื่อนไขรับคลังสนามบิน / ชำระเงิน"],
                [awb_no, f"{flight_no} ({air_sector})", f"{weight_kg:.2f} / {chg_wt:.2f} กก.", xray_code, f"แสดงบัตรผู้รับหน้าคลัง Cargo | {cod_line}"],
            ]
            col_align = ["C", "L", "R", "C", "L"]
            ftr_lines = [f"หมายเหตุคลังอากาศยาน: ผ่านการตรวจเอ็กซเรย์นิรภัยการบินพลเรือน ({xray_code}) เรียบร้อยแล้ว | {note}"]
            lines = [
                *hdr_lines,
                f"AWB: {awb_no} | เที่ยวบิน: {flight_no} ({air_sector}) | น้ำหนัก: {weight_kg:.2f}/{chg_wt:.2f} กก. | X-Ray: {xray_code} | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **ใบตราส่งอากาศยาน (AWB)**: `{awb_no}` | **เที่ยวบิน**: `{flight_no}` ({air_sector})\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับคลังสนามบิน (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| เลขใบตราส่ง AWB | เที่ยวบิน / เส้นทางบิน | น้ำหนักจริง / คิดค่าระวาง | รหัสตรวจเอ็กซเรย์นิรภัย | เงื่อนไขรับคลังสนามบิน / ชำระเงิน |\n"
                "|---|---|---:|---|---|\n"
                f"| `{awb_no}` | `{flight_no}` ({air_sector}) | {weight_kg:.2f} / {chg_wt:.2f} กก. | `{xray_code}` | แสดงบัตรผู้รับหน้าคลัง Cargo ({cod_line}) |\n\n"
                f"- **หมายเหตุคลังอากาศยาน**: ผ่านการตรวจเอ็กซเรย์นิรภัยการบินพลเรือน (`{xray_code}`) เรียบร้อยแล้ว | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "agricultural_coop_cold_lot_waybill":
            gap_cert = f"GAP-TH-{rng.randint(67, 69)}-{rng.randint(10000, 99999)}"
            lot_code = f"LOT-AGRI-{rng.randint(2601, 2712)}-{rng.randint(100, 999)}"
            crop_item = rng.choice([
                "ทุเรียนหมอนทองคัดเกรดส่งออก (GI จันทบุรี)",
                "มะม่วงน้ำดอกไม้สีทองอบไอน้ำ (เกรดพรีเมียม)",
                "ลำไยอีดอสดคัดขนาดตะกร้าขาว (เชียงใหม่-ลำพูน)",
                "มังคุดผิวมันปลอดสารตกค้าง (นครศรีธรรมราช)",
            ])
            reefer_spec = rng.choice(["ตู้รีฟเฟอร์ +13°C / ความชื้น 85%", "ห้องเย็นควบคุม +8°C / ความชื้น 90%"])
            crate_cnt = rng.randint(6, 36)
            net_crop_kg = round(crate_cnt * rng.uniform(12.0, 20.0), 1)
            hdr_lines.append(f"ใบกำกับล็อตผลผลิตเกษตรตรวจสอบย้อนกลับ (GAP Cold-Chain) | ล็อต: {lot_code} | รับรอง: {gap_cert}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับปลายทาง (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["เลขล็อต / รหัสแปลง GAP", "ชนิดผลผลิตเกษตรคัดเกรด", "จำนวนตะกร้า / น้ำหนักสุทธิ", "สภาวะควบคุมความเย็น", "การตรวจรับด่านพืช / ชำระเงิน"],
                [f"{lot_code} ({gap_cert})", crop_item, f"{crate_cnt} ตะกร้า ({net_crop_kg:,.1f} กก.)", reefer_spec, f"ปลอดศัตรูพืชกักกัน | {cod_line}"],
            ]
            col_align = ["C", "L", "R", "C", "L"]
            ftr_lines = [f"หมายเหตุตรวจสอบย้อนกลับ: สแกนรหัส {lot_code} เพื่อตรวจสอบวันเก็บเกี่ยวและใบรับรอง {gap_cert} | {note}"]
            lines = [
                *hdr_lines,
                f"ล็อตเกษตร: {lot_code} ({gap_cert}) | ผลผลิต: {crop_item} | {crate_cnt} ตะกร้า ({net_crop_kg:,.1f} กก.) | {reefer_spec} | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **เลขล็อตผลผลิต**: `{lot_code}` | **รหัสรับรอง GAP**: `{gap_cert}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับปลายทาง (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| เลขล็อต / รหัสแปลง GAP | ชนิดผลผลิตเกษตรคัดเกรด | จำนวนตะกร้า / น้ำหนักสุทธิ | สภาวะควบคุมความเย็น | การตรวจรับด่านพืช / ชำระเงิน |\n"
                "|---|---|---:|---|---|\n"
                f"| `{lot_code}` (`{gap_cert}`) | {crop_item} | {crate_cnt} ตะกร้า ({net_crop_kg:,.1f} กก.) | {reefer_spec} | ปลอดศัตรูพืชกักกัน ({cod_line}) |\n\n"
                f"- **หมายเหตุตรวจสอบย้อนกลับ**: สแกนรหัส `{lot_code}` เพื่อตรวจสอบวันเก็บเกี่ยวและใบรับรอง `{gap_cert}` | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "port_cfs_lcl_consolidation_waybill":
            hbl_no = f"HBL-THBKK-{rng.randint(260000, 279999)}"
            cfs_bay = rng.choice([
                "คลังบรรจุสินค้าไม่เต็มตู้ CFS ท่าเรือแหลมฉบัง ประตู C-08",
                "คลังรวมสินค้าส่งออก CFS ท่าเรือกรุงเทพ (คลองเตย) โกดัง 4",
                "สถานีบรรจุสินค้ากล่องลาดกระบัง (ICD) โซน LCL Export",
            ])
            carton_cnt = rng.randint(4, 28)
            cbm_lcl = round(rng.uniform(0.85, 6.40), 2)
            lcl_wt = round(carton_cnt * rng.uniform(6.5, 18.0), 1)
            pod_port = rng.choice(["THLCB -> JPTYO (Tokyo)", "THLCB -> SGSIN (Singapore)", "THBKK -> VNSGN (Ho Chi Minh)"])
            hdr_lines.append(f"ใบปะหน้ารับสินค้าเข้าคลังรวมตู้ LCL (CFS Consolidation) | ใบตราส่งย่อย: {hbl_no}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับคลัง CFS (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {cfs_bay}")
            tbl_rows = [
                ["เลขใบตราส่ง HBL", "เส้นทางเรือปลายทาง", "จำนวนหีบห่อ", "น้ำหนัก / ปริมาตรคิว", "เงื่อนไขตรวจรับหน้าคลัง / ชำระเงิน"],
                [hbl_no, pod_port, f"1-{carton_cnt}/{carton_cnt} กล่อง", f"{lcl_wt:,.1f} กก. / {cbm_lcl:.2f} CBM", f"ปิดป้าย Shipping Mark ครบ | {cod_line}"],
            ]
            col_align = ["C", "C", "C", "R", "L"]
            ftr_lines = [f"หมายเหตุคลัง CFS: ต้องส่งมอบสินค้าและใบขนขาออกก่อนเวลา Cut-off 24 ชม. | {note}"]
            lines = [
                *hdr_lines,
                f"HBL: {hbl_no} | เส้นทาง: {pod_port} | หีบห่อ: 1-{carton_cnt}/{carton_cnt} กล่อง | {lcl_wt:,.1f} กก. ({cbm_lcl:.2f} CBM) | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **ใบตราส่งสินค้าย่อย (HBL)**: `{hbl_no}` | **เส้นทางเรือ**: `{pod_port}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับคลัง CFS (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {cfs_bay}\n\n"
                "| เลขใบตราส่ง HBL | เส้นทางเรือปลายทาง | จำนวนหีบห่อ | น้ำหนัก / ปริมาตรคิว | เงื่อนไขตรวจรับหน้าคลัง / ชำระเงิน |\n"
                "|---|---|---:|---:|---|\n"
                f"| `{hbl_no}` | {pod_port} | 1-{carton_cnt}/{carton_cnt} กล่อง | {lcl_wt:,.1f} กก. / {cbm_lcl:.2f} CBM | ปิดป้าย Shipping Mark ครบ ({cod_line}) |\n\n"
                f"- **หมายเหตุคลัง CFS**: ต้องส่งมอบสินค้าและใบขนขาออกก่อนเวลา Cut-off 24 ชม. | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "smart_locker_pickup_waybill":
            locker_id = f"LCK-{rng.choice(['BKK', 'CNX', 'NON', 'SPK'])}-{rng.randint(101, 899)}"
            slot_cell = f"{rng.choice(['S', 'M', 'L'])}{rng.randint(1, 4)}-{rng.randint(1, 24):02d}"
            hold_hrs = rng.choice([48, 72])
            locker_loc = rng.choice([
                "จุดตู้ล็อกเกอร์อัจฉริยะ 24 ชม. สถานีรถไฟฟ้าพญาไท ทางออก 3",
                "จุดตู้ล็อกเกอร์อัตโนมัติ ลานจอดรถชั้น B1 อาคารสำนักงานสีลม",
                "จุดตู้รับพัสดุอัจฉริยะ หน้าอาคารนิติบุคคลคอนโดสุขุมวิท 71",
            ])
            hdr_lines.append(f"ใบปะหน้าฝากตู้ล็อกเกอร์อัจฉริยะ (Smart Locker): {locker_id} | ช่องตู้: {slot_cell}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับพัสดุที่ตู้ (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {locker_loc}")
            tbl_rows = [
                ["รหัสตู้ล็อกเกอร์", "ช่องฝากพัสดุ", "บรรจุภัณฑ์ / น้ำหนัก", "กำหนดรับภายใน", "เงื่อนไขรับพัสดุ / ชำระเงิน"],
                [locker_id, slot_cell, f"{dim_box} ({weight_kg:.2f} กก.)", f"{hold_hrs} ชั่วโมง", f"สแกน QR / กดรหัสรับหน้าตู้ | {cod_line}"],
            ]
            col_align = ["C", "C", "L", "C", "L"]
            ftr_lines = [f"หมายเหตุตู้ล็อกเกอร์: หากพ้นกำหนด {hold_hrs} ชม. พัสดุจะถูกนำกลับศูนย์คัดแยก {hub} | {note}"]
            lines = [
                *hdr_lines,
                f"รหัสตู้: {locker_id} | ช่องตู้: {slot_cell} | {dim_box} ({weight_kg:.2f} กก.) | รับภายใน {hold_hrs} ชม. | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **รหัสตู้ล็อกเกอร์อัจฉริยะ**: `{locker_id}` | **ช่องฝากพัสดุ**: `{slot_cell}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับพัสดุที่ตู้ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {locker_loc}\n\n"
                "| รหัสตู้ล็อกเกอร์ | ช่องฝากพัสดุ | บรรจุภัณฑ์ / น้ำหนัก | กำหนดรับภายใน | เงื่อนไขรับพัสดุ / ชำระเงิน |\n"
                "|---|---|---|---|---|\n"
                f"| `{locker_id}` | `{slot_cell}` | {dim_box} ({weight_kg:.2f} กก.) | {hold_hrs} ชั่วโมง | สแกน QR / กดรหัสรับหน้าตู้ ({cod_line}) |\n\n"
                f"- **หมายเหตุตู้ล็อกเกอร์**: หากพ้นกำหนด {hold_hrs} ชม. พัสดุจะถูกนำกลับศูนย์คัดแยก `{hub}` | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "dangerous_goods_hazmat_waybill":
            dg_pool = [
                ("UN3481", "Class 9 (แบตเตอรี่ลิเธียมไอออนในอุปกรณ์)", "PG II", "ห้ามโยนทับซ้อนและห้ามบรรทุกขึ้นอากาศยานโดยสาร"),
                ("UN1263", "Class 3 (สีและสารเคลือบผิวอุตสาหกรรม)", "PG III", "เก็บห่างจากประกายไฟและความร้อนเกิน 40°C"),
                ("UN1993", "Class 3 (น้ำยาทำความสะอาดแอลกอฮอล์แล็บ)", "PG II", "ตั้งกล่องตรงตามลูกศร ห้ามคว่ำถังบรรจุ"),
            ]
            un_code, dg_class, pg_grp, dg_rule = rng.choice(dg_pool)
            emerg_tel = f"02-555-{rng.randint(1000, 9999)}"
            hdr_lines.append(f"ใบกำกับพัสดุวัตถุอันตราย (ADR/DG Waybill): {un_code} — {dg_class} | โทรฉุกเฉิน 24 ชม.: {emerg_tel}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับ (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["รหัส UN", "ประเภทความเสี่ยง / กลุ่มบรรจุ", "บรรจุภัณฑ์รับรอง", "น้ำหนักสุทธิ", "ข้อปฏิบัติความปลอดภัย / การชำระ"],
                [un_code, f"{dg_class} [{pg_grp}]", dim_box, f"{weight_kg:.2f} กก.", f"{dg_rule} | {cod_line}"],
            ]
            col_align = ["C", "L", "L", "R", "L"]
            ftr_lines = [f"หมายเหตุความปลอดภัยวัตถุอันตราย: แนบเอกสารข้อมูลความปลอดภัย (SDS) ครบถ้วน | {note}"]
            lines = [
                *hdr_lines,
                f"วัตถุอันตราย: {un_code} ({dg_class}, {pg_grp}) | {dim_box} | น้ำหนัก: {weight_kg:.2f} กก. | {dg_rule} | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **รหัสวัตถุอันตราย**: `{un_code}` — {dg_class} (`{pg_grp}`) | **โทรฉุกเฉิน**: `{emerg_tel}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| รหัส UN | ประเภทความเสี่ยง / กลุ่มบรรจุ | บรรจุภัณฑ์รับรอง | น้ำหนักสุทธิ | ข้อปฏิบัติความปลอดภัย / การชำระ |\n"
                "|---|---|---|---:|---|\n"
                f"| `{un_code}` | {dg_class} [{pg_grp}] | {dim_box} | {weight_kg:.2f} กก. | {dg_rule} ({cod_line}) |\n\n"
                f"- **หมายเหตุความปลอดภัยวัตถุอันตราย**: แนบเอกสารข้อมูลความปลอดภัย (SDS) ครบถ้วน | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "bonded_customs_transit_waybill":
            cntr_no = f"{rng.choice(['MSCU', 'TCNU', 'SITG', 'OOLU'])}{rng.randint(1000000, 9999999)}"
            elock_id = f"ELOCK-TH-{rng.randint(10000, 99999)}"
            transit_corridor = rng.choice([
                "สถานีบรรจุและแยกสินค้ากล่องลาดกระบัง (ICD) -> ท่าเรือแหลมฉบัง ท่า C3",
                "เขตปลอดอากรท่าอากาศยานสุวรรณภูมิ -> คลังสินค้าทัณฑ์บนนิคมบางปู",
                "ด่านศุลกากรคลองเตย -> เขตประกอบการเสรีนิคมอุตสาหกรรมมาบตาพุด",
            ])
            gross_ton = round(rng.uniform(6.4, 21.8), 2)
            hdr_lines.append(f"ใบกำกับตู้สินค้าถ่ายลำศุลกากร (Bonded Transit) | เบอร์ตู้: {cntr_no} | ซีลอิเล็กทรอนิกส์: {elock_id}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับปลายทาง (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["หมายเลขตู้สินค้า", "ซีลล็อก GPS ศุลกากร", "เส้นทางควบคุมถ่ายลำ", "น้ำหนักรวมพิกัด", "สถานะตรวจปล่อย / ชำระเงิน"],
                [cntr_no, elock_id, transit_corridor, f"{gross_ton:.2f} ตัน", f"ผ่านด่าน e-Tracking | {cod_line}"],
            ]
            col_align = ["C", "C", "L", "R", "L"]
            ftr_lines = [f"คำเตือนศุลกากร: ห้ามปลดล็อกซีล {elock_id} ก่อนนายตรวจศุลกากรปลายทางยืนยันในระบบ | {note}"]
            lines = [
                *hdr_lines,
                f"ตู้สินค้า: {cntr_no} | ซีล GPS: {elock_id} | เส้นทาง: {transit_corridor} | น้ำหนักรวม: {gross_ton:.2f} ตัน | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **หมายเลขตู้สินค้า**: `{cntr_no}` | **ซีลล็อก GPS ศุลกากร**: `{elock_id}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับปลายทาง (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| หมายเลขตู้สินค้า | ซีลล็อก GPS ศุลกากร | เส้นทางควบคุมถ่ายลำ | น้ำหนักรวมพิกัด | สถานะตรวจปล่อย / ชำระเงิน |\n"
                "|---|---|---|---:|---|\n"
                f"| `{cntr_no}` | `{elock_id}` | {transit_corridor} | {gross_ton:.2f} ตัน | ผ่านด่าน e-Tracking ({cod_line}) |\n\n"
                f"- **คำเตือนศุลกากร**: ห้ามปลดล็อกซีล `{elock_id}` ก่อนนายตรวจศุลกากรปลายทางยืนยันในระบบ | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "cross_dock_pallet_waybill":
            pallet_id = f"PLT-{rng.randint(26, 27)}-{rng.randint(1000, 9999)}"
            bay_gate = f"BAY-CD-{rng.randint(1, 18):02d}"
            cartons = rng.randint(8, 42)
            gross_p_kg = round(cartons * rng.uniform(4.5, 11.2), 1)
            cbm_vol = round(rng.uniform(0.65, 2.40), 2)
            seal_no = f"SL-{rng.randint(100000, 999999)}"
            hdr_lines.append(f"ใบปะหน้าพาเลทกระจายสินค้า (Cross-Dock Manifest): {pallet_id} | ซีลล็อก: {seal_no}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับ (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["รหัสพาเลท", "ช่องเทียบรถ", "จำนวนกล่องรวม", "น้ำหนัก / ปริมาตร", "เงื่อนไขขนถ่าย / SLA"],
                [pallet_id, bay_gate, f"{cartons} กล่อง", f"{gross_p_kg:,.1f} กก. ({cbm_vol:.2f} CBM)", f"{cod_line} | {sla_slot}"],
            ]
            col_align = ["C", "C", "R", "R", "L"]
            ftr_lines = [f"หมายเหตุคลังขนถ่าย: ห้ามแกะฟิล์มยืดพันพาเลทก่อนตรวจเลขซีล {seal_no} | {note}"]
            lines = [
                *hdr_lines,
                f"พาเลท: {pallet_id} | ช่องเทียบ: {bay_gate} | รวม: {cartons} กล่อง | น้ำหนัก: {gross_p_kg:,.1f} กก. ({cbm_vol:.2f} CBM) | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **รหัสพาเลท (Cross-Dock)**: `{pallet_id}` | **ซีลล็อก**: `{seal_no}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| รหัสพาเลท | ช่องเทียบรถ | จำนวนกล่องรวม | น้ำหนัก / ปริมาตร | เงื่อนไขขนถ่าย / SLA |\n"
                "|---|---|---:|---:|---|\n"
                f"| `{pallet_id}` | `{bay_gate}` | {cartons} กล่อง | {gross_p_kg:,.1f} กก. ({cbm_vol:.2f} CBM) | {cod_line} ({sla_slot}) |\n\n"
                f"- **หมายเหตุคลังขนถ่าย**: ห้ามแกะฟิล์มยืดพันพาเลทก่อนตรวจเลขซีล `{seal_no}` | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "same_day_messenger_pod":
            rider_id = f"RDR-BKK-{rng.randint(100, 999)}"
            pouch_id = f"DOC-BAG-{rng.randint(1000, 9999)}"
            win_slot = rng.choice(["09:00 - 11:30 น.", "13:00 - 15:30 น.", "15:30 - 18:00 น."])
            pod_rule = rng.choice(["ยืนยันรหัส OTP 6 หลักและลงลายมือชื่อผู้รับตัวจริง", "ประทับตรารับเอกสารห้องสารบรรณพร้อมระบุเวลารับ"])
            hdr_lines.append(f"ใบนำส่งด่วนแมสเซ็นเจอร์วันเดียว (Same-Day POD) | รหัสพนักงานวิ่งส่ง: {rider_id}")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับ (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["รหัสซองนิรภัย", "กรอบเวลานำส่งด่วน", "น้ำหนักสุทธิ", "หลักฐานยืนยันการรับ (POD)", "การชำระค่าบริการ"],
                [pouch_id, win_slot, f"{weight_kg:.2f} กก.", pod_rule, cod_line],
            ]
            col_align = ["C", "C", "R", "L", "L"]
            ftr_lines = [f"หมายเหตุแมสเซ็นเจอร์: {note}"]
            lines = [
                *hdr_lines,
                f"ซองนิรภัย: {pouch_id} | เวลานำส่ง: {win_slot} | น้ำหนัก: {weight_kg:.2f} กก. | POD: {pod_rule} | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **รหัสพนักงานวิ่งส่ง**: `{rider_id}` | **ซองนิรภัย**: `{pouch_id}`\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| รหัสซองนิรภัย | กรอบเวลานำส่งด่วน | น้ำหนักสุทธิ | หลักฐานยืนยันการรับ (POD) | การชำระค่าบริการ |\n"
                "|---|---|---:|---|---|\n"
                f"| `{pouch_id}` | {win_slot} | {weight_kg:.2f} กก. | {pod_rule} | {cod_line} |\n\n"
                f"- **หมายเหตุแมสเซ็นเจอร์**: {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "cold_chain_temp_waybill":
            temp_zone = rng.choice(["แช่เย็น 2-8°C (Chilled Pharma/Fresh)", "แช่แข็ง -18°C (Frozen Cold-Chain)"])
            gel_packs = rng.randint(2, 6)
            probe_temp = round(rng.uniform(3.1, 6.4), 1) if "2-8" in temp_zone else round(rng.uniform(-20.5, -18.2), 1)
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับ (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["ช่วงอุณหภูมิควบคุม", "อุณหภูมิรับเข้า", "เจลทำความเย็น", "น้ำหนักสุทธิ", "เงื่อนไขชำระเงิน / SLA"],
                [temp_zone, f"{probe_temp} °C", f"{gel_packs} แพ็ค", f"{weight_kg:.2f} กก.", f"{cod_line} | ห้ามตัดระบบความเย็น"],
            ]
            col_align = ["L", "R", "C", "R", "L"]
            ftr_lines = [f"หมายเหตุควบคุมความเย็น: {note}"]
            lines = [
                *hdr_lines,
                f"โหมดความเย็น: {temp_zone} | อุณหภูมิรับเข้า: {probe_temp} °C | เจลเย็น: {gel_packs} แพ็ค | น้ำหนัก: {weight_kg:.2f} กก. | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| ช่วงอุณหภูมิควบคุม | อุณหภูมิรับเข้า | เจลทำความเย็น | น้ำหนักสุทธิ | เงื่อนไขชำระเงิน / SLA |\n"
                "|---|---:|---:|---:|---|\n"
                f"| {temp_zone} | {probe_temp} °C | {gel_packs} แพ็ค | {weight_kg:.2f} กก. | {cod_line} (ห้ามตัดระบบความเย็น) |\n\n"
                f"- **หมายเหตุควบคุมความเย็น**: {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "return_rma_waybill":
            rma_no = f"RMA-{rng.randint(2568, 2570)}-{rng.randint(10000, 99999)}"
            orig_inv = f"INV-{rng.randint(2025, 2027)}-{rng.randint(100000, 999999)}"
            ret_reason = rng.choice([
                "ส่งเคลมตรวจสอบอาการเสียในระยะประกันศูนย์",
                "ลูกค้าขอเปลี่ยนรุ่น/ขนาดตามเงื่อนไข 7 วัน",
                "พัสดุตีกลับคลังต้นทางเนื่องจากติดต่อผู้รับไม่ได้",
            ])
            hdr_lines.append(f"อ้างอิงใบเคลม/ตีกลับ: {rma_no} (ใบกำกับเดิม: {orig_inv})")
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับคืนคลัง (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["รหัส RMA", "ช่องตรวจรับคืน", "บรรจุภัณฑ์", "น้ำหนักสุทธิ", "สาเหตุการส่งคืน / สถานะ"],
                [rma_no, f"GATE-QC-{rng.randint(1, 8)}", dim_box, f"{weight_kg:.2f} กก.", ret_reason],
            ]
            col_align = ["C", "C", "L", "R", "L"]
            ftr_lines = [f"หมายเหตุคลังรับคืน: กรุณาถ่ายวิดีโอขณะเปิดกล่องพัสดุทุกครั้ง | {note}"]
            lines = [
                *hdr_lines,
                f"รหัส RMA: {rma_no} | บรรจุภัณฑ์: {dim_box} | น้ำหนักสุทธิ: {weight_kg:.2f} กก. | สาเหตุ: {ret_reason}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **อ้างอิงใบเคลม/ตีกลับ**: `{rma_no}` (ใบกำกับเดิม: `{orig_inv}`)\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับคืนคลัง (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| รหัส RMA | ช่องตรวจรับคืน | บรรจุภัณฑ์ | น้ำหนักสุทธิ | สาเหตุการส่งคืน / สถานะ |\n"
                "|---|---|---|---:|---|\n"
                f"| `{rma_no}` | `{tbl_rows[1][1]}` | {dim_box} | {weight_kg:.2f} กก. | {ret_reason} |\n\n"
                f"- **หมายเหตุคลังรับคืน**: กรุณาถ่ายวิดีโอขณะเปิดกล่องพัสดุทุกครั้ง | {note}"
            )
            use_boxed_waybill = True
        elif waybill_variant == "sorting_manifest_label":
            pcs = rng.randint(1, 6)
            hdr_lines.append(f"ผู้ส่ง (Sender): {sender} — {src_addr}")
            hdr_lines.append(f"ผู้รับ (Recipient): {recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}")
            tbl_rows = [
                ["รหัสโซนคัดแยก", "รูปแบบบรรจุภัณฑ์", "จำนวนชิ้น", "น้ำหนักสุทธิ", "เงื่อนไขชำระเงิน / SLA"],
                [route_code, dim_box, f"{pcs} ชิ้น", f"{weight_kg:.2f} กก.", f"{cod_line} | {sla_slot}"],
            ]
            col_align = ["C", "L", "C", "R", "L"]
            ftr_lines = [f"หมายเหตุนำจ่าย: {note}"]
            lines = [
                *hdr_lines,
                f"โซน: {route_code} | {dim_box} | จำนวน: {pcs} ชิ้น | น้ำหนักสุทธิ: {weight_kg:.2f} กก. | {cod_line} | {sla_slot}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n\n"
                "| รหัสโซนคัดแยก | รูปแบบบรรจุภัณฑ์ | จำนวนชิ้น | น้ำหนักสุทธิ | เงื่อนไขชำระเงิน / SLA |\n"
                "|---|---|---:|---:|---|\n"
                f"| `{route_code}` | {dim_box} | {pcs} ชิ้น | {weight_kg:.2f} กก. | {cod_line} ({sla_slot}) |\n\n"
                f"- **หมายเหตุนำจ่าย**: {note}"
            )
            use_boxed_waybill = True
        else:
            tbl_rows = [
                ["ส่วนข้อมูลจัดส่ง", "รายละเอียดชื่อและที่อยู่"],
                ["ผู้ส่ง (Sender)", f"{sender} — {src_addr}"],
                ["ผู้รับ (Recipient)", f"{recipient} (โทรสำนักงาน: {office_tel}) — {dst_addr}"],
                ["ขนาด/น้ำหนัก", f"{dim_box} | น้ำหนักสุทธิ {weight_kg:.2f} กก. | {cod_line}"],
            ]
            col_align = ["L", "L"]
            ftr_lines = [f"หมายเหตุนำจ่าย: {note}"]
            lines = [
                *hdr_lines,
                "========================================",
                f"ผู้ส่ง (Sender): {sender}",
                f"ต้นทาง: {src_addr}",
                "----------------------------------------",
                f"ผู้รับ (Recipient): {recipient} (โทรสำนักงาน: {office_tel})",
                f"ปลายทางจัดส่ง: {dst_addr}",
                "----------------------------------------",
                f"{dim_box} | น้ำหนักสุทธิ {weight_kg:.2f} กก. | {cod_line}",
                *ftr_lines,
            ]
            md = (
                f"## {carrier}\n"
                f"- **เลขพัสดุ (Tracking)**: `{track_no}` | **ศูนย์คัดแยก**: `{hub}` [{route_code}]\n"
                f"- **ผู้ส่ง (Sender)**: {sender} — {src_addr}\n"
                f"- **ผู้รับ (Recipient)**: {recipient} (โทรสำนักงาน: `{office_tel}`) — {dst_addr}\n"
                f"- **ขนาด/น้ำหนัก**: {dim_box} | น้ำหนักสุทธิ `{weight_kg:.2f} กก.` | {cod_line}\n"
                f"- **หมายเหตุนำจ่าย**: {note}"
            )
            use_boxed_waybill = rng.random() < 0.72
        if use_thai_digits:
            lines = [_to_thai_digits_natural(ln) for ln in lines]
            hdr_lines = [_to_thai_digits_natural(ln) for ln in hdr_lines]
            tbl_rows = [[_to_thai_digits_natural(c) for c in r] for r in tbl_rows]
            ftr_lines = [_to_thai_digits_natural(ln) for ln in ftr_lines]
            md = _to_thai_digits_natural(md)
        return {
            "doc_type": "thai_logistics_label",
            "preferred_style": rng.choice(["receipt", "document", "handwriting"]),
            "text": "\n".join(lines),
            "markdown": md,
            "structured": {
                "variant": waybill_variant,
                "carrier": carrier,
                "tracking_no": track_no,
                "hub": hub,
                "route_code": route_code,
                "sender": sender,
                "recipient": recipient,
                "package_box": dim_box,
                "weight_kg": weight_kg,
                "cod_thb": cod_amt,
            },
            "paper": rng.choice(["waybill", "thermal", "white"]),
            "header_lines": hdr_lines if use_boxed_waybill else None,
            "table_rows": tbl_rows if use_boxed_waybill else None,
            "col_align": col_align if use_boxed_waybill else None,
            "footer_lines": ftr_lines if use_boxed_waybill else None,
            "layout_decor": "waybill_barcode",
            "barcode_seed": track_no,
        }

    if mode == "thai_financial_table":
        fin_variant = rng.choice([
            "trial_balance",
            "withholding_50tawi",
            "bank_reconcile",
            "vat_pp30_ledger",
            "payroll_pnd1_summary",
            "ar_aging_schedule",
            "asset_depreciation_register",
            "ap_payment_voucher_schedule",
            "inventory_stock_valuation",
            "petty_cash_replenishment_ledger",
            "import_lc_landed_cost_sheet",
            "project_budget_variance_report",
            "wht_pnd53_corporate_schedule",
            "wht_pnd3_individual_schedule",
            "social_security_payroll_deduction_register",
            "multi_currency_fx_import_settlement_table",
        ])
        fy = rng.randint(2568, 2570)

        if fin_variant == "social_security_payroll_deduction_register":
            employer_org = rng.choice([s for s in THAI_STORES if s.startswith(("บริษัท", "หจก.", "สหกรณ์", "ศูนย์บริการ"))])
            sso_branch = f"10-{rng.randint(1000000, 9999999)}-00"
            pay_month = rng.choice(["มกราคม", "เมษายน", "กรกฎาคม", "กันยายน", "พฤศจิกายน"])
            title = f"ทะเบียนคุมเงินเดือน เงินสมทบประกันสังคม (สปส. 1-10) และภาษี ภ.ง.ด. 1 ประจำเดือน{pay_month} พ.ศ. {fy}"
            hdr_lines = [
                title,
                f"สถานประกอบการ: {employer_org} | เลขบัญชีนายจ้างประกันสังคม: {sso_branch}",
            ]
            tbl_rows = [["รหัสแผนก", "ชื่อหน่วยงาน / ฝ่ายปฏิบัติการ", "พนักงาน", "เงินเดือนรวม", "หัก สปส. (5%)", "ภาษี ภ.ง.ด. 1", "โอนเข้าบัญชีสุทธิ"]]
            md_lines = [
                f"### {title}",
                f"- **สถานประกอบการ**: {employer_org} | **เลขบัญชีนายจ้าง**: `{sso_branch}`",
                "",
                "| รหัสแผนก | ชื่อหน่วยงาน / ฝ่ายปฏิบัติการ | พนักงาน | เงินเดือนรวม | หัก สปส. (5%) | ภาษี ภ.ง.ด. 1 | โอนเข้าบัญชีสุทธิ |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            dept_pool = [
                ("HR-101", "ฝ่ายทรัพยากรบุคคลและธุรการกลาง"),
                ("ENG-204", "ฝ่ายวิศวกรรมระบบคลาวด์และข้อมูล"),
                ("SEC-309", "ศูนย์ปฏิบัติการความมั่นคงปลอดภัยไซเบอร์"),
                ("LOG-412", "ฝ่ายคลังพัสดุและประสานงานจัดส่ง"),
                ("ACC-508", "ฝ่ายบัญชีการเงินและตรวจสอบภายใน"),
            ]
            tot_hc = 0
            tot_gross = tot_sso = tot_pnd1 = tot_net = 0.0
            struct_rows = []
            for d_code, d_name in rng.sample(dept_pool, k=4):
                hc = rng.randint(4, 18)
                avg_sal = rng.randint(24, 58) * 1000
                gross_sal = round(float(hc * avg_sal), 2)
                # Thai SSO 5% capped at 750 THB per insured employee (15,000 THB ceiling)
                sso_ded = round(float(hc * 750.0), 2)
                pnd1_ded = round(gross_sal * rng.choice([0.035, 0.045, 0.055]), 2)
                net_pay = round(gross_sal - sso_ded - pnd1_ded, 2)
                tot_hc += hc
                tot_gross = round(tot_gross + gross_sal, 2)
                tot_sso = round(tot_sso + sso_ded, 2)
                tot_pnd1 = round(tot_pnd1 + pnd1_ded, 2)
                tot_net = round(tot_net + net_pay, 2)
                r_cells = [d_code, d_name, f"{hc} คน", f"{gross_sal:,.2f}", f"{sso_ded:,.2f}", f"{pnd1_ded:,.2f}", f"{net_pay:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{d_code}` | {d_name} | {hc} คน | {gross_sal:,.2f} | {sso_ded:,.2f} | {pnd1_ded:,.2f} | {net_pay:,.2f} |")
                struct_rows.append({"dept_code": d_code, "dept_name": d_name, "headcount": hc, "gross_thb": gross_sal, "sso_thb": sso_ded, "pnd1_thb": pnd1_ded, "net_thb": net_pay})
            tot_row = ["รวมทั้งสิ้น", "ยอดรวมเงินเดือนและรายการหักนำส่งประจำงวด", f"{tot_hc} คน", f"{tot_gross:,.2f}", f"{tot_sso:,.2f}", f"{tot_pnd1:,.2f}", f"{tot_net:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมทั้งสิ้น** | **ยอดรวมเงินเดือนและรายการหักนำส่งประจำงวด** | **{tot_hc} คน** | **{tot_gross:,.2f}** | **{tot_sso:,.2f}** | **{tot_pnd1:,.2f}** | **{tot_net:,.2f}** |")
            ftr_lines = [f"อนุมัติจ่ายเงินเดือนผ่านระบบ Payroll Direct Credit เรียบร้อยแล้ว | เงินสมทบส่วนนายจ้างสมทบเพิ่มอีก {tot_sso:,.2f} บาท"]
            col_align = ["C", "L", "C", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "employer": employer_org, "period": f"{pay_month} {fy}", "total_headcount": tot_hc, "total_gross_thb": tot_gross, "total_sso_thb": tot_sso, "total_pnd1_thb": tot_pnd1, "total_net_thb": tot_net, "rows": struct_rows}

        elif fin_variant == "multi_currency_fx_import_settlement_table":
            importer_org = rng.choice([s for s in THAI_STORES if s.startswith(("บริษัท", "หจก."))])
            title = f"ตารางคำนวณต้นทุนโอนเงินตราต่างประเทศตามสัญญา Forward FX ประจำปีบัญชี {fy} (หน่วย: บาท)"
            hdr_lines = [
                title,
                f"ผู้นำเข้า/ผู้ทำสัญญาแลกเปลี่ยน: {importer_org} | ธนาคารตัวแทนรับชำระ: ฝ่ายปริวรรตเงินตราต่างประเทศพาณิชย์",
            ]
            tbl_rows = [["เลขสัญญา FX", "สกุลเงิน", "ยอดตามอินวอยซ์", "อัตรา Forward", "มูลค่าเทียบเท่าบาท", "ค่าธรรมเนียม SWIFT", "ยอดตัดบัญชีสุทธิ (บาท)"]]
            md_lines = [
                f"### {title}",
                f"- **นิติบุคคลผู้ชำระค่าสินค้า**: {importer_org}",
                "",
                "| เลขสัญญา FX | สกุลเงิน | ยอดตามอินวอยซ์ | อัตรา Forward | มูลค่าเทียบเท่าบาท | ค่าธรรมเนียม SWIFT | ยอดตัดบัญชีสุทธิ (บาท) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            fx_specs = [
                ("USD", round(float(rng.randint(12, 65) * 1000), 2), round(rng.uniform(33.45, 35.85), 4)),
                ("EUR", round(float(rng.randint(8, 42) * 1000), 2), round(rng.uniform(36.20, 38.90), 4)),
                ("JPY", round(float(rng.randint(850, 4200) * 1000), 2), round(rng.uniform(0.2215, 0.2425), 4)),
                ("SGD", round(float(rng.randint(10, 48) * 1000), 2), round(rng.uniform(25.10, 26.85), 4)),
            ]
            tot_thb_eq = tot_fee = tot_settle = 0.0
            struct_rows = []
            for idx_fx, (ccy, fcy_amt, fwd_rate) in enumerate(fx_specs, 1):
                fx_ref = f"FWD-{fy}-{2400 + idx_fx * 19}"
                thb_eq = round(fcy_amt * fwd_rate, 2)
                swift_fee = rng.choice([450.00, 500.00, 550.00])
                net_debit = round(thb_eq + swift_fee, 2)
                tot_thb_eq = round(tot_thb_eq + thb_eq, 2)
                tot_fee = round(tot_fee + swift_fee, 2)
                tot_settle = round(tot_settle + net_debit, 2)
                r_cells = [fx_ref, ccy, f"{fcy_amt:,.2f}", f"{fwd_rate:.4f}", f"{thb_eq:,.2f}", f"{swift_fee:,.2f}", f"{net_debit:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{fx_ref}` | `{ccy}` | {fcy_amt:,.2f} | {fwd_rate:.4f} | {thb_eq:,.2f} | {swift_fee:,.2f} | {net_debit:,.2f} |")
                struct_rows.append({"fx_contract": fx_ref, "currency": ccy, "fcy_amount": fcy_amt, "forward_rate": fwd_rate, "thb_equivalent": thb_eq, "swift_fee_thb": swift_fee, "net_settlement_thb": net_debit})
            tot_row = ["รวมทั้งสิ้น", "-", "รวมต้นทุนโอนเงินตราต่างประเทศทั้งสิ้น", "-", f"{tot_thb_eq:,.2f}", f"{tot_fee:,.2f}", f"{tot_settle:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมทั้งสิ้น** | **-** | **รวมต้นทุนโอนเงินตราต่างประเทศทั้งสิ้น** | **-** | **{tot_thb_eq:,.2f}** | **{tot_fee:,.2f}** | **{tot_settle:,.2f}** |")
            ftr_lines = [f"กระทบยอดใบขนสินค้าขาเข้าและหลักฐานโอนเงินต่างประเทศ SWIFT MT103 ครบทุกสัญญา | ยอดตัดบัญชีรวม {tot_settle:,.2f} บาท"]
            col_align = ["C", "C", "R", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "importer": importer_org, "fiscal_year": fy, "total_thb_equivalent": tot_thb_eq, "total_swift_fee_thb": tot_fee, "total_settlement_thb": tot_settle, "rows": struct_rows}

        elif fin_variant == "wht_pnd3_individual_schedule":
            filer_org = rng.choice(THAI_STORES)
            filer_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            tax_month = rng.choice(["กุมภาพันธ์", "เมษายน", "กรกฎาคม", "ตุลาคม", "พฤศจิกายน"])
            title = f"ใบแนบ ภ.ง.ด. 3 สรุปรายการภาษีเงินได้บุคคลธรรมดาหัก ณ ที่จ่าย ประจำเดือน{tax_month} พ.ศ. {fy}"
            hdr_lines = [
                title,
                f"ผู้มีหน้าที่หักภาษี ณ ที่จ่าย: {filer_org} | เลขประจำตัวผู้เสียภาษีนิติบุคคล: {filer_tax}",
            ]
            tbl_rows = [["ลำดับ", "รหัสทะเบียนผู้รับเงิน", "ชื่อ-นามสกุลผู้มีเงินได้", "ประเภทเงินได้พึงประเมิน", "อัตรา", "จำนวนเงินที่จ่าย", "ภาษีที่หักนำส่ง"]]
            md_lines = [
                f"### {title}",
                f"- **ผู้มีหน้าที่หักภาษี ณ ที่จ่าย**: {filer_org} | **เลขผู้เสียภาษี**: `{filer_tax}`",
                "",
                "| ลำดับ | รหัสทะเบียนผู้รับเงิน | ชื่อ-นามสกุลผู้มีเงินได้ | ประเภทเงินได้พึงประเมิน | อัตรา | จำนวนเงินที่จ่าย | ภาษีที่หักนำส่ง |",
                "|---:|---|---|---|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            ind_payees = rng.sample(THAI_NAMES, k=4)
            pnd3_kinds = [
                ("ค่าวิชาชีพอิสระตรวจสอบและที่ปรึกษา (40(6))", 3),
                ("ค่าจ้างทำของพัฒนาระบบและออกแบบสื่อ (40(8))", 3),
                ("ค่าเช่าพื้นที่สำนักงานและโกดังเก็บพัสดุ (40(5))", 5),
                ("ค่าบริการขนส่งพัสดุรายเที่ยว (40(8))", 1),
            ]
            tot_paid = tot_tax = 0.0
            struct_rows = []
            for idx_p, p_person in enumerate(ind_payees, 1):
                vendor_ref = f"PND3-{fy}-{1000 + idx_p * 37}"
                inc_desc, rate_pct = pnd3_kinds[(idx_p - 1) % len(pnd3_kinds)]
                gross_amt = float(rng.randint(8, 95) * 1000)
                wht_amt = round(gross_amt * (rate_pct / 100.0), 2)
                tot_paid = round(tot_paid + gross_amt, 2)
                tot_tax = round(tot_tax + wht_amt, 2)
                r_cells = [str(idx_p), vendor_ref, p_person, inc_desc, f"{rate_pct}%", f"{gross_amt:,.2f}", f"{wht_amt:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| {idx_p} | `{vendor_ref}` | {p_person} | {inc_desc} | {rate_pct}% | {gross_amt:,.2f} | {wht_amt:,.2f} |")
                struct_rows.append({"seq": idx_p, "payee_ref": vendor_ref, "payee": p_person, "income_type": inc_desc, "rate_pct": rate_pct, "paid_thb": gross_amt, "wht_thb": wht_amt})
            tot_row = ["รวม", "-", "รวมยอดเงินได้บุคคลธรรมดาและภาษีหักนำส่งทั้งสิ้น", "-", "-", f"{tot_paid:,.2f}", f"{tot_tax:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวม** | **-** | **รวมยอดเงินได้บุคคลธรรมดาและภาษีหักนำส่งทั้งสิ้น** | **-** | **-** | **{tot_paid:,.2f}** | **{tot_tax:,.2f}** |")
            ftr_lines = [f"นำส่งกรมสรรพากรผ่านระบบ e-Filing (ภ.ง.ด. 3) ครบถ้วน | ยอดภาษีหักนำส่งรวม {tot_tax:,.2f} บาท"]
            col_align = ["C", "C", "L", "L", "C", "R", "R"]
            structured_fin = {"variant": fin_variant, "tax_id": filer_tax, "period": f"{tax_month} {fy}", "total_paid_thb": tot_paid, "total_wht_thb": tot_tax, "rows": struct_rows}

        elif fin_variant == "wht_pnd53_corporate_schedule":
            _corp_pool = [s for s in THAI_STORES if s.startswith(("บริษัท", "หจก.", "สหกรณ์", "โรงพิมพ์", "ศูนย์บริการ"))]
            filer_org = rng.choice(_corp_pool)
            filer_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            tax_month = rng.choice(["มกราคม", "มีนาคม", "มิถุนายน", "กันยายน", "ธันวาคม"])
            title = f"ใบแนบ ภ.ง.ด. 53 สรุปรายการภาษีเงินได้นิติบุคคลหัก ณ ที่จ่าย ประจำเดือน{tax_month} พ.ศ. {fy}"
            hdr_lines = [
                title,
                f"ผู้มีหน้าที่หักภาษี ณ ที่จ่าย: {filer_org} | เลขประจำตัวผู้เสียภาษี: {filer_tax}",
            ]
            tbl_rows = [["ลำดับ", "เลขผู้เสียภาษีผู้รับเงิน", "ชื่อนิติบุคคลผู้รับเงิน", "ประเภทเงินได้พึงประเมิน", "อัตรา", "จำนวนเงินที่จ่าย", "ภาษีที่หักนำส่ง"]]
            md_lines = [
                f"### {title}",
                f"- **ผู้มีหน้าที่หักภาษี ณ ที่จ่าย**: {filer_org} | **เลขผู้เสียภาษี**: `{filer_tax}`",
                "",
                "| ลำดับ | เลขผู้เสียภาษีผู้รับเงิน | ชื่อนิติบุคคลผู้รับเงิน | ประเภทเงินได้พึงประเมิน | อัตรา | จำนวนเงินที่จ่าย | ภาษีที่หักนำส่ง |",
                "|---:|---|---|---|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            payees = rng.sample([s for s in _corp_pool if s != filer_org], k=4)
            inc_kinds = [
                ("ค่าขนส่งพัสดุและโลจิสติกส์", 1),
                ("ค่าโฆษณาและประชาสัมพันธ์ดิจิทัล", 2),
                ("ค่าบริการบำรุงรักษาระบบและที่ปรึกษา", 3),
                ("ค่าเช่าเครื่องจักรและอุปกรณ์สำนักงาน", 5),
            ]
            tot_paid = tot_tax = 0.0
            struct_rows = []
            for idx_p, payee_name in enumerate(payees, 1):
                p_tax_id = "0105598" + "".join(str(rng.randint(0, 9)) for _ in range(6))
                inc_desc, rate_pct = inc_kinds[(idx_p - 1) % len(inc_kinds)]
                gross_amt = float(rng.randint(15, 190) * 1000)
                wht_amt = round(gross_amt * (rate_pct / 100.0), 2)
                tot_paid = round(tot_paid + gross_amt, 2)
                tot_tax = round(tot_tax + wht_amt, 2)
                r_cells = [str(idx_p), p_tax_id, payee_name, inc_desc, f"{rate_pct}%", f"{gross_amt:,.2f}", f"{wht_amt:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| {idx_p} | `{p_tax_id}` | {payee_name} | {inc_desc} | {rate_pct}% | {gross_amt:,.2f} | {wht_amt:,.2f} |")
                struct_rows.append({"seq": idx_p, "payee_tax_id": p_tax_id, "payee": payee_name, "income_type": inc_desc, "rate_pct": rate_pct, "paid_thb": gross_amt, "wht_thb": wht_amt})
            tot_row = ["รวม", "-", "รวมยอดเงินได้ที่จ่ายและภาษีหักนำส่งกรมสรรพากรทั้งสิ้น", "-", "-", f"{tot_paid:,.2f}", f"{tot_tax:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวม** | **-** | **รวมยอดเงินได้ที่จ่ายและภาษีหักนำส่งกรมสรรพากรทั้งสิ้น** | **-** | **-** | **{tot_paid:,.2f}** | **{tot_tax:,.2f}** |")
            ftr_lines = [f"ยื่นแบบ ภ.ง.ด. 53 อิเล็กทรอนิกส์ (e-Withholding Tax) ภายในวันที่ 15 ของเดือนถัดไป | รวมภาษีนำส่ง {tot_tax:,.2f} บาท"]
            col_align = ["C", "C", "L", "L", "C", "R", "R"]
            structured_fin = {"variant": fin_variant, "filer_tax_id": filer_tax, "period": f"{tax_month} {fy}", "total_paid_thb": tot_paid, "total_wht_thb": tot_tax, "rows": struct_rows}

        elif fin_variant == "project_budget_variance_report":
            proj_org = rng.choice(THAI_STORES)
            proj_code = f"PRJ-{fy}-{rng.randint(100, 999)}"
            rep_q = rng.choice(["ไตรมาสที่ 1", "ไตรมาสที่ 2", "ไตรมาสที่ 3", "ไตรมาสที่ 4"])
            title = f"ตารางเปรียบเทียบงบประมาณโครงการกับค่าใช้จ่ายจริง รหัส {proj_code} ({rep_q} พ.ศ. {fy})"
            hdr_lines = [
                title,
                f"หน่วยงานรับผิดชอบ: {proj_org} | ผู้รายงานงบประมาณ: {rng.choice(THAI_NAMES)} | หน่วย: บาท",
            ]
            tbl_rows = [["หมวดงบประมาณ", "รายการค่าใช้จ่ายโครงการ", "งบอนุมัติ (บาท)", "จ่ายจริง (บาท)", "ผลต่างคงเหลือ", "% เบิกจ่าย", "สถานะ"]]
            md_lines = [
                f"### {title}",
                f"- **หน่วยงานรับผิดชอบ**: {proj_org} | **งวดรายงาน**: {rep_q} พ.ศ. {fy}",
                "",
                "| หมวดงบประมาณ | รายการค่าใช้จ่ายโครงการ | งบอนุมัติ (บาท) | จ่ายจริง (บาท) | ผลต่างคงเหลือ | % เบิกจ่าย | สถานะ |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            b_pool = [
                ("BG-01", "ค่าพัฒนาและฝึกสอนแบบจำลอง OCR ภาษาไทย"),
                ("BG-02", "ค่าเช่าโครงสร้างพื้นฐานคลาวด์และพื้นที่เก็บข้อมูล NAS"),
                ("BG-03", "ค่าจ้างตรวจประเมินความปลอดภัยไซเบอร์และทดสอบเจาะระบบ"),
                ("BG-04", "ค่าจัดหาอุปกรณ์สแกนเอกสารและระบบกล้องวงจรปิดอาคาร"),
                ("BG-05", "ค่าอบรมบุคลากรและจัดทำคู่มือมาตรฐานข้อมูลเปิด"),
            ]
            picked_b = rng.sample(b_pool, k=4)
            tot_bud = tot_act = 0.0
            struct_rows = []
            for b_code, b_desc in picked_b:
                bud_v = float(rng.randint(120, 680) * 1000)
                act_v = round(bud_v * rng.uniform(0.62, 1.06), 2)
                var_v = round(bud_v - act_v, 2)
                pct_v = round((act_v / bud_v) * 100.0, 1)
                st_lbl = "ประหยัดงบ" if var_v >= 0 else "เกินงบเล็กน้อย"
                tot_bud = round(tot_bud + bud_v, 2)
                tot_act = round(tot_act + act_v, 2)
                r_cells = [b_code, b_desc, f"{bud_v:,.2f}", f"{act_v:,.2f}", f"{var_v:+,.2f}", f"{pct_v:.1f}%", st_lbl]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{b_code}` | {b_desc} | {bud_v:,.2f} | {act_v:,.2f} | {var_v:+,.2f} | {pct_v:.1f}% | {st_lbl} |")
                struct_rows.append({"code": b_code, "item": b_desc, "budget_thb": bud_v, "actual_thb": act_v, "variance_thb": var_v, "util_pct": pct_v, "status": st_lbl})
            tot_var = round(tot_bud - tot_act, 2)
            tot_pct = round((tot_act / tot_bud) * 100.0, 1) if tot_bud else 0.0
            tot_st = "อยู่ในกรอบงบประมาณ" if tot_var >= 0 else "ต้องขอโอนเปลี่ยนแปลงงบ"
            tot_row = ["รวมโครงการ", "สรุปยอดงบประมาณอนุมัติและเบิกจ่ายจริงสะสม", f"{tot_bud:,.2f}", f"{tot_act:,.2f}", f"{tot_var:+,.2f}", f"{tot_pct:.1f}%", tot_st]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมโครงการ** | **สรุปยอดงบประมาณอนุมัติและเบิกจ่ายจริงสะสม** | **{tot_bud:,.2f}** | **{tot_act:,.2f}** | **{tot_var:+,.2f}** | **{tot_pct:.1f}%** | **{tot_st}** |")
            ftr_lines = [f"สรุปอัตราการเบิกจ่ายสะสม {tot_pct:.1f}% | งบประมาณคงเหลือสุทธิ {tot_var:+,.2f} บาท ({tot_st})"]
            col_align = ["C", "L", "R", "R", "R", "R", "C"]
            structured_fin = {"variant": fin_variant, "organization": proj_org, "project_code": proj_code, "total_budget_thb": tot_bud, "total_actual_thb": tot_act, "variance_thb": tot_var, "rows": struct_rows}

        elif fin_variant == "petty_cash_replenishment_ledger":
            cust_org = rng.choice(THAI_STORES)
            cust_person = rng.choice(THAI_NAMES)
            rep_month = rng.choice(["มกราคม", "เมษายน", "กรกฎาคม", "ตุลาคม"])
            float_limit = float(rng.choice([20000, 30000, 50000]))
            title = f"ตารางสรุปเบิกชดเชยวงเงินสดย่อยระบบ Imprest ประจำเดือน{rep_month} พ.ศ. {fy}"
            hdr_lines = [
                title,
                f"หน่วยงาน: {cust_org} | ผู้รักษาเงินสดย่อย: {cust_person} | วงเงินสดย่อยตั้งต้น: {float_limit:,.2f} บาท",
            ]
            tbl_rows = [["วันที่จ่าย", "เลขใบสำคัญ", "รหัสบัญชี", "รายการจ่ายเงินสดย่อย", "แผนกที่เบิก", "จำนวนเงิน (บาท)", "หลักฐานแนบ"]]
            md_lines = [
                f"### {title}",
                f"- **หน่วยงาน**: {cust_org} | **ผู้รักษาเงินสดย่อย**: {cust_person} | **วงเงินตั้งต้น**: `{float_limit:,.2f} บาท`",
                "",
                "| วันที่จ่าย | เลขใบสำคัญ | รหัสบัญชี | รายการจ่ายเงินสดย่อย | แผนกที่เบิก | จำนวนเงิน (บาท) | หลักฐานแนบ |",
                "|---|---|---|---|---|---:|---|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            pc_pool = [
                ("5301-05", "ค่ากระดาษถ่ายเอกสารและแฟ้มจัดเก็บด่วน", "ฝ่ายสารบรรณ", 1250.00, "ใบกำกับภาษีอย่างย่อ"),
                ("5402-03", "ค่าส่งเอกสารด่วนไปรษณีย์ลงทะเบียนตอบรับ", "ฝ่ายกฎหมาย", 480.50, "ใบเสร็จไปรษณีย์"),
                ("5503-11", "ค่าหลอดไฟ LED และฟิวส์สำรองห้องเครื่อง", "ฝ่ายอาคาร", 1890.00, "ใบเสร็จรับเงิน"),
                ("5203-07", "ค่าธรรมเนียมคัดหนังสือรับรองนิติบุคคลกรมพัฒนาธุรกิจฯ", "ฝ่ายบัญชี", 600.00, "ใบเสร็จราชการ"),
                ("5301-08", "ค่าน้ำดื่มและชุดรับรองการประชุมตรวจรับงาน", "ฝ่ายโครงการ", 945.00, "ใบกำกับภาษีอย่างย่อ"),
            ]
            picked_pc = rng.sample(pc_pool, k=4)
            tot_spent = 0.0
            struct_rows = []
            for p_idx, (acc_c, desc_s, dept_s, amt_s, doc_ev) in enumerate(picked_pc, 1):
                dt_s = f"{p_idx * 5:02d}/10/{fy}"
                pcv_no = f"PC-{fy}-{310 + p_idx * 4:04d}"
                tot_spent = round(tot_spent + amt_s, 2)
                r_cells = [dt_s, pcv_no, acc_c, desc_s, dept_s, f"{amt_s:,.2f}", doc_ev]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| {dt_s} | `{pcv_no}` | `{acc_c}` | {desc_s} | {dept_s} | {amt_s:,.2f} | {doc_ev} |")
                struct_rows.append({"date": dt_s, "pcv_no": pcv_no, "account": acc_c, "description": desc_s, "dept": dept_s, "amount_thb": amt_s, "evidence": doc_ev})
            cash_left = round(float_limit - tot_spent, 2)
            tot_row = ["รวมเบิกชดเชย", "-", "-", "รวมยอดจ่ายจริงและขออนุมัติเบิกชดเชยเข้าวงเงินสดย่อย", "-", f"{tot_spent:,.2f}", "ตรวจครบ"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมเบิกชดเชย** | **-** | **-** | **รวมยอดจ่ายจริงและขออนุมัติเบิกชดเชยเข้าวงเงินสดย่อย** | **-** | **{tot_spent:,.2f}** | **ตรวจครบ** |")
            ftr_lines = [f"เงินสดคงเหลือตรวจนับจริง {cash_left:,.2f} บาท + ยอดขอเบิกชดเชย {tot_spent:,.2f} บาท = วงเงินตั้งต้น {float_limit:,.2f} บาท"]
            col_align = ["C", "C", "C", "L", "C", "R", "C"]
            structured_fin = {"variant": fin_variant, "organization": cust_org, "float_limit_thb": float_limit, "total_replenish_thb": tot_spent, "cash_on_hand_thb": cash_left, "rows": struct_rows}

        elif fin_variant == "import_lc_landed_cost_sheet":
            imp_org = rng.choice(THAI_STORES)
            entry_no = f"IMP-{fy}-{rng.randint(100000, 999999)}"
            fx_rate = round(rng.uniform(33.45, 35.85), 2)
            title = f"ตารางคำนวณต้นทุนนำเข้าสินค้าแยกตามใบขนขาเข้า เลขที่ {entry_no} (หน่วย: บาท)"
            hdr_lines = [
                title,
                f"ผู้นำเข้า: {imp_org} | อัตราแลกเปลี่ยนอ้างอิง ธปท.: {fx_rate:.2f} บาท/USD",
            ]
            tbl_rows = [["รหัสสินค้า", "รายการครุภัณฑ์และอะไหล่นำเข้า", "มูลค่า CIF (บาท)", "อากรขาเข้า", "ค่าท่าเรือ/ชิปปิ้ง", "ต้นทุนรวมเข้าคลัง", "ต้นทุน/หน่วย"]]
            md_lines = [
                f"### {title}",
                f"- **ผู้นำเข้า**: {imp_org} | **อัตราแลกเปลี่ยนอ้างอิง ธปท.**: `{fx_rate:.2f} บาท/USD`",
                "",
                "| รหัสสินค้า | รายการครุภัณฑ์และอะไหล่นำเข้า | มูลค่า CIF (บาท) | อากรขาเข้า | ค่าท่าเรือ/ชิปปิ้ง | ต้นทุนรวมเข้าคลัง | ต้นทุน/หน่วย |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            imp_pool = [
                ("IMP-NVME-01", "หน่วยความจำแฟลชเซิร์ฟเวอร์ Enterprise NVMe 4TB", 10, 0.00),
                ("IMP-OPT-04", "หัวรับส่งสัญญาณแสงไฟเบอร์ออปติก QSFP28 100G", 20, 0.05),
                ("IMP-BATT-09", "โมดูลแบตเตอรี่ลิเธียมฟอสเฟตระบบสำรองไฟ LFP 48V", 8, 0.10),
                ("IMP-SENS-12", "หัววัดอุณหภูมิและความชื้นอุตสาหกรรมความแม่นยำสูง", 25, 0.05),
                ("IMP-INV-07", "ชุดควบคุมการแปลงผันพลังงานแสงอาทิตย์ Hybrid MPPT", 6, 0.05),
            ]
            picked_imp = rng.sample(imp_pool, k=4)
            t_cif = t_duty = t_clear = t_land = 0.0
            struct_rows = []
            for sku_i, desc_i, qty_i, duty_r in picked_imp:
                cif_v = round(float(rng.randint(45, 220) * 1000), 2)
                duty_v = round(cif_v * duty_r, 2)
                clear_v = round(rng.randint(18, 65) * 100.0, 2)
                land_v = round(cif_v + duty_v + clear_v, 2)
                unit_v = round(land_v / qty_i, 2)
                t_cif = round(t_cif + cif_v, 2)
                t_duty = round(t_duty + duty_v, 2)
                t_clear = round(t_clear + clear_v, 2)
                t_land = round(t_land + land_v, 2)
                r_cells = [sku_i, f"{desc_i} ({qty_i} ชิ้น)", f"{cif_v:,.2f}", f"{duty_v:,.2f}", f"{clear_v:,.2f}", f"{land_v:,.2f}", f"{unit_v:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{sku_i}` | {desc_i} ({qty_i} ชิ้น) | {cif_v:,.2f} | {duty_v:,.2f} | {clear_v:,.2f} | {land_v:,.2f} | {unit_v:,.2f} |")
                struct_rows.append({"sku": sku_i, "item": desc_i, "qty": qty_i, "cif_thb": cif_v, "duty_thb": duty_v, "clearance_thb": clear_v, "landed_total_thb": land_v, "unit_cost_thb": unit_v})
            tot_row = ["รวมทั้งสิ้น", "รวมต้นทุนนำเข้าสินค้าตามใบขนขาเข้าสุทธิ", f"{t_cif:,.2f}", f"{t_duty:,.2f}", f"{t_clear:,.2f}", f"{t_land:,.2f}", "-"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมทั้งสิ้น** | **รวมต้นทุนนำเข้าสินค้าตามใบขนขาเข้าสุทธิ** | **{t_cif:,.2f}** | **{t_duty:,.2f}** | **{t_clear:,.2f}** | **{t_land:,.2f}** | **-** |")
            ftr_lines = [f"บันทึกต้นทุนนำเข้าคลังสินค้าเรียบร้อยแล้ว ต้นทุนรวมสุทธิ (ไม่รวมภาษีซื้อขอคืนได้) {t_land:,.2f} บาท"]
            col_align = ["C", "L", "R", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "importer": imp_org, "entry_no": entry_no, "fx_rate_thb_usd": fx_rate, "total_landed_thb": t_land, "rows": struct_rows}

        elif fin_variant == "ap_payment_voucher_schedule":
            payer_org = rng.choice(THAI_STORES)
            payer_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            run_month = rng.choice(["กุมภาพันธ์", "พฤษภาคม", "สิงหาคม", "พฤศจิกายน"])
            title = f"ตารางสรุปใบสำคัญจ่ายเจ้าหนี้การค้าและการโอนเงินสุทธิ ประจำเดือน{run_month} พ.ศ. {fy}"
            hdr_lines = [title, f"กิจการผู้สั่งจ่าย: {payer_org} | เลขประจำตัวผู้เสียภาษีนิติบุคคล: {payer_tax}"]
            tbl_rows = [["เลขใบสำคัญจ่าย", "ชื่อเจ้าหนี้การค้า", "มูลค่าก่อนภาษี", "VAT 7%", "หัก ณ ที่จ่าย 3%", "ยอดโอนสุทธิ", "ช่องทางชำระ"]]
            md_lines = [
                f"### {title}",
                f"- **กิจการผู้สั่งจ่าย**: {payer_org} | **เลขผู้เสียภาษี**: `{payer_tax}`",
                "",
                "| เลขใบสำคัญจ่าย | ชื่อเจ้าหนี้การค้า | มูลค่าก่อนภาษี | VAT 7% | หัก ณ ที่จ่าย 3% | ยอดโอนสุทธิ | ช่องทางชำระ |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            vendors = rng.sample([s for s in THAI_STORES if s != payer_org], k=4)
            t_sub = t_vat = t_wht = t_net = 0.0
            struct_rows = []
            for v_i, v_name in enumerate(vendors, 1):
                ap_no = f"APV-{fy}-{1040 + v_i * 13:04d}"
                sub_v = float(rng.randint(18, 260) * 1000)
                vat_v = round(sub_v * 0.07, 2)
                wht_v = round(sub_v * 0.03, 2)
                net_v = round(sub_v + vat_v - wht_v, 2)
                ch_pay = rng.choice(["SMART Next-Day", "BAHTNET", "PromptPay B2B"])
                t_sub = round(t_sub + sub_v, 2)
                t_vat = round(t_vat + vat_v, 2)
                t_wht = round(t_wht + wht_v, 2)
                t_net = round(t_net + net_v, 2)
                r_cells = [ap_no, v_name, f"{sub_v:,.2f}", f"{vat_v:,.2f}", f"{wht_v:,.2f}", f"{net_v:,.2f}", ch_pay]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{ap_no}` | {v_name} | {sub_v:,.2f} | {vat_v:,.2f} | {wht_v:,.2f} | {net_v:,.2f} | {ch_pay} |")
                struct_rows.append({"voucher_no": ap_no, "vendor": v_name, "subtotal": sub_v, "vat_7": vat_v, "wht_3": wht_v, "net_payable": net_v, "channel": ch_pay})
            tot_row = ["รวมสุทธิ", "รวมยอดอนุมัติสั่งจ่ายเจ้าหนี้การค้าประจำงวด", f"{t_sub:,.2f}", f"{t_vat:,.2f}", f"{t_wht:,.2f}", f"{t_net:,.2f}", "-"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมสุทธิ** | **รวมยอดอนุมัติสั่งจ่ายเจ้าหนี้การค้าประจำงวด** | **{t_sub:,.2f}** | **{t_vat:,.2f}** | **{t_wht:,.2f}** | **{t_net:,.2f}** | **-** |")
            ftr_lines = [f"ตรวจสอบใบวางบิลและใบกำกับภาษีครบถ้วนแล้ว อนุมัติโอนจ่ายสุทธิรวม {t_net:,.2f} บาท"]
            col_align = ["C", "L", "R", "R", "R", "R", "C"]
            structured_fin = {"variant": fin_variant, "tax_id": payer_tax, "period": f"{run_month} {fy}", "rows": struct_rows, "total_net_payable": t_net}

        elif fin_variant == "inventory_stock_valuation":
            wh_org = rng.choice(THAI_STORES)
            cut_month = rng.choice(["มีนาคม", "มิถุนายน", "กันยายน", "ธันวาคม"])
            title = f"บัญชีคุมสินค้าคงเหลือและต้นทุนถัวเฉลี่ยถ่วงน้ำหนัก ณ สิ้นเดือน{cut_month} พ.ศ. {fy}"
            hdr_lines = [title, f"คลังสินค้ากลาง: {wh_org} (หน่วยนับ: ชิ้น / มูลค่า: บาท)"]
            tbl_rows = [["รหัสพัสดุ", "รายการสินค้าและวัสดุคงคลัง", "ยกมา", "รับเข้า", "เบิกจ่าย", "คงเหลือ", "มูลค่าสุทธิ (บาท)"]]
            md_lines = [
                f"### {title}",
                f"- **คลังสินค้ากลาง**: {wh_org}",
                "",
                "| รหัสพัสดุ | รายการสินค้าและวัสดุคงคลัง | ยกมา | รับเข้า | เบิกจ่าย | คงเหลือ | มูลค่าสุทธิ (บาท) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            physical_stock_pool = [
                it for dom_idx, dom in enumerate(THAI_RECEIPT_DOMAINS) if dom_idx != 1
                for it in dom["items"] if not it[0].startswith("ค่า") and "บริการ" not in it[0]
            ]
            stock_items = rng.sample(physical_stock_pool, k=4)
            tot_end_qty = 0
            tot_val = 0.0
            struct_rows = []
            for s_idx, (s_name, u_cost) in enumerate(stock_items, 1):
                sku = f"SKU-{300 + s_idx * 9:04d}"
                q_open = rng.randint(15, 90)
                q_in = rng.randint(10, 65)
                q_out = rng.randint(8, q_open + q_in - 5)
                q_end = q_open + q_in - q_out
                val_end = round(q_end * u_cost, 2)
                tot_end_qty += q_end
                tot_val = round(tot_val + val_end, 2)
                r_cells = [sku, s_name, str(q_open), str(q_in), str(q_out), str(q_end), f"{val_end:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{sku}` | {s_name} | {q_open} | {q_in} | {q_out} | {q_end} | {val_end:,.2f} |")
                struct_rows.append({"sku": sku, "item": s_name, "opening": q_open, "received": q_in, "issued": q_out, "closing": q_end, "valuation_thb": val_end})
            tot_row = ["รวมคงคลัง", "รวมจำนวนคงเหลือและมูลค่าสินค้าคงคลังสุทธิ", "-", "-", "-", str(tot_end_qty), f"{tot_val:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมคงคลัง** | **รวมจำนวนคงเหลือและมูลค่าสินค้าคงคลังสุทธิ** | **-** | **-** | **-** | **{tot_end_qty}** | **{tot_val:,.2f}** |")
            ftr_lines = [f"ตรวจนับสินค้าคงคลังจริงตรงกับบัญชีคุมสต็อกทุกหมวด มูลค่าคงเหลือสุทธิ {tot_val:,.2f} บาท"]
            col_align = ["C", "L", "R", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "warehouse": wh_org, "as_of": f"{cut_month} {fy}", "rows": struct_rows, "total_closing_qty": tot_end_qty, "total_valuation_thb": tot_val}

        elif fin_variant == "asset_depreciation_register":
            holder_org = rng.choice(THAI_STORES)
            title = f"ทะเบียนคุมสินทรัพย์ถาวรและตารางคำนวณค่าเสื่อมราคา ประจำปีบัญชี {fy} (หน่วย: บาท)"
            hdr_lines = [title, f"นิติบุคคลเจ้าของสินทรัพย์: {holder_org} | วิธีคำนวณ: เส้นตรง (Straight-Line)"]
            tbl_rows = [["รหัสสินทรัพย์", "รายการครุภัณฑ์และสินทรัพย์ถาวร", "ราคาทุนเดิม", "อัตราเสื่อม/ปี", "ค่าเสื่อมปีนี้", "มูลค่าตามบัญชีสุทธิ"]]
            md_lines = [
                f"### {title}",
                f"- **กิจการ**: {holder_org} | **วิธีคำนวณ**: เส้นตรง (Straight-Line)",
                "",
                "| รหัสสินทรัพย์ | รายการครุภัณฑ์และสินทรัพย์ถาวร | ราคาทุนเดิม | อัตราเสื่อม/ปี | ค่าเสื่อมปีนี้ | มูลค่าตามบัญชีสุทธิ |",
                "|---|---|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            asset_pool = [
                ("FA-IT-101", "เครื่องแม่ข่ายประมวลผล GPU และตู้แร็คเซิร์ฟเวอร์", 20.0),
                ("FA-IT-108", "ระบบจัดเก็บข้อมูลเครือข่าย NAS ระดับองค์กร 10GbE", 20.0),
                ("FA-OF-204", "เครื่องสแกนเอกสารความเร็วสูงและระบบสารบรรณดิจิทัล", 20.0),
                ("FA-EN-302", "ชุดแผงโซลาร์เซลล์และอินเวอร์เตอร์บนหลังคาอาคาร", 10.0),
                ("FA-VH-405", "รถตู้ขนส่งพัสดุควบคุมอุณหภูมิประจำศูนย์กระจายสินค้า", 20.0),
            ]
            tot_cost = tot_dep = tot_nbv = 0.0
            struct_rows = []
            for a_code, a_name, rate_p in rng.sample(asset_pool, k=4):
                cost_v = float(rng.randint(45, 480) * 1000)
                dep_v = round(cost_v * (rate_p / 100.0), 2)
                age_y = rng.randint(1, 3)
                nbv_v = round(max(1.0, cost_v - dep_v * age_y), 2)
                tot_cost += cost_v
                tot_dep += dep_v
                tot_nbv += nbv_v
                r_cells = [a_code, a_name, f"{cost_v:,.2f}", f"{rate_p:.0f}%", f"{dep_v:,.2f}", f"{nbv_v:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{a_code}` | {a_name} | {cost_v:,.2f} | {rate_p:.0f}% | {dep_v:,.2f} | {nbv_v:,.2f} |")
                struct_rows.append({"asset_code": a_code, "name": a_name, "cost": cost_v, "rate_pct": rate_p, "annual_depreciation": dep_v, "net_book_value": nbv_v})
            tot_row = ["รวมทั้งสิ้น", "ยอดรวมทะเบียนสินทรัพย์ถาวรประจำงวด", f"{tot_cost:,.2f}", "-", f"{tot_dep:,.2f}", f"{tot_nbv:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมทั้งสิ้น** | **ยอดรวมทะเบียนสินทรัพย์ถาวรประจำงวด** | **{tot_cost:,.2f}** | **-** | **{tot_dep:,.2f}** | **{tot_nbv:,.2f}** |")
            ftr_lines = [f"ตรวจนับสินทรัพย์ประจำปีครบถ้วนตามทะเบียนคุม มูลค่าตามบัญชีสุทธิคงเหลือ {tot_nbv:,.2f} บาท"]
            col_align = ["C", "L", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "organization": holder_org, "fiscal_year": fy, "rows": struct_rows, "total_net_book_value": round(tot_nbv, 2)}

        elif fin_variant == "payroll_pnd1_summary":
            employer_org = rng.choice(THAI_STORES)
            employer_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            pay_month = rng.choice(["มกราคม", "มีนาคม", "พฤษภาคม", "สิงหาคม", "ตุลาคม", "ธันวาคม"])
            title = f"ทะเบียนเงินเดือน ค่าล่วงเวลา และภาษีหัก ณ ที่จ่าย (ภ.ง.ด. 1) ประจำเดือน{pay_month} พ.ศ. {fy}"
            hdr_lines = [
                title,
                f"นายจ้าง: {employer_org} | เลขประจำตัวผู้เสียภาษีนิติบุคคล: {employer_tax}",
            ]
            tbl_rows = [["รหัสพนักงาน", "ชื่อ-นามสกุลพนักงาน", "เงินเดือนปกติ", "ค่าล่วงเวลา/เบี้ยเลี้ยง", "หักประกันสังคม", "หักภาษี ภ.ง.ด. 1", "เงินได้สุทธิรับโอน"]]
            md_lines = [
                f"### {title}",
                f"- **นายจ้าง**: {employer_org} | **เลขผู้เสียภาษี**: `{employer_tax}`",
                "",
                "| รหัสพนักงาน | ชื่อ-นามสกุลพนักงาน | เงินเดือนปกติ | ค่าล่วงเวลา/เบี้ยเลี้ยง | หักประกันสังคม | หักภาษี ภ.ง.ด. 1 | เงินได้สุทธิรับโอน |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            emp_list = rng.sample(THAI_NAMES, k=4)
            tot_sal = tot_ot = tot_sso = tot_pnd = tot_net = 0.0
            struct_rows = []
            for e_i, e_name in enumerate(emp_list, 1):
                emp_id = f"EMP-{240 + e_i:04d}"
                base_sal = float(rng.randint(22, 85) * 1000)
                ot_pay = float(rng.choice([0, 1500, 2800, 4200, 6500]))
                sso = round(min(750.0, base_sal * 0.05), 2)
                pnd1 = round(max(0.0, (base_sal + ot_pay - 26000.0) * 0.05), 2)
                net_pay = round(base_sal + ot_pay - sso - pnd1, 2)
                tot_sal += base_sal
                tot_ot += ot_pay
                tot_sso += sso
                tot_pnd += pnd1
                tot_net += net_pay
                r_cells = [emp_id, e_name, f"{base_sal:,.2f}", f"{ot_pay:,.2f}", f"{sso:,.2f}", f"{pnd1:,.2f}", f"{net_pay:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{emp_id}` | {e_name} | {base_sal:,.2f} | {ot_pay:,.2f} | {sso:,.2f} | {pnd1:,.2f} | {net_pay:,.2f} |")
                struct_rows.append({"emp_id": emp_id, "name": e_name, "base_salary": base_sal, "ot": ot_pay, "sso": sso, "pnd1": pnd1, "net_pay": net_pay})
            tot_row = ["รวม", "รวมยอดจ่ายเงินเดือนและรายการหักประจำงวด", f"{tot_sal:,.2f}", f"{tot_ot:,.2f}", f"{tot_sso:,.2f}", f"{tot_pnd:,.2f}", f"{tot_net:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวม** | **รวมยอดจ่ายเงินเดือนและรายการหักประจำงวด** | **{tot_sal:,.2f}** | **{tot_ot:,.2f}** | **{tot_sso:,.2f}** | **{tot_pnd:,.2f}** | **{tot_net:,.2f}** |")
            ftr_lines = [f"โอนเข้าบัญชีเงินฝากพนักงานผ่านระบบ Payroll Batch เรียบร้อยแล้ว ยอดโอนสุทธิรวม {tot_net:,.2f} บาท"]
            col_align = ["C", "L", "R", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "tax_id": employer_tax, "period": f"{pay_month} {fy}", "rows": struct_rows, "total_net_pay": round(tot_net, 2)}

        elif fin_variant == "ar_aging_schedule":
            holder_org = rng.choice(THAI_STORES)
            asof_month = rng.choice(["มีนาคม", "มิถุนายน", "กันยายน", "ธันวาคม"])
            title = f"รายงานวิเคราะห์อายุลูกหนี้การค้าคงค้าง (AR Aging Schedule) ณ สิ้นเดือน{asof_month} พ.ศ. {fy}"
            hdr_lines = [title, f"กิจการ: {holder_org} (หน่วย: บาท)"]
            tbl_rows = [["รหัสลูกหนี้", "ชื่อนิติบุคคลลูกหนี้การค้า", "ยังไม่ครบกำหนด", "ค้างชำระ 1-30 วัน", "ค้างชำระ 31-60 วัน", "ยอดคงค้างรวม"]]
            md_lines = [
                f"### {title}",
                f"- **กิจการ**: {holder_org}",
                "",
                "| รหัสลูกหนี้ | ชื่อนิติบุคคลลูกหนี้การค้า | ยังไม่ครบกำหนด | ค้างชำระ 1-30 วัน | ค้างชำระ 31-60 วัน | ยอดคงค้างรวม |",
                "|---|---|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            debtors = rng.sample([s for s in THAI_STORES if s != holder_org], k=4)
            t_cur = t_30 = t_60 = t_all = 0.0
            struct_rows = []
            for d_idx, d_name in enumerate(debtors, 1):
                ar_code = f"AR-{100 + d_idx * 7:04d}"
                v_cur = float(rng.randint(15, 180) * 1000)
                v_30 = float(rng.choice([0, 0, 12000, 24500, 48000]))
                v_60 = float(rng.choice([0, 0, 0, 8500, 19000]))
                v_tot = round(v_cur + v_30 + v_60, 2)
                t_cur += v_cur
                t_30 += v_30
                t_60 += v_60
                t_all += v_tot
                r_cells = [ar_code, d_name, f"{v_cur:,.2f}", f"{v_30:,.2f}", f"{v_60:,.2f}", f"{v_tot:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{ar_code}` | {d_name} | {v_cur:,.2f} | {v_30:,.2f} | {v_60:,.2f} | {v_tot:,.2f} |")
                struct_rows.append({"ar_code": ar_code, "debtor": d_name, "current": v_cur, "overdue_1_30": v_30, "overdue_31_60": v_60, "total": v_tot})
            tot_row = ["รวมสุทธิ", "รวมยอดลูกหนี้การค้าตามช่วงอายุหนี้", f"{t_cur:,.2f}", f"{t_30:,.2f}", f"{t_60:,.2f}", f"{t_all:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมสุทธิ** | **รวมยอดลูกหนี้การค้าตามช่วงอายุหนี้** | **{t_cur:,.2f}** | **{t_30:,.2f}** | **{t_60:,.2f}** | **{t_all:,.2f}** |")
            ftr_lines = [f"หมายเหตุฝ่ายสินเชื่อ: ลูกหนี้เกินกำหนดเกิน 30 วันคิดเป็นร้อยละ {(t_60 / t_all * 100.0 if t_all else 0.0):.1f}% ของยอดลูกหนี้รวม"]
            col_align = ["C", "L", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "organization": holder_org, "as_of": f"{asof_month} {fy}", "rows": struct_rows, "total_receivable": round(t_all, 2)}

        elif fin_variant == "vat_pp30_ledger":
            holder_org = rng.choice(THAI_STORES)
            holder_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            tax_month = rng.choice(["มกราคม", "มีนาคม", "มิถุนายน", "กันยายน", "พฤศจิกายน"])
            ledger_side = rng.choice(["รายงานภาษีซื้อ (Input VAT)", "รายงานภาษีขาย (Output VAT)"])
            title = f"{ledger_side} สำหรับยื่นแบบ ภ.พ. 30 ประจำเดือน{tax_month} พ.ศ. {fy}"
            hdr_lines = [
                title,
                f"ชื่อผู้ประกอบการจดทะเบียน: {holder_org} | เลขประจำตัวผู้เสียภาษี: {holder_tax} (สำนักงานใหญ่)",
            ]
            tbl_rows = [["ลำดับ", "วันเดือนปี", "เลขที่ใบกำกับภาษี", "ชื่อผู้ซื้อ/ผู้ขายสินค้าหรือบริการ", "มูลค่าฐานภาษี", "ภาษีมูลค่าเพิ่ม 7%"]]
            md_lines = [
                f"### {title}",
                f"- **ชื่อผู้ประกอบการจดทะเบียน**: {holder_org} | **เลขประจำตัวผู้เสียภาษี**: `{holder_tax}`",
                "",
                "| ลำดับ | วันเดือนปี | เลขที่ใบกำกับภาษี | ชื่อผู้ซื้อ/ผู้ขายสินค้าหรือบริการ | มูลค่าฐานภาษี | ภาษีมูลค่าเพิ่ม 7% |",
                "|---:|---|---|---|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            partners = rng.sample(THAI_STORES, k=min(4, len(THAI_STORES)))
            tot_base = 0.0
            tot_vat = 0.0
            struct_rows = []
            for r_no, p_name in enumerate(partners, 1):
                inv_dt = f"{r_no * 6:02d}/{rng.randint(1, 12):02d}/{fy}"
                inv_code = f"TIV-{fy}-{rng.randint(10000, 99999)}"
                base_v = round(float(rng.randint(45, 680) * 100), 2)
                vat_v = round(base_v * 0.07, 2)
                tot_base = round(tot_base + base_v, 2)
                tot_vat = round(tot_vat + vat_v, 2)
                r_cells = [str(r_no), inv_dt, inv_code, p_name, f"{base_v:,.2f}", f"{vat_v:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| {r_no} | {inv_dt} | `{inv_code}` | {p_name} | {base_v:,.2f} | {vat_v:,.2f} |")
                struct_rows.append({"seq": r_no, "date": inv_dt, "tax_invoice_no": inv_code, "counterparty": p_name, "tax_base": base_v, "vat_7": vat_v})
            tot_row = ["รวม", "", "", "รวมมูลค่าฐานภาษีและภาษีมูลค่าเพิ่มประจำเดือน", f"{tot_base:,.2f}", f"{tot_vat:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวม** | | | **รวมมูลค่าฐานภาษีและภาษีมูลค่าเพิ่มประจำเดือน** | **{tot_base:,.2f}** | **{tot_vat:,.2f}** |")
            ftr_lines = [f"ยอดรวมสุทธิรวมภาษีมูลค่าเพิ่ม: {(tot_base + tot_vat):,.2f} บาท (ตรวจสอบตรงตามใบกำกับภาษีเต็มรูปแบบ)"]
            col_align = ["C", "C", "C", "L", "R", "R"]
            structured_fin = {"variant": fin_variant, "tax_id": holder_tax, "period": f"{tax_month} {fy}", "rows": struct_rows, "total_tax_base": tot_base, "total_vat": tot_vat}

        elif fin_variant == "withholding_50tawi":
            payer = rng.choice(THAI_STORES)
            payee = rng.choice(THAI_NAMES)
            payer_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            cert_no = f"50TV-{fy}-{rng.randint(10000, 99999)}"
            wht_pool = [
                ("ค่าจ้างทำของและบริการพัฒนาระบบ (มาตรา 40(8))", 3.0),
                ("ค่าเช่าพื้นที่วางเครื่องแม่ข่ายคลาวด์ (มาตรา 40(5))", 5.0),
                ("ค่าวิชาชีพอิสระตรวจสอบความปลอดภัย (มาตรา 40(6))", 3.0),
                ("ค่าขนส่งพัสดุนิติบุคคล (มาตรา 40(8))", 1.0),
            ]
            picked_wht = rng.sample(wht_pool, k=rng.randint(2, 3))
            pay_date = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{fy}"
            pnd_form = rng.choice(["ภ.ง.ด. 3", "ภ.ง.ด. 53"])
            title = f"หนังสือรับรองการหักภาษี ณ ที่จ่าย ตามมาตรา 50 ทวิ เลขที่ {cert_no}"
            hdr_lines = [
                title,
                f"ผู้มีหน้าที่หักภาษี ณ ที่จ่าย: {payer} (เลขผู้เสียภาษีนิติบุคคล: {payer_tax})",
                f"ผู้ถูกหักภาษี ณ ที่จ่าย: {payee} | แบบยื่นรายการ: {pnd_form}",
            ]
            tbl_rows = [["ประเภทเงินได้พึงประเมินที่จ่าย", "วันเดือนปีที่จ่าย", "จำนวนเงินที่จ่าย", "อัตราภาษี", "ภาษีที่หักนำส่ง"]]
            md_lines = [
                f"### {title}",
                f"- **ผู้มีหน้าที่หักภาษี ณ ที่จ่าย**: {payer} (เลขผู้เสียภาษีนิติบุคคล: `{payer_tax}`)",
                f"- **ผู้ถูกหักภาษี ณ ที่จ่าย**: {payee} | **แบบยื่นรายการ**: {pnd_form}",
                "",
                "| ประเภทเงินได้พึงประเมินที่จ่าย | วันเดือนปีที่จ่าย | จำนวนเงินที่จ่าย | อัตราภาษี | ภาษีที่หักนำส่ง |",
                "|---|---:|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            tot_paid = 0.0
            tot_tax = 0.0
            struct_rows = []
            for inc_name, rate in picked_wht:
                amt_paid = float(rng.randint(12, 240) * 1000)
                tax_amt = round(amt_paid * (rate / 100.0), 2)
                tot_paid += amt_paid
                tot_tax += tax_amt
                r_cells = [inc_name, pay_date, f"{amt_paid:,.2f}", f"{rate:.1f}%", f"{tax_amt:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| {inc_name} | {pay_date} | {amt_paid:,.2f} | {rate:.1f}% | {tax_amt:,.2f} |")
                struct_rows.append({"income_type": inc_name, "pay_date": pay_date, "paid": amt_paid, "rate_pct": rate, "tax_withheld": tax_amt})
            tot_row = ["รวมเงินที่จ่ายและภาษีที่หักนำส่งทั้งสิ้น", "", f"{tot_paid:,.2f}", "-", f"{tot_tax:,.2f}"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมเงินที่จ่ายและภาษีที่หักนำส่งทั้งสิ้น** | | **{tot_paid:,.2f}** | **-** | **{tot_tax:,.2f}** |")
            ftr_lines = ["ผู้จ่ายเงินรับรองว่าข้อความและตัวเลขข้างต้นถูกต้องตรงกับความจริงทุกประการ (หักภาษี ณ ที่จ่าย)"]
            col_align = ["L", "C", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "cert_no": cert_no, "payer_tax_id": payer_tax, "rows": struct_rows, "total_paid": round(tot_paid, 2), "total_tax_withheld": round(tot_tax, 2)}

        elif fin_variant == "bank_reconcile":
            acct_org = rng.choice(THAI_STORES)
            stmt_month = rng.choice(["มกราคม", "เมษายน", "กรกฎาคม", "ตุลาคม", "ธันวาคม"])
            title = f"รายงานกระทบยอดรายการเดินบัญชีเงินฝากกระแสรายวัน ประจำเดือน{stmt_month} {fy}"
            hdr_lines = [title, f"ชื่อบัญชีนิติบุคคล: {acct_org} (หน่วย: บาท)"]
            tbl_rows = [["วันที่-เวลา", "รหัสธุรกรรม", "รายการเดินบัญชี", "ถอน (เดบิต)", "ฝาก (เครดิต)", "ยอดคงเหลือ"]]
            md_lines = [
                f"### {title}",
                f"- **ชื่อบัญชี**: {acct_org}",
                "",
                "| วันที่-เวลา | รหัสธุรกรรม | รายการเดินบัญชี | ถอน (เดบิต) | ฝาก (เครดิต) | ยอดคงเหลือ |",
                "|---|---|---|---:|---:|---:|",
            ]
            lines = [*hdr_lines, " | ".join(tbl_rows[0])]
            bal = float(rng.randint(250, 900) * 1000)
            tx_desc_pool = [
                ("รับชำระค่าบริการระบบคลาวด์ตามใบแจ้งหนี้", False),
                ("โอนจ่ายค่าเช่าศูนย์ข้อมูลและโครงข่ายไฟเบอร์", True),
                ("รับโอนเงินพร้อมเพย์ธุรกิจจากลูกค้าโครงการ", False),
                ("หักบัญชีอัตโนมัติค่าไฟฟ้าห้องปฏิบัติการเซิร์ฟเวอร์", True),
                ("จ่ายค่าบำรุงรักษาซอฟต์แวร์ความมั่นคงปลอดภัย", True),
            ]
            struct_rows = []
            for d_i, (desc_t, is_debit) in enumerate(rng.sample(tx_desc_pool, k=4), 1):
                dt_str = f"{d_i * 5:02d}/11/{fy} {rng.randint(8, 18):02d}:{rng.randint(10, 59):02d}"
                ref_id = f"BAHT-{rng.randint(100000, 999999)}"
                amt_v = round(rng.randint(8500, 145000) + rng.choice([0.0, 0.25, 0.50, 0.75]), 2)
                if is_debit:
                    bal = round(bal - amt_v, 2)
                    deb_s, cred_s = f"{amt_v:,.2f}", "-"
                else:
                    bal = round(bal + amt_v, 2)
                    deb_s, cred_s = "-", f"{amt_v:,.2f}"
                r_cells = [dt_str, ref_id, desc_t, deb_s, cred_s, f"{bal:,.2f}"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| {dt_str} | `{ref_id}` | {desc_t} | {deb_s} | {cred_s} | {bal:,.2f} |")
                struct_rows.append({"datetime": dt_str, "ref": ref_id, "description": desc_t, "debit": amt_v if is_debit else 0.0, "credit": 0.0 if is_debit else amt_v, "balance": bal})
            ftr_lines = [f"ยอดคงเหลือยกไปสิ้นงวดสุทธิ: {bal:,.2f} บาท (ตรวจสอบตรงกับสมุดบัญชีแยกประเภท)"]
            col_align = ["C", "C", "L", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "account_holder": acct_org, "rows": struct_rows, "closing_balance": bal}

        else:
            qtr = rng.randint(1, 4)
            picked = rng.sample(THAI_FINANCIAL_ACCOUNTS, k=rng.randint(3, 5))
            tot_budget = 0.0
            tot_actual = 0.0
            tot_remain = 0.0
            title = f"ตารางงบทดลองและสรุปการเบิกจ่ายงบประมาณ ไตรมาสที่ {qtr}/{fy} (หน่วย: บาท)"
            hdr_lines = [title]
            tbl_rows = [["รหัสบัญชี", "รายการหมวดค่าใช้จ่าย", "งบประมาณอนุมัติ", "เบิกจ่ายจริง", "คงเหลือสุทธิ", "สัดส่วนใช้ไป"]]
            lines = [title, " | ".join(tbl_rows[0])]
            md_lines = [
                f"### {title}",
                "",
                "| รหัสบัญชี | รายการหมวดค่าใช้จ่าย | งบประมาณอนุมัติ | เบิกจ่ายจริง | คงเหลือสุทธิ | สัดส่วนใช้ไป |",
                "|---|---|---:|---:|---:|---:|",
            ]
            struct_rows = []
            for acc_code, acc_name in picked:
                budget = float(rng.randint(40, 950) * 1000)
                pct = rng.uniform(0.52, 0.98)
                actual = round(budget * pct, 2)
                remain = round(budget - actual, 2)
                used_pct = round((actual / budget) * 100.0, 1)
                tot_budget += budget
                tot_actual += actual
                tot_remain += remain
                r_cells = [acc_code, acc_name, f"{budget:,.2f}", f"{actual:,.2f}", f"{remain:,.2f}", f"{used_pct:.1f}%"]
                tbl_rows.append(r_cells)
                lines.append(" | ".join(r_cells))
                md_lines.append(f"| `{acc_code}` | {acc_name} | {budget:,.2f} | {actual:,.2f} | {remain:,.2f} | {used_pct:.1f}% |")
                struct_rows.append({"account_code": acc_code, "name": acc_name, "budget": budget, "actual": actual, "remaining": remain, "used_pct": used_pct})
            tot_pct = round((tot_actual / tot_budget) * 100.0, 1) if tot_budget else 0.0
            tot_row = ["รวมทั้งสิ้น", "ยอดรวมงบประมาณประจำงวด", f"{tot_budget:,.2f}", f"{tot_actual:,.2f}", f"{tot_remain:,.2f}", f"{tot_pct:.1f}%"]
            tbl_rows.append(tot_row)
            lines.append(" | ".join(tot_row))
            md_lines.append(f"| **รวมทั้งสิ้น** | **ยอดรวมงบประมาณประจำงวด** | **{tot_budget:,.2f}** | **{tot_actual:,.2f}** | **{tot_remain:,.2f}** | **{tot_pct:.1f}%** |")
            ftr_lines = []
            col_align = ["C", "L", "R", "R", "R", "R"]
            structured_fin = {"variant": fin_variant, "fiscal_quarter": f"Q{qtr}/{fy}", "rows": struct_rows, "total_budget": round(tot_budget, 2), "total_actual": round(tot_actual, 2), "total_remaining": round(tot_remain, 2)}

        if ftr_lines:
            md_lines.extend(["", *[f"*{fl}*" for fl in ftr_lines]])
        raw = "\n".join(lines + ftr_lines)
        md = "\n".join(md_lines)
        if use_thai_digits:
            raw = _to_thai_digits_natural(raw)
            md = _to_thai_digits_natural(md)
            hdr_lines = [_to_thai_digits_natural(ln) for ln in hdr_lines]
            tbl_rows = [[_to_thai_digits_natural(c) for c in r] for r in tbl_rows]
            ftr_lines = [_to_thai_digits_natural(ln) for ln in ftr_lines]
        return {
            "doc_type": "thai_financial_table",
            "preferred_style": "document",
            "text": raw,
            "markdown": md,
            "structured": structured_fin,
            "paper": rng.choice(["ledger", "white", "cream"]),
            "header_lines": hdr_lines,
            "table_rows": tbl_rows,
            "col_align": col_align,
            "footer_lines": ftr_lines,
            "layout_decor": rng.choice(["ledger_table", "grid_table"]),
        }

    # thai_technical_table
    tbl_kind = rng.choice(["security_advisory", "procurement_summary", "thai_lab_qc_table", "thai_solar_grid_telemetry"])
    if tbl_kind == "security_advisory":
        cve_rows = [
            (f"CVE-2026-{rng.randint(10000, 49999)}", rng.choice(["วิกฤต (Critical)", "สูง (High)", "ปานกลาง (Medium)"]), rng.choice(["อัปเดตแพตช์ทันที", "จำกัดสิทธิ์เครือข่าย", "ตรวจสอบบันทึก SIEM"])),
            (f"CVE-2025-{rng.randint(20000, 59999)}", rng.choice(["สูง (High)", "วิกฤต (Critical)"]), rng.choice(["เปลี่ยนคีย์การเข้าถึง", "บล็อกพอร์ตขาเข้า", "เปิดใช้งาน MFA"])),
            (f"CVE-2026-{rng.randint(50000, 79999)}", rng.choice(["ปานกลาง (Medium)", "สูง (High)"]), rng.choice(["ตรวจสอบ SBOM", "อัปเกรดไลบรารี", "เพิ่มกฎตรวจจับ Sigma"])),
        ]
        hdr_lines = ["ตารางสรุปช่องโหว่และการแก้ไข (Security Advisory Summary)"]
        tbl_rows = [["รหัสช่องโหว่", "ระดับความรุนแรง", "แนวทางแก้ไข"]]
        lines = [hdr_lines[0], "รหัสช่องโหว่ | ระดับความรุนแรง | แนวทางแก้ไข"]
        md_lines = [f"### {hdr_lines[0]}", "", "| รหัสช่องโหว่ | ระดับความรุนแรง | แนวทางแก้ไข |", "|---|---|---|"]
        for cid, sev, act in cve_rows:
            tbl_rows.append([cid, sev, act])
            lines.append(f"{cid} | {sev} | {act}")
            md_lines.append(f"| {cid} | {sev} | {act} |")
        col_align = ["C", "C", "L"]
        structured_tbl = {"rows": [{"cve": c, "severity": s, "action": a} for c, s, a in cve_rows]}
    elif tbl_kind == "thai_lab_qc_table":
        lab_no = f"LAB-QC-{rng.randint(2568, 2570)}-{rng.randint(1000, 9999)}"
        qc_candidates = [
            ("ค่าความเป็นกรดด่าง (pH)", f"{rng.uniform(6.8, 7.6):.2f}", "6.5 - 8.5", "ผ่านเกณฑ์"),
            ("ความขุ่นของน้ำ (Turbidity)", f"{rng.uniform(0.3, 2.4):.2f} NTU", "≤ 4.0 NTU", "ผ่านเกณฑ์"),
            ("คลอรีนอิสระคงเหลือ", f"{rng.uniform(0.25, 0.75):.2f} มก./ล.", "0.2 - 1.0 มก./ล.", "ผ่านเกณฑ์"),
            ("ฝุ่นละออง PM2.5 ภายในอาคาร", f"{rng.uniform(9.5, 22.0):.1f} มคก./ลบ.ม.", "≤ 37.5 มคก./ลบ.ม.", "ผ่านเกณฑ์"),
            ("อุณหภูมิห้องเย็นคลังเวชภัณฑ์", f"{rng.uniform(2.6, 6.2):.1f} °C", "2.0 - 8.0 °C", "ผ่านเกณฑ์"),
            ("แรงอัดคอนกรีตอายุ 28 วัน", f"{rng.randint(285, 345)} กก./ตร.ซม.", "≥ 240 กก./ตร.ซม.", "ผ่านเกณฑ์"),
        ]
        qc_pick = rng.sample(qc_candidates, k=4)
        hdr_lines = [f"รายงานผลการตรวจวิเคราะห์และควบคุมคุณภาพ (Lab QC Report) เลขที่: {lab_no}"]
        tbl_rows = [["พารามิเตอร์ที่ตรวจวัด", "ผลตรวจวัด", "เกณฑ์มาตรฐาน", "ผลการประเมิน"]]
        lines = [hdr_lines[0], "พารามิเตอร์ที่ตรวจวัด | ผลตรวจวัด | เกณฑ์มาตรฐาน | ผลการประเมิน"]
        md_lines = [f"### {hdr_lines[0]}", "", "| พารามิเตอร์ที่ตรวจวัด | ผลตรวจวัด | เกณฑ์มาตรฐาน | ผลการประเมิน |", "|---|---:|---:|---|"]
        for p_name, p_val, p_std, p_res in qc_pick:
            tbl_rows.append([p_name, p_val, p_std, p_res])
            lines.append(f"{p_name} | {p_val} | {p_std} | {p_res}")
            md_lines.append(f"| {p_name} | {p_val} | {p_std} | {p_res} |")
        col_align = ["L", "R", "R", "C"]
        structured_tbl = {"lab_no": lab_no, "rows": [{"parameter": a, "measured": b, "standard": c, "result": d} for a, b, c, d in qc_pick]}
    elif tbl_kind == "thai_solar_grid_telemetry":
        site_id = f"PV-{rng.choice(['BKK', 'CNX', 'RYG', 'KKN', 'AYT'])}-{rng.randint(101, 999)}"
        inv_rows = [
            ("อินเวอร์เตอร์ชุดที่ 1 (อาคาร A)", f"{rng.uniform(42.0, 58.5):.1f} kW", f"{rng.uniform(310.0, 445.0):.1f} kWh", "ปกติ (Online)"),
            ("อินเวอร์เตอร์ชุดที่ 2 (อาคาร B)", f"{rng.uniform(38.0, 54.0):.1f} kW", f"{rng.uniform(285.0, 410.0):.1f} kWh", "ปกติ (Online)"),
            ("ระบบกักเก็บพลังงาน BESS-01", f"{rng.uniform(18.0, 32.0):.1f} kW", f"SOC {rng.randint(72, 96)}%", "กำลังคายประจุ"),
            ("มิเตอร์เชื่อมต่อโครงข่าย (Grid)", f"{rng.uniform(12.0, 28.5):.1f} kW", f"PF {rng.uniform(0.96, 0.99):.2f}", "ผ่านเกณฑ์ กฟน."),
        ]
        hdr_lines = [f"ตารางสรุปการผลิตไฟฟ้าโซลาร์รูฟท็อปและโครงข่าย (Solar Telemetry) สถานี: {site_id}"]
        tbl_rows = [["อุปกรณ์ / หน่วยผลิต", "กำลังไฟฟ้า", "พลังงานสะสม / สถานะ", "ผลการตรวจสอบ"]]
        lines = [hdr_lines[0], "อุปกรณ์ / หน่วยผลิต | กำลังไฟฟ้า | พลังงานสะสม / สถานะ | ผลการตรวจสอบ"]
        md_lines = [f"### {hdr_lines[0]}", "", "| อุปกรณ์ / หน่วยผลิต | กำลังไฟฟ้า | พลังงานสะสม / สถานะ | ผลการตรวจสอบ |", "|---|---:|---:|---|"]
        for u_name, kw, kwh, st in inv_rows:
            tbl_rows.append([u_name, kw, kwh, st])
            lines.append(f"{u_name} | {kw} | {kwh} | {st}")
            md_lines.append(f"| {u_name} | {kw} | {kwh} | {st} |")
        col_align = ["L", "R", "R", "C"]
        structured_tbl = {"site_id": site_id, "rows": [{"unit": a, "power": b, "energy": c, "status": d} for a, b, c, d in inv_rows]}
    else:
        proc_items = rng.sample(THAI_ITEMS, k=3)
        hdr_lines = ["ตารางสรุปการจัดซื้อจัดจ้างและงบประมาณ (Procurement Summary)"]
        tbl_rows = [["รายการพัสดุ", "จำนวน", "งบประมาณ (บาท)", "สถานะ"]]
        lines = [hdr_lines[0], "รายการพัสดุ | จำนวน | งบประมาณ (บาท) | สถานะ"]
        md_lines = [f"### {hdr_lines[0]}", "", "| รายการพัสดุ | จำนวน | งบประมาณ (บาท) | สถานะ |", "|---|---:|---:|---|"]
        proc_rows = []
        for pname, uprice in proc_items:
            qty = rng.randint(2, 12)
            budget = qty * uprice
            status = rng.choice(["อนุมัติแล้ว", "รอตรวจรับ", "เบิกจ่ายครบถ้วน"])
            tbl_rows.append([pname, str(qty), f"{budget:,.2f}", status])
            lines.append(f"{pname} | {qty} | {budget:,.2f} | {status}")
            md_lines.append(f"| {pname} | {qty} | {budget:,.2f} | {status} |")
            proc_rows.append({"item": pname, "qty": qty, "budget_thb": budget, "status": status})
        col_align = ["L", "R", "R", "C"]
        structured_tbl = {"rows": proc_rows}
    return {
        "doc_type": "thai_technical_table",
        "preferred_style": "document",
        "text": "\n".join(lines),
        "markdown": "\n".join(md_lines),
        "structured": structured_tbl,
        "paper": rng.choice(["white", "cream", "ledger"]),
        "header_lines": hdr_lines,
        "table_rows": tbl_rows,
        "col_align": col_align,
        "footer_lines": [],
        "layout_decor": "grid_table",
    }


def _apply_mesh_distortion(img, rng, is_handwriting, bg_fill):
    """Apply diverse Thai handwriting baseline warps (wave/slant, mid-line sag/arch, fatigue droop) or camera curl/perspective."""
    from PIL import Image

    w, h = img.size
    if w < 80 or h < 48:
        return img, "flat"

    pad = 16 if is_handwriting else 10
    padded = Image.new("RGB", (w + pad * 2, h + pad * 2), bg_fill)
    padded.paste(img, (pad, pad))
    pw, ph = padded.size

    nx = 14 if is_handwriting else 10
    ny = 6 if is_handwriting else 4
    if is_handwriting:
        profile = rng.choice([
            "handwriting_wave_slant",
            "handwriting_sag_arch",
            "handwriting_fatigue_droop",
            "handwriting_pinch_stretch",
            "handwriting_stair_step",
            "handwriting_margin_crowd",
            "handwriting_left_indent_bounce",
            "handwriting_interline_breath",
            "handwriting_cursive_shear_accel",
            "handwriting_vowel_stack_breathing",
            "handwriting_form_line_hug",
            "handwriting_wrist_arc_pivot",
            "handwriting_clipboard_bottom_cramp",
            "handwriting_notebook_spine_lift",
            "handwriting_rapid_clause_taper",
            "handwriting_ballpoint_start_skip_drag",
            "handwriting_two_column_ledger_fill",
            "handwriting_thumb_hold_corner_curl",
        ])
    else:
        profile = rng.choice(["camera_page_curl", "camera_perspective_keystone", "camera_cylinder_bow"])

    wave_amp = rng.uniform(2.0, 5.4) if is_handwriting else rng.uniform(0.5, 1.8)
    wave_freq = rng.uniform(1.1, 2.5) * math.pi
    phase = rng.uniform(0.0, 2.0 * math.pi)
    slant = rng.uniform(-0.045, 0.045) if is_handwriting else rng.uniform(-0.014, 0.014)
    drift_y = rng.uniform(-3.0, 3.0) if is_handwriting else rng.uniform(-1.0, 1.0)
    arch_amp = rng.uniform(-5.2, 5.2)
    droop_amp = rng.uniform(2.5, 6.2) * rng.choice([-1.0, 1.0])
    pinch_amp = rng.uniform(2.2, 5.5) * rng.choice([-1.0, 1.0])
    step_amp = rng.uniform(1.8, 4.0) * rng.choice([-1.0, 1.0])
    crowd_amp = rng.uniform(3.5, 8.0)
    bounce_amp = rng.uniform(2.4, 5.4) * rng.choice([-1.0, 1.0])
    breath_amp = rng.uniform(1.8, 4.2) * rng.choice([-1.0, 1.0])
    accel_shear = rng.uniform(0.018, 0.052) * rng.choice([-1.0, 1.0])
    stack_amp = rng.uniform(1.6, 3.6)
    hug_lift = rng.uniform(2.0, 4.6)
    wrist_arc = rng.uniform(2.4, 5.2) * rng.choice([-1.0, 1.0])
    cramp_amp = rng.uniform(2.0, 4.8)
    spine_lift = rng.uniform(2.4, 5.4)
    spine_left = rng.random() < 0.5
    taper_amp = rng.uniform(1.6, 3.4)
    persp_x = rng.uniform(-0.018, 0.018)
    persp_y = rng.uniform(-0.014, 0.014)

    def src_pt(ix, iy):
        x = (ix / nx) * pw
        y = (iy / ny) * ph
        if 0 < ix < nx or 0 < iy < ny:
            u = ix / nx
            v = iy / ny
            if profile == "handwriting_sag_arch":
                dy = arch_amp * (4.0 * u * (1.0 - u) - 0.5) + 0.45 * wave_amp * math.sin(u * wave_freq + phase)
                dx = slant * (y - ph * 0.5) + 1.4 * math.sin(u * 2.0 * math.pi + phase)
            elif profile == "handwriting_fatigue_droop":
                dy = droop_amp * ((u ** 1.65) - 0.35) + 0.5 * wave_amp * math.sin(u * wave_freq + phase)
                dx = (slant + 0.018 * u) * (y - ph * 0.5)
            elif profile == "handwriting_pinch_stretch":
                # Wrist speed compression mid-phrase + gentle vertical tremor preserving Thai upper vowel/tone stacks
                dx = pinch_amp * math.sin(u * 2.0 * math.pi + phase) + slant * (y - ph * 0.5)
                dy = 0.65 * wave_amp * math.sin(u * (wave_freq * 1.35) + phase) + drift_y * (u - 0.5)
            elif profile == "handwriting_stair_step":
                # Multi-clause wrist-pivot baseline resets across horizontal segments
                seg_phase = (u * 3.0) - math.floor(u * 3.0)
                dy = step_amp * (seg_phase - 0.5) + 0.35 * wave_amp * math.sin(u * wave_freq + phase)
                dx = (slant - 0.012 * math.cos(u * math.pi)) * (y - ph * 0.5)
            elif profile == "handwriting_margin_crowd":
                # Right-margin form-box crowding: progressive horizontal squeeze & downward tuck past 60% width
                tail = max(0.0, (u - 0.58) / 0.42)
                dx = -crowd_amp * (tail ** 1.55) * (1.0 - u * 0.35) + (slant + 0.02 * tail) * (y - ph * 0.5)
                dy = 0.45 * wave_amp * math.sin(u * wave_freq + phase) + 2.8 * (tail ** 1.4)
            elif profile == "handwriting_left_indent_bounce":
                # Pen-landing bounce on initial Thai consonants/vowels damping smoothly across the line
                damp = math.exp(-2.1 * u)
                dy = bounce_amp * damp * math.sin(u * 3.2 * math.pi + phase) + drift_y * (u - 0.5)
                dx = (slant * (1.0 + 0.45 * damp)) * (y - ph * 0.5) + 1.6 * damp * math.cos(u * 2.0 * math.pi)
            elif profile == "handwriting_interline_breath":
                # Multi-line vertical line-spacing breathing rhythm across unruled/loosely ruled Thai notes
                dy = breath_amp * math.sin(v * 2.0 * math.pi + phase) * (0.65 + 0.35 * math.cos(u * math.pi)) + 0.45 * wave_amp * math.sin(u * wave_freq + phase)
                dx = slant * (y - ph * 0.5) + 1.2 * math.sin((u + v) * math.pi + phase)
            elif profile == "handwriting_cursive_shear_accel":
                # Progressive forward italic shear acceleration across each clause while keeping Thai upper/lower vowel clearance intact
                eff_slant = slant + accel_shear * (u ** 1.35)
                dx = eff_slant * (y - ph * 0.5) + 1.5 * math.sin(u * math.pi * 1.5 + phase)
                dy = 0.5 * wave_amp * math.sin(u * wave_freq + phase) + drift_y * (u ** 1.2 - 0.45)
            elif profile == "handwriting_vowel_stack_breathing":
                # Subtle vertical micro-clearance modulation preserving Thai multi-tier vowel/tone stacks (ิ ี ึ ื + ่ ้ ๊ ๋)
                v_centered = v - 0.5
                dy = stack_amp * v_centered * (0.55 + 0.45 * math.sin(u * 4.0 * math.pi + phase)) + 0.38 * wave_amp * math.sin(u * wave_freq + phase)
                dx = slant * (y - ph * 0.5) + 1.35 * math.sin(u * 2.5 * math.pi + phase)
            elif profile == "handwriting_form_line_hug":
                # Form-field baseline hugging: anchored at left/right margins with mid-span upward wrist lift for Thai lower vowels (ุ ู)
                span_bell = math.sin(u * math.pi) ** 1.3
                dy = -hug_lift * span_bell + 0.32 * wave_amp * math.sin(u * 3.0 * math.pi + phase)
                dx = (slant * (0.8 + 0.4 * span_bell)) * (y - ph * 0.5) + 1.1 * (u - 0.5) * span_bell
            elif profile == "handwriting_wrist_arc_pivot":
                # Forearm/wrist sweep arc across wide Thai clauses with coupled radial character fan-out
                u_rel = u - 0.45
                dy = wrist_arc * (u_rel ** 2 - 0.12) + 0.35 * wave_amp * math.sin(u * wave_freq + phase)
                dx = (slant + 0.032 * u_rel) * (y - ph * 0.5) + 1.25 * math.sin(u * math.pi + phase)
            elif profile == "handwriting_clipboard_bottom_cramp":
                # Unsupported palm near bottom of clipboard/pad causing progressive lower-row climb & horizontal squeeze
                btm = max(0.0, (v - 0.35) / 0.65)
                dy = -cramp_amp * (btm ** 1.4) * (0.4 + 0.6 * u) + 0.4 * wave_amp * math.sin(u * 3.4 * math.pi + phase)
                dx = (slant - 0.022 * btm) * (y - ph * 0.5) - 1.8 * btm * (u ** 1.5)
            elif profile == "handwriting_notebook_spine_lift":
                # Stitched/spiral Thai notebook inner-gutter bow & slight horizontal crowding near left or right binding
                d_gutter = u if spine_left else (1.0 - u)
                gutter_decay = math.exp(-4.2 * d_gutter)
                dy = -spine_lift * gutter_decay * (0.7 + 0.3 * math.cos((v - 0.5) * math.pi)) + 0.35 * wave_amp * math.sin(u * wave_freq + phase)
                sign_x = 1.0 if spine_left else -1.0
                dx = sign_x * 2.6 * gutter_decay * d_gutter * 4.0 + slant * (y - ph * 0.5)
            elif profile == "handwriting_rapid_clause_taper":
                # Fast note-taking taper: slight vertical glyph-span tightening toward right half while preserving vowel/tone stacks
                v_rel = v - 0.5
                taper = max(0.0, (u - 0.25) / 0.75)
                dy = taper_amp * v_rel * (taper ** 1.25) + 0.42 * wave_amp * math.sin(u * wave_freq + phase) + drift_y * 0.5 * (u - 0.5)
                dx = (slant + 0.016 * taper) * (y - ph * 0.5) + 1.15 * math.sin(u * 2.2 * math.pi + phase)
            elif profile == "handwriting_ballpoint_start_skip_drag":
                # Initial ballpoint pen-tip hesitation at left margin transitioning into smooth mid-line wrist glide
                start_drag = math.exp(-5.0 * u)
                dy = 2.6 * start_drag * math.cos((v - 0.5) * math.pi) + 0.46 * wave_amp * math.sin(u * (wave_freq * 1.15) + phase)
                dx = -3.1 * start_drag * (1.0 - u) + (slant + 0.022 * (1.0 - start_drag)) * (y - ph * 0.5)
            elif profile == "handwriting_two_column_ledger_fill":
                # Two-zone wrist-reposition dip & micro-shear shift when filling label + value columns on Thai forms
                col_reset = math.exp(-((u - 0.48) ** 2) / 0.018)
                dy = 2.4 * math.sin(u * 2.0 * math.pi) - 2.1 * col_reset + 0.35 * wave_amp * math.sin(u * wave_freq + phase)
                dx = (slant + (0.020 if u >= 0.48 else -0.012)) * (y - ph * 0.5) + 1.4 * col_reset
            elif profile == "handwriting_thumb_hold_corner_curl":
                # Writer's non-dominant thumb pinning bottom corner while writing across a counter pad
                cx_ref = 0.08 if spine_left else 0.92
                dist_sq = ((u - cx_ref) ** 2) + ((v - 0.88) ** 2)
                pin_pull = math.exp(-3.6 * dist_sq)
                dy = 3.2 * pin_pull * (v - 0.5) + 0.44 * wave_amp * math.sin(u * wave_freq + phase)
                dx = (2.4 if spine_left else -2.4) * pin_pull * (0.5 - abs(u - 0.5)) + slant * (y - ph * 0.5)
            elif profile == "camera_perspective_keystone":
                dx = persp_x * pw * (v - 0.5) * (u - 0.5) * 2.0 + slant * (y - ph * 0.5)
                dy = persp_y * ph * (u - 0.5) * (v - 0.5) * 2.0 + wave_amp * math.sin(u * math.pi)
            elif profile == "camera_cylinder_bow":
                # Thermal roll / thick ledger spine bow near top/left edge
                dy = wave_amp * 1.25 * (4.0 * u * (1.0 - u) - 0.5)
                dx = persp_x * pw * ((v - 0.5) ** 2)
            else:
                dy = wave_amp * math.sin(u * wave_freq + phase) + drift_y * (u - 0.5)
                dx = slant * (y - ph * 0.5)
            if is_handwriting:
                dy += rng.uniform(-0.85, 0.85)
                dx += rng.uniform(-0.65, 0.65)
            x = max(0.0, min(float(pw), x - dx))
            y = max(0.0, min(float(ph), y - dy))
        return (x, y)

    mesh = []
    for iy in range(ny):
        for ix in range(nx):
            x0 = int(round((ix / nx) * pw))
            y0 = int(round((iy / ny) * ph))
            x1 = int(round(((ix + 1) / nx) * pw))
            y1 = int(round(((iy + 1) / ny) * ph))
            p00 = src_pt(ix, iy)
            p01 = src_pt(ix, iy + 1)
            p11 = src_pt(ix + 1, iy + 1)
            p10 = src_pt(ix + 1, iy)
            mesh.append((
                (x0, y0, x1, y1),
                (p00[0], p00[1], p01[0], p01[1], p11[0], p11[1], p10[0], p10[1]),
            ))

    warped = padded.transform((pw, ph), Image.Transform.MESH, mesh, resample=Image.Resampling.BICUBIC)
    return warped, profile


def _build_paper_overlay(size, paper_kind, rng):
    from PIL import Image, ImageDraw

    ow, oh = size
    overlay = Image.new("RGB", (ow, oh), (255, 255, 255))
    draw = ImageDraw.Draw(overlay)
    if paper_kind == "ruled":
        step = rng.randint(36, 48)
        for y in range(step, oh, step):
            draw.line([(0, y), (ow, y)], fill=(205, 220, 242), width=1)
        draw.line([(28, 0), (28, oh)], fill=(242, 195, 195), width=1)
    elif paper_kind == "grid":
        step = rng.randint(26, 34)
        for y in range(0, oh, step):
            draw.line([(0, y), (ow, y)], fill=(224, 232, 240), width=1)
        for x in range(0, ow, step):
            draw.line([(x, 0), (x, oh)], fill=(224, 232, 240), width=1)
    elif paper_kind == "thermal":
        for _ in range(max(4, ow // 45)):
            x = rng.randint(0, max(0, ow - 1))
            draw.line([(x, 0), (x, oh)], fill=(244, 244, 241), width=1)
    elif paper_kind == "medical_rx":
        # Clean top border accent + outer clinical frame without slicing across multi-line header text
        draw.rectangle([(0, 0), (ow - 1, min(oh - 1, 8))], fill=(186, 216, 238))
        if ow >= 16 and oh >= 16:
            draw.rectangle([(5, 5), (ow - 6, oh - 6)], outline=(212, 228, 240), width=1)
    elif paper_kind == "waybill":
        if ow >= 16 and oh >= 16:
            draw.rectangle([(6, 6), (ow - 7, oh - 7)], outline=(195, 198, 204), width=2)
            for x in range(14, ow - 14, 16):
                draw.line([(x, 12), (min(ow - 14, x + 8), 12)], fill=(180, 184, 190), width=1)
    elif paper_kind == "dotted_form":
        step = rng.randint(38, 46)
        for y in range(step, oh, step):
            for x in range(22, max(23, ow - 22), 7):
                draw.line([(x, y), (min(ow - 22, x + 2), y)], fill=(192, 198, 210), width=1)
    elif paper_kind == "ledger":
        band_h = 38
        for idx_b, y in enumerate(range(54, max(54, oh - 8), band_h)):
            y1 = min(oh - 8, y + band_h - 1)
            if idx_b % 2 == 0 and y1 >= y and ow - 9 >= 8:
                draw.rectangle([(8, y), (ow - 9, y1)], fill=(240, 248, 242))
            if ow - 9 >= 8:
                draw.line([(8, y), (ow - 9, y)], fill=(214, 228, 218), width=1)
    return overlay


def _augment_ocr_image(png_path, paper_kind, rng, out_jpg_path, is_handwriting=False):
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

    img = Image.open(png_path).convert("RGB")
    w, h = img.size
    bg_fill = (250, 248, 240) if paper_kind == "cream" else (252, 252, 250)
    has_paper_overlay = paper_kind in ("ruled", "grid", "thermal", "medical_rx", "waybill", "dotted_form", "ledger")

    # Subtle pen-pressure & ballpoint dry-streak ink variation for Thai handwriting before geometric warp
    if is_handwriting and rng.random() < 0.62:
        try:
            ink_mod = Image.effect_noise((max(12, w // 10), max(8, h // 8)), rng.uniform(8.5, 16.5))
            ink_mod = ink_mod.resize((w, h), resample=Image.Resampling.BICUBIC)
            ink_mod = ImageEnhance.Brightness(ink_mod).enhance(1.92).convert("RGB")
            img = ImageChops.lighter(img, ImageChops.subtract(ink_mod, Image.new("RGB", (w, h), (224, 224, 224))))
            if rng.random() < 0.35 and h >= 40:
                skip_layer = Image.new("RGB", (w, h), (0, 0, 0))
                sdraw = ImageDraw.Draw(skip_layer)
                for _ in range(rng.randint(1, 3)):
                    sy = rng.randint(10, h - 10)
                    sx0 = rng.randint(8, max(9, w - 40))
                    sdraw.line([(sx0, sy), (min(w - 4, sx0 + rng.randint(16, 48)), sy)], fill=(24, 24, 24), width=1)
                img = ImageChops.lighter(img, skip_layer)
        except Exception:
            pass

    if is_handwriting:
        # Warp human handwriting strokes FIRST so baselines naturally drift/hug relative to straight ruled/form lines
        if rng.random() < 0.90:
            img, _ = _apply_mesh_distortion(img, rng, is_handwriting=True, bg_fill=bg_fill)
        if has_paper_overlay:
            img = ImageChops.multiply(img, _build_paper_overlay(img.size, paper_kind, rng))
        # Optional subtle sheet/camera curl applied to both ink and paper together
        if rng.random() < 0.42:
            img, _ = _apply_mesh_distortion(img, rng, is_handwriting=False, bg_fill=bg_fill)
    else:
        if has_paper_overlay:
            img = ImageChops.multiply(img, _build_paper_overlay(img.size, paper_kind, rng))
        if rng.random() < 0.58:
            img, _ = _apply_mesh_distortion(img, rng, is_handwriting=False, bg_fill=bg_fill)

    angle = rng.uniform(-2.3, 2.3) if is_handwriting else rng.uniform(-1.6, 1.6)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_fill)

    # Occasional realistic paper fold/crease line on folded receipts, prescriptions, and forms
    if h >= 110 and w >= 180 and rng.random() < 0.28:
        crease_layer = Image.new("RGB", img.size, (255, 255, 255))
        cdraw = ImageDraw.Draw(crease_layer)
        cw_i, ch_i = img.size
        if rng.random() < 0.65:
            cy_f = rng.randint(int(ch_i * 0.28), int(ch_i * 0.72))
            jitter_y = rng.randint(-3, 3)
            cdraw.line([(0, cy_f), (cw_i, cy_f + jitter_y)], fill=(234, 233, 229), width=2)
            cdraw.line([(0, cy_f + 2), (cw_i, cy_f + jitter_y + 2)], fill=(247, 247, 245), width=1)
        else:
            cx_f = rng.randint(int(cw_i * 0.28), int(cw_i * 0.72))
            jitter_x = rng.randint(-3, 3)
            cdraw.line([(cx_f, 0), (cx_f + jitter_x, ch_i)], fill=(236, 235, 231), width=2)
        img = ImageChops.multiply(img, crease_layer)

    # Realistic directional mobile-camera lighting gradient + subtle paper grain
    if rng.random() < 0.65:
        gw, gh = img.size
        lo = rng.randint(228, 244)
        hi = rng.randint(249, 255)
        horiz = rng.random() < 0.55
        grad_small = Image.new("L", (16, 16))
        gpx = grad_small.load()
        flip = rng.random() < 0.5
        for gy in range(16):
            for gx in range(16):
                t = (gx / 15.0) if horiz else ((0.6 * gy + 0.4 * gx) / 15.0)
                if flip:
                    t = 1.0 - t
                gpx[gx, gy] = int(lo + (hi - lo) * max(0.0, min(1.0, t)))
        grad = grad_small.resize((gw, gh), resample=Image.Resampling.BILINEAR).convert("RGB")
        img = ImageChops.multiply(img, grad)

    if rng.random() < 0.45:
        try:
            gw, gh = img.size
            noise = Image.effect_noise((max(16, gw // 2), max(16, gh // 2)), rng.uniform(3.0, 7.0))
            noise = noise.resize((gw, gh), resample=Image.Resampling.BILINEAR)
            noise = ImageEnhance.Brightness(noise).enhance(1.88).convert("RGB")
            img = ImageChops.multiply(img, noise)
        except Exception:
            pass

    if rng.random() < 0.55:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.62)))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.16))
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.92, 1.05))

    qual = rng.randint(74, 94)
    img.save(out_jpg_path, format="JPEG", quality=qual, optimize=True)
    return img.size


def generate_synthetic_thai_ocr(staging_dir=None, count=300, seed=None):
    """Generate `count` CC0-licensed Thai Handwriting, Medical, Logistics, Financial, Form, Receipt & Table OCR images + Parquet + SFT."""
    if "PIL" not in sys.modules:
        try:
            import PIL  # noqa: F401
        except ImportError:
            cmd = [str(VENV_PY), str(Path(__file__).resolve()), "synth", "--staging-dir", str(staging_dir or DEFAULT_STAGING), "--count", str(count)]
            if seed is not None:
                cmd += ["--seed", str(seed)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise RuntimeError(r.stderr or r.stdout)
            return json.loads(r.stdout.strip().splitlines()[-1])

    from PIL import Image, ImageDraw, ImageFont

    staging = Path(staging_dir or os.environ.get("DATA_FACTORY_STAGING") or DEFAULT_STAGING).expanduser()
    fonts = ensure_ofl_fonts(staging)
    if not fonts:
        raise RuntimeError("No Thai fonts available for synthetic OCR generation")

    rng = random.Random(seed if seed is not None else (int(datetime.now(timezone.utc).timestamp() * 1000) ^ os.getpid()))
    now_utc = datetime.now(timezone.utc)
    batch_id = f"{now_utc.strftime('%Y%m%d-%H%M%S')}-{os.getpid() % 10000:04d}"
    synth_root = staging / "ocr_images" / "synthetic_thai_cc0"
    # Sweep any orphaned .raw_*.png temp files left by interrupted runs
    if (synth_root / "batches").exists():
        for stale_raw in (synth_root / "batches").glob("batch_*/images/.raw_*.png"):
            stale_raw.unlink(missing_ok=True)
    img_dir = synth_root / "batches" / f"batch_{batch_id}" / "images"
    pq_dir = synth_root / "parquet"
    img_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    thai_pool = _mine_clean_thai_sentences(staging)
    ct_bin = _ensure_coretext_binary()

    # Load existing (text_sha, font_family) pairs to avoid repeating identical synthetic slop across cycles
    seen_synth_keys = set()
    labels_path_existing = synth_root / "labels.jsonl"
    if labels_path_existing.exists():
        try:
            for ln in labels_path_existing.read_text(encoding="utf-8", errors="replace").splitlines()[-8000:]:
                if not ln.strip():
                    continue
                o = json.loads(ln)
                t_sha = hashlib.sha256(str(o.get("text") or "").encode("utf-8")).hexdigest()[:16]
                seen_synth_keys.add((t_sha, str(o.get("font_family") or "")))
        except Exception:
            pass

    specs = []
    render_jobs = []

    for i in range(int(count)):
        sample = None
        font_choice = None
        for _attempt in range(8):
            cand = _build_synthetic_sample(i, rng, thai_pool)
            preferred = [f for f in fonts if f["style"] == cand["preferred_style"]] or fonts
            fchoice = rng.choice(preferred)
            t_key = (hashlib.sha256(cand["text"].encode("utf-8")).hexdigest()[:16], fchoice["family"])
            if t_key not in seen_synth_keys:
                seen_synth_keys.add(t_key)
                sample, font_choice = cand, fchoice
                break
        if sample is None:
            continue

        is_hw = sample["doc_type"] in ("handwriting_line", "handwriting_form") or font_choice["style"] == "handwriting"
        if sample["doc_type"] == "handwriting_line":
            fsize = rng.uniform(25.5, 38.0)
        elif sample["doc_type"] in ("thai_financial_table", "thai_medical_slip"):
            fsize = rng.uniform(19.0, 24.5)
        else:
            fsize = rng.uniform(20.5, 27.5)

        ink_choices = [
            [0.06, 0.11, 0.32],  # blue ballpoint ink
            [0.09, 0.09, 0.12],  # black gel pen / print
            [0.15, 0.12, 0.38],  # fountain navy
            [0.18, 0.18, 0.21],  # faded charcoal thermal
            [0.08, 0.20, 0.28],  # dark teal rollerball
        ]
        bg_choices = {
            "cream": [0.985, 0.972, 0.935],
            "ruled": [0.99, 0.99, 0.98],
            "dotted_form": [0.992, 0.991, 0.984],
            "grid": [0.99, 0.995, 0.99],
            "thermal": [0.972, 0.972, 0.962],
            "medical_rx": [0.992, 0.996, 0.998],
            "waybill": [0.988, 0.988, 0.985],
            "ledger": [0.992, 0.995, 0.99],
            "white": [0.995, 0.995, 0.995],
        }
        fg = rng.choice(ink_choices)
        bg = bg_choices.get(sample["paper"], [0.99, 0.99, 0.99])
        kern_val = round(rng.uniform(-0.25, 0.85), 2) if is_hw else round(rng.uniform(-0.1, 0.3), 2)
        item_id = f"synth_th_{batch_id}_{i:05d}"
        raw_png = img_dir / f".raw_{item_id}.png"
        final_jpg = img_dir / f"{item_id}.jpg"
        specs.append((item_id, sample, font_choice, is_hw, raw_png, final_jpg))
        job_payload = {
            "out_path": str(raw_png),
            "font_path": font_choice["file"],
            "text": sample["text"],
            "font_size": round(fsize, 1),
            "fg": fg,
            "bg": bg,
            "line_spacing": round(rng.uniform(7.0, 14.0) if is_hw else rng.uniform(5.5, 10.5), 1),
            "kern": kern_val,
            "pad_x": rng.randint(26, 46),
            "pad_y": rng.randint(24, 40),
        }
        for opt_k in ("header_lines", "table_rows", "col_align", "footer_lines", "layout_decor", "barcode_seed"):
            if sample.get(opt_k) is not None:
                job_payload[opt_k] = sample[opt_k]
        render_jobs.append(job_payload)

    if ct_bin is not None:
        job_file = img_dir / ".jobs.json"
        job_file.write_text(json.dumps(render_jobs, ensure_ascii=False), encoding="utf-8")
        subprocess.run([str(ct_bin), str(job_file)], check=False, timeout=150)
        job_file.unlink(missing_ok=True)
    else:
        for job in render_jobs:
            fnt = ImageFont.truetype(job["font_path"], int(job["font_size"]))
            bg_rgb = tuple(int(c * 255) for c in job["bg"])
            fg_rgb = tuple(int(c * 255) for c in job["fg"])
            t_rows = job.get("table_rows")
            if t_rows:
                ncols = max(len(r) for r in t_rows)
                col_w = [max(80, max(len(r[c]) if c < len(r) else 0 for r in t_rows) * int(job["font_size"] * 0.58) + 22) for c in range(ncols)]
                hdr_lns = job.get("header_lines") or []
                ftr_lns = job.get("footer_lines") or []
                row_h = int(job["font_size"] * 1.7)
                hdr_h = len(hdr_lns) * row_h + (12 if hdr_lns else 0)
                ftr_h = len(ftr_lns) * row_h + (12 if ftr_lns else 0)
                tw = sum(col_w)
                w = max(320, tw + job["pad_x"] * 2)
                h = max(120, hdr_h + len(t_rows) * row_h + ftr_h + job["pad_y"] * 2)
                im = Image.new("RGB", (w, h), bg_rgb)
                dr = ImageDraw.Draw(im)
                cy = job["pad_y"]
                for hl in hdr_lns:
                    dr.text((job["pad_x"], cy), hl, font=fnt, fill=fg_rgb)
                    cy += row_h
                if hdr_lns:
                    cy += 6
                t_top = cy
                for r_i, r in enumerate(t_rows):
                    if r_i == 0:
                        dr.rectangle([(job["pad_x"], cy), (job["pad_x"] + tw, cy + row_h)], fill=tuple(max(0, c - 14) for c in bg_rgb))
                    cx = job["pad_x"]
                    for c_i in range(ncols):
                        txt_c = r[c_i] if c_i < len(r) else ""
                        dr.text((cx + 8, cy + 4), txt_c, font=fnt, fill=fg_rgb)
                        cx += col_w[c_i]
                    dr.line([(job["pad_x"], cy), (job["pad_x"] + tw, cy)], fill=fg_rgb, width=1)
                    cy += row_h
                dr.line([(job["pad_x"], cy), (job["pad_x"] + tw, cy)], fill=fg_rgb, width=1)
                vx = job["pad_x"]
                for c_i in range(ncols + 1):
                    dr.line([(vx, t_top), (vx, cy)], fill=fg_rgb, width=1)
                    if c_i < ncols:
                        vx += col_w[c_i]
                cy += 8
                for fl in ftr_lns:
                    dr.text((job["pad_x"], cy), fl, font=fnt, fill=fg_rgb)
                    cy += row_h
                im.save(job["out_path"], format="PNG")
            else:
                lines = job["text"].splitlines() or [job["text"]]
                w = max(240, max(len(ln) for ln in lines) * int(job["font_size"] * 0.62) + job["pad_x"] * 2)
                h = max(72, len(lines) * int(job["font_size"] * 1.62) + job["pad_y"] * 2)
                im = Image.new("RGB", (w, h), bg_rgb)
                dr = ImageDraw.Draw(im)
                dr.multiline_text((job["pad_x"], job["pad_y"]), job["text"], font=fnt, fill=fg_rgb, spacing=int(job["line_spacing"]))
                im.save(job["out_path"], format="PNG")

    renderer_used = "coretext" if ct_bin is not None else "pillow"
    labels_records = []
    sft_records = []
    by_doc_type = {}
    pq_rows = {"id": [], "image_bytes": [], "text": [], "markdown": [], "doc_type": [], "font_family": [], "width": [], "height": [], "sha256": [], "license": []}

    for item_id, sample, font_choice, is_hw, raw_png, final_jpg in specs:
        if not raw_png.exists():
            continue
        try:
            w, h = _augment_ocr_image(raw_png, sample["paper"], rng, final_jpg, is_handwriting=is_hw)
        finally:
            raw_png.unlink(missing_ok=True)
        if not final_jpg.exists():
            continue
        img_bytes = final_jpg.read_bytes()
        sha = hashlib.sha256(img_bytes).hexdigest()
        rel_img = final_jpg.relative_to(staging).as_posix()
        dt = sample["doc_type"]
        by_doc_type[dt] = by_doc_type.get(dt, 0) + 1

        rec = {
            "id": item_id,
            "category": "thai_ocr",
            "doc_type": dt,
            "renderer": renderer_used,
            "image_path": rel_img,
            "width": w,
            "height": h,
            "sha256": sha,
            "font_family": font_choice["family"],
            "license": "cc0-1.0",
            "license_bucket": "free_commercial",
            "text": sample["text"],
            "markdown": sample["markdown"],
            "structured": sample["structured"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        labels_records.append(rec)

        sft_records.append({
            "id": f"ocr-vlm:{item_id}",
            "category": "thai_ocr",
            "source": "synthetic-thai-ocr-forge",
            "doc_type": dt,
            "renderer": renderer_used,
            "license": "cc0-1.0",
            "image_path": rel_img,
            "image_sha256": sha,
            "messages": [
                {"role": "user", "content": f"<image:{rel_img}>\nถอดข้อความภาษาไทยและโครงสร้างเอกสารจากภาพนี้เป็น Markdown ที่ถูกต้องครบถ้วน"},
                {"role": "assistant", "content": sample["markdown"]},
            ],
        })

        pq_rows["id"].append(item_id)
        pq_rows["image_bytes"].append(img_bytes)
        pq_rows["text"].append(sample["text"])
        pq_rows["markdown"].append(sample["markdown"])
        pq_rows["doc_type"].append(dt)
        pq_rows["font_family"].append(font_choice["family"])
        pq_rows["width"].append(w)
        pq_rows["height"].append(h)
        pq_rows["sha256"].append(sha)
        pq_rows["license"].append("cc0-1.0")

    labels_path = synth_root / "labels.jsonl"
    with open(labels_path, "a", encoding="utf-8") as f:
        for r in labels_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sft_path = staging / "finetune" / "thai_ocr" / "ocr_vlm_sft.jsonl"
    sft_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sft_path, "a", encoding="utf-8") as f:
        for r in sft_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pq_written = None
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        if pq_rows["id"]:
            table = pa.table(pq_rows)
            pq_file = pq_dir / f"synth_{batch_id}.parquet"
            pq.write_table(table, pq_file, compression="zstd")
            pq_written = str(pq_file)
    except Exception:
        pass

    return {
        "batch_id": batch_id,
        "generated_images": len(labels_records),
        "by_doc_type": by_doc_type,
        "images_dir": str(img_dir),
        "parquet_shard": pq_written,
        "labels_jsonl": str(labels_path),
        "vlm_sft_jsonl": str(sft_path),
    }


def _extract_parquet_ocr_text(row):
    """Extract OCR ground-truth text from a parquet row, preferring explicit ground-truth/answer over VQA prompts."""
    rm_obj = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    ei_obj = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
    ans_val = row.get("answer")
    has_nonempty_ans = ans_val is not None and (not isinstance(ans_val, str) or bool(ans_val.strip()))
    has_qa_pair = bool(row.get("question") or row.get("query") or row.get("prompt") or row.get("text")) and has_nonempty_ans
    txt_val = (
        row.get("transcription")
        or row.get("ground_truth_text")
        or row.get("ground_truth")
        or row.get("markdown")
        or row.get("ocr_text")
    )
    if (txt_val is None or (isinstance(txt_val, str) and not txt_val.strip())) and has_qa_pair:
        txt_val = ans_val
    if txt_val is None or (isinstance(txt_val, str) and not txt_val.strip()):
        txt_val = (
            row.get("text")
            or row.get("embedded_text_preview")
            or row.get("content")
            or row.get("label")
            or (ans_val if has_nonempty_ans else None)
            or rm_obj.get("ground_truth")
            or ei_obj.get("answer")
            or ""
        )
    if isinstance(txt_val, (dict, list)):
        return json.dumps(txt_val, ensure_ascii=False)
    return str(txt_val).strip()


def _extract_parquet_image_bytes(val):
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    if isinstance(val, dict):
        b = val.get("bytes")
        if isinstance(b, (bytes, bytearray)):
            return bytes(b)
    if isinstance(val, list):
        for item in val:
            b = _extract_parquet_image_bytes(item)
            if b:
                return b
    return None


def _verify_ocr_dataset_meta(ds, spec_bucket, spec_license, meta):
    """Verify live Hugging Face metadata against declared OCR license bucket (DF-06 gate)."""
    gated = bool((meta or {}).get("gated"))
    tags = (meta or {}).get("tags") or []
    lic_tags = [t.split("license:", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")]
    if gated:
        return False, "to_buy_or_restricted", "Gated Hugging Face dataset"
    if cf is not None:
        live_bucket, reason = cf.classify_license(
            lic_tags if lic_tags else spec_license,
            gated=gated,
            canonical_id=f"hf-dataset:{ds}",
        )
        if live_bucket == "to_buy_or_restricted":
            return False, live_bucket, reason
        if spec_bucket == "free_commercial" and live_bucket != "free_commercial":
            return False, live_bucket, f"bucket downgrade blocked: expected free_commercial, got {live_bucket} ({reason})"
        return True, live_bucket, reason
    return True, spec_bucket, "ok"


_THAI_ID_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?<!\d\.)[1-8](?:\d{12}|-\d{4}-\d{5}-\d{2}-\d| \d{4} \d{5} \d{2} \d)(?![A-Za-z0-9])(?!\.\d)"
)
_OCR_TS_KEY_PREFIX_RE = re.compile(
    r"[\"']?(?:created_?at|updated_?at|deleted_?at|started_?at|ended_?at|modified_?at|expires_?at|last_?seen"
    r"|timestamp|time|ts|date|epoch(?:_ms)?|ms|millis)[\"']?\s*[:=]\s*[\"']?$",
    re.I,
)
_THAI_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?<!\d\.)(?:\+66[- ]?[689]\d[- ]?\d{3}[- ]?\d{4}|0[689]\d[- ]?\d{3}[- ]?\d{4})(?![A-Za-z0-9])(?!\.\d)"
)
_CORRUPTED_THAI_COMBINING_RE = re.compile(r"([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])\1+")
_CONFLICTING_THAI_SLOT_MARKS_RE = re.compile(
    r"(?:([\u0e48-\u0e4b])(?!\1)[\u0e48-\u0e4b]"
    r"|([\u0e31\u0e34-\u0e37])(?!\2)[\u0e31\u0e34-\u0e37]"
    r"|([\u0e38\u0e39\u0e3a])(?!\3)[\u0e38\u0e39\u0e3a])"
)
_OCR_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_TIS620_MOJIBAKE_RE = re.compile(
    r"(?:[\u00a1-\u00ff\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc"
    r"\u2013\u2014\u2018-\u201e\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]){3,}"
)
_THAI_PDF_CMAP_RE = re.compile(r"(?:[\u0e00-\u0e7f][\u00c0-\u024f]|[\u00c0-\u024f][\u0e00-\u0e7f])")
_THAI_PDF_PUA_RE = re.compile(r"[\uf700-\uf71f\ufffe\uffff]")
_THAI_PDF_DOUBLED_RE = re.compile(r"([\u0e01-\u0e2e][\u0e31\u0e34-\u0e3a\u0e47-\u0e4e]+).{0,2}\1")
_OCR_ASCII_GIBBERISH_RE = re.compile(r"[a-z]+[A-Z][a-z]+|[a-zA-Z]+[{}\[\]|~^:;]+[a-zA-Z]+|[bcdfghjklmnpqrstvwxz]{5,}")
_THAI_GAMBLING_SPAM_RE = re.compile(
    r"(?:สล็อต|บาคาร่า|เครดิตฟรี|เว็บพนัน|แทงบอล|คาสิโน|ยิงปลา|ฝากถอนไม่มีขั้นต่ำ|พนันออนไลน์|โบนัสต้อนรับ|แจกเพชรฟรี"
    r"|onlyfans|เปิดวาร์ป|ไฟหน้าใหญ่|คลิปหลุด|หนังโป๊|เว็บดูหนังออนไลน์|ดูหนังออนไลน์ฟรี|แทงหวย|หวยออนไลน์|ปั่นสล็อต"
    r"|เลขเด็ดงวดนี้|หวยของเธอ|สาวหุ่นแซ่บ|เพจดังแฉ!สาว)",
    re.I,
)
_REPEATED_CHAR_FILLER_RE = re.compile(r"(.)\1{9,}")
_REPEATED_ALNUM_THAI_FILLER_RE = re.compile(r"([A-Za-z\u0e00-\u0e7f])\1{9,}|([1-9])\2{11,}")
_THAI_PDF_BROKEN_SARA_AM_RE = re.compile(r"[\u0e01-\u0e2e] \u0e32")
_THAI_PDF_BROKEN_SARA_AM_STEM_RE = re.compile(
    r"(?:ก|ส|ท|น|จ|อ|ต|ด|บ|ร|ค|ข|ผ|ป|ล)[ \t]+\u0e32(?:หนด|หรับ|งาน|เสนอ|นวน|นาจ|แหน่ง|เนิน|รุง|คัญ|รวจ|สั่ง|เร็จ|ดับ|ลอง)"
)
_THAI_PDF_DROPPED_NIKHAHIT_RE = re.compile(
    r"(?:ตาแหน่ง|สานักงาน|ดาเนิน|สาหรับ|จานวน|กาหนด|สาเร็จ|สาคัญ|สารวจ|อานาจ|อานวยการ|บารุง|คาสั่ง|คานวณ)"
)
_OCR_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?(?:</table>|$)", re.I | re.S)
_THAI_DECOMPOSED_SARA_AM_RE = re.compile(r"\u0e4d([\u0e48-\u0e4b]?)[ \t]*\u0e32")
_THAI_PDF_BROKEN_SPACE_AM_RE = re.compile(r"([\u0e01-\u0e2e])[ \t]+\u0e33")
_THAI_PDF_BROKEN_COMBINING_SPACE_RE = re.compile(r"([\u0e01-\u0e2e\u0e31\u0e34-\u0e3a])[ \t]+([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])")
_THAI_SINGLE_BROKEN_AA_RE = re.compile(r"(?<!สระ)([\u0e01-\u0e2e\u0e48-\u0e4b])[ \t]+(\u0e32)")
_THAI_OCR_PROMPT_ECHO_RE = re.compile(
    r"แบ่งความยาวและความสูงของรูปภาพออกเป็น\s*\d+\s*ส่วน\s*แล้วช่วยดึงข้อความที่อยู่ในพิกัด"
    r"|ดึงข้อความ(?:ทั้งหมด)?ในภาพ\s*(?:ทั้งหมด)?\s*แสดงออกมาเป็นข้อความ"
    r"|กรุณาดึงข้อมูลตารางในรูปภาพนี้"
    r"|แปลงข้อมูลสำคัญ(?:จาก|ใน)แผนภูมิเป็นโครงสร้าง\s*Dict\s*ในภาษา\s*Python"
)
_THAI_PDF_SARA_AM_CORRUPT_WORDS_RE = re.compile(
    r"(?:ภำษำ|เอกสำร|กรุณำ|ประกำศ|กฎหมำย|รำยกำร|รำยละเอียด|หมำยเหตุ|มำตรำ|มำตรฐำน"
    r"|ทำงกำร|รำชกำร|รำคำ|อำคำร|วิชำกำร|ประชำชน|อย่ำง|เท่ำนั้น|สำมำรถ|ตำรำง"
    r"|พยำบำล|มหำวิทยำลัย|เจ้ำหน้ำที่|สำนักงำน|ธนำคำร|บริกำร|กำรศึกษำ|ควำม"
    r"|มำตรกำร|พยำยำม|กล่ำว|รำยงำน|ภำยใต้|ภำยใน|ประมำณ|สภำพ|สถำนที่"
    r"|โรงงำน|พนักงำน|โครงกำร|ธรรมชำติ|บริหำร|แห่งชำติ|ตำนำน)"
)
_OCR_UNDERSCORE_RULE_STUB_RE = re.compile(r"_{20,}")
_OCR_SAFE_HTML_ENTITY_RE = re.compile(
    r"&(?:nbsp|amp|quot|apos|#0?39|#x27|#160|#8203|#8211|#8212|#8216|#8217|#8220|#8221|#8230);",
    re.I,
)
_OVERLONG_MD_HEADING_RE = re.compile(r"^#{7,}(\s+)", re.M)
_EXCESS_INLINE_SPACES_RE = re.compile(r" {4,}")
_OCR_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]+")
_OCR_HTML_COMMENT_RE = re.compile(r"<!--\s*(?:image|figure|page[-_ ]?break)\s*-->", re.I)
_OCR_INLINE_HTML_TAG_RE = re.compile(r"</?(?:u|font|span)\b[^>]*>", re.I)
_OCR_INLINE_REPEAT_RE = re.compile(r"([^\n|]{28,240}?)[ \t]+\1")
_ORPHAN_THAI_COMBINING_RE = re.compile(r"(?:^|[\s#*|`(\[\"~>-])[\u0e31\u0e33\u0e34-\u0e3a\u0e47-\u0e4e]")


def _format_nvidia_parse_blocks_to_markdown(obj):
    """Convert NVIDIA OCR-Synthetic-Multilingual-v2 JSON (block_classes + block_text + table_latex) into clean Markdown."""
    if not isinstance(obj, dict):
        return ""
    texts = obj.get("block_text") or []
    classes = obj.get("block_classes") or []
    tables = obj.get("table_latex") or []
    if not isinstance(texts, list) or not texts:
        return ""
    blocks = []
    for idx, raw_t in enumerate(texts):
        t = str(raw_t or "").strip()
        cls_name = str(classes[idx] if idx < len(classes) else "Text").strip()
        if not t and idx < len(tables) and tables[idx]:
            t = str(tables[idx]).strip()
        if not t:
            continue
        if _THAI_GAMBLING_SPAM_RE.search(t) or _REPEATED_CHAR_FILLER_RE.search(t) or _ORPHAN_THAI_COMBINING_RE.search(t):
            return ""
        t = _sanitize_ocr_text(t).strip()
        if not t or _ORPHAN_THAI_COMBINING_RE.search(t):
            return ""
        if cls_name == "Title" and not t.startswith("#"):
            blocks.append(f"# {t}")
        elif cls_name == "Section-header" and not t.startswith("#"):
            blocks.append(f"## {t}")
        else:
            blocks.append(t)
    joined = "\n\n".join(blocks).strip()
    if not joined:
        return ""
    if _THAI_GAMBLING_SPAM_RE.search(joined) or _REPEATED_CHAR_FILLER_RE.search(joined) or _ORPHAN_THAI_COMBINING_RE.search(joined):
        return ""
    return joined


def _format_datacluster_annotations_to_text(meta_row):
    """Extract sorted top-to-bottom Thai transcriptions from DataCluster Labs annotation JSONs."""
    anns = meta_row.get("annotations")
    if not isinstance(anns, list) or not anns:
        return ""
    ordered = []
    for i, a in enumerate(anns):
        if not isinstance(a, dict):
            continue
        tr = str(a.get("transcription") or a.get("text") or "").strip()
        if not tr:
            continue
        y_key, x_key = float(i), 0.0
        poly = a.get("polygon")
        if isinstance(poly, list) and poly and isinstance(poly[0], (list, tuple)) and len(poly[0]) >= 2:
            try:
                y_key = min(float(pt[1]) for pt in poly if isinstance(pt, (list, tuple)) and len(pt) >= 2)
                x_key = min(float(pt[0]) for pt in poly if isinstance(pt, (list, tuple)) and len(pt) >= 2)
            except Exception:
                pass
        ordered.append((y_key, x_key, i, tr))
    ordered.sort(key=lambda t: (round(t[0] / 12.0), t[1], t[2]))
    lines = [_sanitize_ocr_text(t[3]).strip() for t in ordered]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def _redact_ocr_thai_ids(txt_str):
    if not txt_str:
        return ""
    def _repl(m):
        val = m.group(0)
        if "-" not in val and " " not in val:
            prefix = txt_str[max(0, m.start() - 40):m.start()]
            if _OCR_TS_KEY_PREFIX_RE.search(prefix):
                return val
        return "[TH_ID_REDACTED]"
    return _THAI_ID_RE.sub(_repl, txt_str)


def _sanitize_ocr_text(txt_str):
    txt_str = txt_str or ""
    if "\ufffd" in txt_str or _OCR_CONTROL_CHAR_RE.search(txt_str):
        return ""
    if _CONFLICTING_THAI_SLOT_MARKS_RE.search(txt_str):
        return ""
    if len(_CORRUPTED_THAI_COMBINING_RE.findall(txt_str)) >= 3:
        return ""
    txt_str = _CORRUPTED_THAI_COMBINING_RE.sub(r"\1", txt_str)
    if len(_TIS620_MOJIBAKE_RE.findall(txt_str)) >= 2:
        return ""
    if _THAI_PDF_CMAP_RE.search(txt_str) or _THAI_PDF_PUA_RE.search(txt_str):
        return ""
    if len(_THAI_PDF_DOUBLED_RE.findall(txt_str)) >= 4:
        return ""
    broken_sara_am = _THAI_PDF_BROKEN_SARA_AM_RE.findall(txt_str)
    if (
        len(broken_sara_am) >= 2
        or (len(broken_sara_am) == 1 and len(txt_str.strip()) < 120)
        or _THAI_PDF_BROKEN_SARA_AM_STEM_RE.search(txt_str)
    ):
        return ""
    dropped_nikhahit = _THAI_PDF_DROPPED_NIKHAHIT_RE.findall(txt_str)
    if len(dropped_nikhahit) >= 2 or (len(dropped_nikhahit) == 1 and len(txt_str.strip()) < 320):
        return ""
    if _THAI_OCR_PROMPT_ECHO_RE.search(txt_str):
        return ""
    _sara_am_corrupt = _THAI_PDF_SARA_AM_CORRUPT_WORDS_RE.findall(txt_str)
    if len(_sara_am_corrupt) >= 2:
        return ""
    if len(_sara_am_corrupt) == 1:
        _cnt_am = txt_str.count("\u0e33")
        _cnt_aa = txt_str.count("\u0e32")
        if _cnt_am >= 6 and (_cnt_am / float(max(1, _cnt_aa + _cnt_am))) >= 0.70:
            return ""
    if _OCR_UNDERSCORE_RULE_STUB_RE.search(txt_str) and len(re.findall(r"[\u0e00-\u0e7f]", txt_str)) < 10:
        return ""
    txt_str = _THAI_DECOMPOSED_SARA_AM_RE.sub("\\1\u0e33", txt_str)
    if _THAI_GAMBLING_SPAM_RE.search(txt_str) or _REPEATED_ALNUM_THAI_FILLER_RE.search(txt_str):
        return ""
    if len(txt_str) >= 40 and not re.search(r"[\u0e00-\u0e7f]", txt_str) and len(_OCR_ASCII_GIBBERISH_RE.findall(txt_str)) >= 6:
        return ""
    if cf is not None:
        txt_str = cf.redact(txt_str)
        if (
            cf.DISTILLATION_TAINT_RE.search(txt_str)
            or cf.CARD_CONTRADICTION_RE.search(txt_str)
            or cf.SFT_UNSAFE_CARD_RE.search(txt_str)
            or cf.SYNTHETIC_STUB_SLOP_RE.search(txt_str)
        ):
            return ""
    txt_str = _redact_ocr_thai_ids(txt_str)
    txt_str = _THAI_PHONE_RE.sub("[PHONE_REDACTED]", txt_str)
    txt_str = _OCR_ZERO_WIDTH_RE.sub("", txt_str)
    txt_str = _OCR_HTML_COMMENT_RE.sub("", txt_str)
    if "<table" in txt_str.lower():
        txt_str = _OCR_HTML_TABLE_RE.sub(lambda m: "\n" + _html_table_to_markdown(m.group(0)) + "\n", txt_str)
    txt_str = _OCR_INLINE_HTML_TAG_RE.sub("", txt_str)
    txt_str = _OCR_SAFE_HTML_ENTITY_RE.sub(lambda m: html.unescape(m.group(0)).replace("\u00a0", " "), txt_str)
    txt_str = _OCR_ZERO_WIDTH_RE.sub("", txt_str)
    txt_str = _THAI_PDF_BROKEN_SPACE_AM_RE.sub("\\1\u0e33", txt_str)
    txt_str = _THAI_PDF_BROKEN_COMBINING_SPACE_RE.sub(r"\1\2", txt_str)
    txt_str = _THAI_SINGLE_BROKEN_AA_RE.sub(r"\1\2", txt_str)
    txt_str = _OVERLONG_MD_HEADING_RE.sub(r"######\1", txt_str)
    txt_str = _EXCESS_INLINE_SPACES_RE.sub("  ", txt_str)
    txt_str = _OCR_INLINE_REPEAT_RE.sub(r"\1", txt_str)
    txt_str = re.sub(r"\n{3,}", "\n\n", txt_str).strip()
    # Collapse exact consecutive duplicate OCR lines (>= 20 chars)
    if "\n" in txt_str:
        deduped_lines = []
        prev_norm = None
        for ln in txt_str.splitlines():
            ln_norm = ln.strip()
            if len(ln_norm) >= 20 and ln_norm == prev_norm:
                continue
            deduped_lines.append(ln)
            prev_norm = ln_norm if ln_norm else None
        txt_str = "\n".join(deduped_lines)
    return txt_str


def _sanitize_meta_row(meta_row):
    if isinstance(meta_row, str):
        return _sanitize_ocr_text(meta_row)
    if isinstance(meta_row, list):
        return [_sanitize_meta_row(x) for x in meta_row]
    if not isinstance(meta_row, dict):
        return meta_row
    return {k: _sanitize_meta_row(v) for k, v in meta_row.items()}


_LEGACY_FLOAT_REDACT_RE = re.compile(r"(\d+)\.\[(?:TH_ID_REDACTED|PHONE_REDACTED)\]")


def _html_table_to_markdown(html_str):
    """Convert simple HTML <table> blocks (e.g., MDPBench table detections) to clean Markdown tables."""
    if not html_str or "<tr" not in html_str.lower():
        return re.sub(r"<[^>]+>", " ", html_str or "").strip()
    rows = []
    for tr_m in re.finditer(r"<tr\b[^>]*>(.*?)</tr>", html_str, flags=re.I | re.S):
        cells = []
        for cell_m in re.finditer(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", tr_m.group(1), flags=re.I | re.S):
            raw_c = re.sub(r"<br\s*/?>", " ", cell_m.group(1), flags=re.I)
            clean_c = html.unescape(re.sub(r"<[^>]+>", "", raw_c)).replace("\u00a0", " ")
            clean_c = re.sub(r"\s+", " ", clean_c).strip().replace("|", "\\|")
            cells.append(clean_c)
        if any(cells):
            rows.append(cells)
    if not rows:
        return re.sub(r"<[^>]+>", " ", html_str).strip()
    max_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    out = [
        "| " + " | ".join(norm_rows[0]) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in norm_rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _format_mdpbench_layout_to_markdown(entry):
    """Convert an MDPBench page annotation dict (layout_dets + page_info) into ordered Markdown ground truth."""
    if not isinstance(entry, dict):
        return ""
    dets = entry.get("layout_dets") or []
    if not isinstance(dets, list) or not dets:
        return ""

    def _order_key(item):
        ord_v = item.get("order")
        if isinstance(ord_v, (int, float)):
            return (0, float(ord_v), int(item.get("anno_id") or 0))
        if isinstance(ord_v, str) and ord_v.isdigit():
            return (0, float(ord_v), int(item.get("anno_id") or 0))
        return (1, 0.0, int(item.get("anno_id") or 0))

    blocks = []
    for det in sorted([d for d in dets if isinstance(d, dict)], key=_order_key):
        cat_t = str(det.get("category_type") or "").strip().lower()
        if cat_t in ("abandon", "figure", "page_footnote", "page_number"):
            continue
        if cat_t == "table":
            html_t = str(det.get("html") or "").strip()
            txt_t = _html_table_to_markdown(html_t) if html_t else str(det.get("text") or det.get("latex") or "").strip()
        else:
            txt_t = str(det.get("text") or det.get("latex") or "").strip()
        txt_t = _sanitize_ocr_text(txt_t).strip()
        if not txt_t:
            continue
        if cat_t == "title":
            blocks.append(f"## {txt_t}")
        else:
            blocks.append(txt_t)
    return "\n\n".join(blocks).strip()


def _format_meta_row_to_markdown(meta_row):
    """Format CSV/JSON structured ground truth into clean Thai OCR text/Markdown for VLM SFT."""
    if not isinstance(meta_row, dict) or not meta_row:
        return ""
    # Unpack JSON-serialized ground_truth payloads (e.g. DuckerMaster/Thai-Synth-Receipts metadata.jsonl)
    gt_nested = meta_row.get("ground_truth")
    if isinstance(gt_nested, str) and gt_nested.strip().startswith("{"):
        repaired_gt_str = _LEGACY_FLOAT_REDACT_RE.sub(r"\1.0", gt_nested)
        try:
            parsed_gt = json.loads(repaired_gt_str)
            if isinstance(parsed_gt, dict) and parsed_gt:
                merged = dict(meta_row)
                merged.pop("ground_truth", None)
                merged.update(parsed_gt)
                return _format_meta_row_to_markdown(merged)
        except Exception:
            return ""
    elif isinstance(gt_nested, dict) and gt_nested:
        merged = dict(meta_row)
        merged.pop("ground_truth", None)
        merged.update(gt_nested)
        return _format_meta_row_to_markdown(merged)

    for k in ("text", "transcription", "ground_truth_text", "ground_truth", "ocr_text", "markdown", "label"):
        v = meta_row.get(k)
        if isinstance(v, str) and v.strip() and not v.lstrip().startswith("{"):
            return _sanitize_ocr_text(v.strip())

    # DataCluster Labs polygon/line OCR annotation JSON schema
    if isinstance(meta_row.get("annotations"), list) and meta_row["annotations"]:
        dc_txt = _format_datacluster_annotations_to_text(meta_row)
        if dc_txt:
            return dc_txt

    # Synthetic Thai ID Card CSV schema (Float16-cloud/ThaiIDCardSynt — zero real PII)
    if meta_row.get("first_name_th") or meta_row.get("birth_date_th"):
        parts = ["## บัตรประจำตัวประชาชน (Synthetic Thai National ID Card)"]
        if meta_row.get("first_name_th"):
            parts.append(f"- **ชื่อตัวและชื่อสกุล**: {str(meta_row['first_name_th']).strip()}")
        en_name = " ".join(str(meta_row.get(k) or "").strip() for k in ("first_name_en", "last_name_en") if meta_row.get(k)).strip()
        if en_name:
            parts.append(f"- **Name**: {en_name}")
        if meta_row.get("birth_date_th"):
            dob_line = f"- **เกิดวันที่**: {str(meta_row['birth_date_th']).strip()}"
            if meta_row.get("birth_date_en"):
                dob_line += f" ({str(meta_row['birth_date_en']).strip()})"
            parts.append(dob_line)
        if meta_row.get("religion"):
            parts.append(f"- **ศาสนา**: {str(meta_row['religion']).strip()}")
        addr_bits = []
        if meta_row.get("first_address_th"):
            addr_bits.append(str(meta_row["first_address_th"]).strip())
        if meta_row.get("second_address_th"):
            addr_bits.append(f"หมู่ที่ {str(meta_row['second_address_th']).strip()}")
        for ak in ("third_address_th", "forth_address_th", "fourth_address_th"):
            if meta_row.get(ak):
                addr_bits.append(str(meta_row[ak]).strip())
        if addr_bits:
            parts.append(f"- **ที่อยู่**: {' '.join(addr_bits)}")
        return _sanitize_ocr_text("\n".join(parts).strip())

    merchant = str(meta_row.get("merchant_name") or "").strip()
    items = meta_row.get("items")
    if merchant or isinstance(items, list):
        # Skip intentionally crossed-out/corrupted error receipts in SFT if marked as error split
        fn_hint = str(meta_row.get("file_name") or meta_row.get("image") or meta_row.get("sample_id") or "").lower()
        if fn_hint.startswith("error/") or "/error/" in fn_hint or "__error__" in fn_hint or "_error." in fn_hint or fn_hint.endswith("_error"):
            return ""
        ocr_boxes = meta_row.get("ocr_boxes")
        vis_labels = {
            str(b.get("label") or "")
            for b in (ocr_boxes if isinstance(ocr_boxes, list) else [])
            if isinstance(b, dict)
        }
        has_box_gate = bool(vis_labels)
        parts = []
        if merchant:
            parts.append(f"## {merchant}")
        if meta_row.get("merchant_address") and (not has_box_gate or "merchant_address" in vis_labels):
            parts.append(f"- ที่อยู่: {str(meta_row['merchant_address']).strip()}")
        if meta_row.get("merchant_tax_id") and (not has_box_gate or "merchant_tax_id" in vis_labels or "merchant_tax" in vis_labels):
            parts.append(f"- เลขผู้เสียภาษี: `{meta_row['merchant_tax_id']}`")
        doc_num = (
            meta_row.get("invoice_number")
            or meta_row.get("receipt_number")
            or meta_row.get("quotation_number")
            or meta_row.get("doc_number")
        )
        if doc_num and (not has_box_gate or "invoice_number" in vis_labels or "doc_number" in vis_labels):
            parts.append(f"- เลขที่เอกสาร: `{doc_num}`")
        if meta_row.get("date") and (not has_box_gate or "date" in vis_labels or "datetime" in vis_labels):
            dt_val = str(meta_row["date"]).strip()
            if meta_row.get("time") and "datetime" in vis_labels:
                dt_val = f"{dt_val} {str(meta_row['time']).strip()}"
            parts.append(f"- วันที่: `{dt_val}`")
        if meta_row.get("customer_name") and (not has_box_gate or "customer_name" in vis_labels):
            parts.append(f"- ลูกค้า: {meta_row['customer_name']}")
        if isinstance(items, list) and items:
            parts.append("\n| รายการ | จำนวน | ราคาต่อหน่วย | รวม |")
            parts.append("|---|---:|---:|---:|")
            for it in items[:25]:
                if isinstance(it, dict):
                    nm = it.get("name") or it.get("description") or ""
                    qt = it.get("qty") or it.get("quantity") or 1
                    up = it.get("unit_price") or it.get("price") or ""
                    tot = it.get("total") or it.get("amount") or ""
                    parts.append(f"| {nm} | {qt} | {up} | {tot} |")
        for tot_k in ("grand_total", "total", "net_total", "total_amount"):
            if meta_row.get(tot_k) is not None:
                parts.append(f"\n**ยอดสุทธิ: {meta_row[tot_k]} บาท**")
                break
        return _sanitize_ocr_text("\n".join(parts).strip())
    return ""


_GT_METADATA_ONLY_KEYS = {"file_name", "image", "image_path", "split", "id", "language", "lang"}


def _has_nonempty_ground_truth(gt):
    """Return True only when an OCR ground_truth payload carries non-empty annotation content beyond file_name metadata."""
    if gt is None:
        return False
    if isinstance(gt, str):
        return bool(gt.strip())
    if isinstance(gt, list):
        return any(_has_nonempty_ground_truth(item) for item in gt)
    if isinstance(gt, dict):
        for k, v in gt.items():
            if str(k) in _GT_METADATA_ONLY_KEYS:
                continue
            if isinstance(v, (str, list, dict)):
                if _has_nonempty_ground_truth(v):
                    return True
            elif v is not None and v != "":
                return True
        return False
    return True


def _load_tier_seen_image_shas(tier_root, exclude_labels_file=None):
    """Load image_sha256 values across all sibling datasets in the same OCR license tier for cross-dataset dedup."""
    seen = set()
    if not tier_root.exists():
        return seen
    excl = exclude_labels_file.resolve() if exclude_labels_file else None
    for lf in sorted(tier_root.glob("*/labels.jsonl")):
        if excl is not None and lf.resolve() == excl:
            continue
        seen.update(_load_seen_image_shas(lf))
    return seen


def _load_seen_image_shas(labels_file):
    seen = set()
    if labels_file.exists():
        try:
            with open(labels_file, "r", encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    try:
                        s = json.loads(ln).get("image_sha256")
                    except Exception:
                        continue
                    if s:
                        seen.add(s)
        except Exception:
            pass
    return seen


def _load_seen_label_ids(labels_file):
    seen = set()
    if labels_file.exists():
        try:
            with open(labels_file, "r", encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    try:
                        rid = json.loads(ln).get("id")
                    except Exception:
                        continue
                    if rid:
                        seen.add(rid)
        except Exception:
            pass
    return seen


def _append_dedup_jsonl_locked(path, records, id_key="id", sha_key="image_sha256"):
    """Atomically deduplicate against on-disk IDs/image SHAs under flock before appending, preventing concurrent-worker duplicates."""
    if not records:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f".{path.name}.lock"
    lock_fh = open(lock_path, "w")
    try:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        disk_ids = _load_seen_label_ids(path) if id_key else set()
        disk_shas = _load_seen_image_shas(path) if sha_key else set()
        fresh = []
        for r in records:
            rid = r.get(id_key) if id_key else None
            sha = r.get(sha_key) if sha_key else None
            if (rid and rid in disk_ids) or (sha and sha in disk_shas):
                continue
            if rid:
                disk_ids.add(rid)
            if sha:
                disk_shas.add(sha)
            fresh.append(r)
        if fresh:
            with open(path, "a", encoding="utf-8") as wf:
                for r in fresh:
                    wf.write(json.dumps(r, ensure_ascii=False) + "\n")
        return len(fresh)
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def repair_ocr_labels(staging_dir=None):
    """Deduplicate ocr_images/*/*/labels.jsonl by id/image_sha256 and prune empty, corrupted-CMap, or legacy non-Thai rows."""
    staging = Path(staging_dir or os.environ.get("DATA_FACTORY_STAGING") or DEFAULT_STAGING).expanduser()
    ocr_root = staging / "ocr_images"
    if not ocr_root.exists():
        return {"files_cleaned": 0, "dups_removed": 0, "corrupt_or_empty_removed": 0}
    thai_only_slugs = {d["dataset"].replace("/", "__") for d in REAL_THAI_OCR_DATASETS if d.get("thai_only")}
    files_cleaned = 0
    dups_removed = 0
    corrupt_removed = 0
    for lf in sorted(ocr_root.glob("*/*/labels.jsonl")):
        is_thai_only_ds = lf.parent.name in thai_only_slugs
        kept = []
        seen_ids = set()
        seen_shas = set()
        changed = False
        try:
            with open(lf, "r", encoding="utf-8", errors="replace") as rf:
                for ln in rf:
                    s = ln.strip()
                    if not s:
                        changed = True
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        corrupt_removed += 1
                        changed = True
                        continue
                    rid = obj.get("id") or ""
                    sha = obj.get("image_sha256") or ""
                    rid_lo = str(rid).lower()
                    im_lo = str(obj.get("image_path") or "").lower()
                    if "/error/" in rid_lo or "_error." in rid_lo or "__error__" in im_lo or "_error." in im_lo:
                        for _im_k in ("sample_image", "image_path"):
                            _im_rel = obj.get(_im_k)
                            if _im_rel:
                                (staging / _im_rel).unlink(missing_ok=True)
                        corrupt_removed += 1
                        changed = True
                        continue
                    if (rid and rid in seen_ids) or (sha and sha in seen_shas):
                        dups_removed += 1
                        changed = True
                        continue
                    if "text" in obj:
                        txt = str(obj.get("text") or "").strip()
                        san = _sanitize_ocr_text(txt)
                        if len(san.strip()) < 2 or (lf.parent.name == "nvidia__OCR-Synthetic-Multilingual-v2" and _ORPHAN_THAI_COMBINING_RE.search(san)):
                            for _im_k in ("sample_image", "image_path"):
                                _im_rel = obj.get(_im_k)
                                if _im_rel:
                                    (staging / _im_rel).unlink(missing_ok=True)
                            corrupt_removed += 1
                            changed = True
                            continue
                        if is_thai_only_ds:
                            _th_cnt = len(re.findall(r"[\u0e00-\u0e7f]", san))
                            _alpha_cnt = len(re.findall(r"[^\s\d\W_]", san))
                            if _th_cnt < 4 or (_alpha_cnt >= 8 and _th_cnt / float(_alpha_cnt) < 0.50):
                                for _im_k in ("sample_image", "image_path"):
                                    _im_rel = obj.get(_im_k)
                                    if _im_rel:
                                        (staging / _im_rel).unlink(missing_ok=True)
                                corrupt_removed += 1
                                changed = True
                                continue
                        if san != txt:
                            obj["text"] = san[:2000]
                            changed = True
                    elif "ground_truth" in obj:
                        gt = obj.get("ground_truth")
                        if not _has_nonempty_ground_truth(gt):
                            corrupt_removed += 1
                            changed = True
                            continue
                    if rid:
                        seen_ids.add(rid)
                    if sha:
                        seen_shas.add(sha)
                    kept.append(obj)
        except Exception:
            continue
        if changed:
            tmp_lf = lf.with_suffix(".jsonl.tmp")
            with open(tmp_lf, "w", encoding="utf-8") as wf:
                for r in kept:
                    wf.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp_lf, lf)
            files_cleaned += 1
    return {"files_cleaned": files_cleaned, "dups_removed": dups_removed, "corrupt_or_empty_removed": corrupt_removed}


def _recover_dataset_state_from_disk(out_root, ds_state, siblings):
    lbl_file = out_root / "labels.jsonl"
    done = set(ds_state.get("completed_files") or [])
    if not lbl_file.exists():
        return done
    stem_to_rf = {rf.replace("/", "_"): rf for rf in siblings if rf.endswith(".parquet")}
    row_count = 0
    try:
        with open(lbl_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                row_count += 1
                obj = json.loads(line)
                ps = obj.get("parquet_shard", "")
                if ps:
                    fn = Path(ps).name
                    if fn in stem_to_rf:
                        done.add(stem_to_rf[fn])
                else:
                    rid = str(obj.get("id") or "")
                    if ":" in rid:
                        done.add(rid.split(":", 1)[1])
    except Exception:
        pass
    if row_count > int(ds_state.get("total_rows", 0)):
        ds_state["total_rows"] = row_count
    ds_state["completed_files"] = sorted(done)
    return done


def _save_state_atomic(state_path, state):
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def repair_real_ocr_sft(staging_dir=None):
    """Upgrade raw-JSON/sample_id receipt SFT rows to visibility-faithful Markdown, repair legacy float-redacted labels, and backfill SFT."""
    staging = Path(staging_dir or os.environ.get("DATA_FACTORY_STAGING") or DEFAULT_STAGING).expanduser()

    # Repair legacy float-redacted DuckerMaster labels.jsonl rows from clean local metadata.jsonl
    ducker_root = staging / "ocr_images" / "real_commercial" / "DuckerMaster__Thai-Synth-Receipts"
    ducker_lf = ducker_root / "labels.jsonl"
    ducker_by_sha = {}
    labels_repaired = 0
    if ducker_lf.exists():
        meta_by_name = {}
        meta_dir = ducker_root / "metadata"
        if meta_dir.exists():
            for mf in sorted(meta_dir.glob("*.jsonl")):
                try:
                    for mln in mf.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not mln.strip():
                            continue
                        mo = json.loads(mln)
                        mfn = Path(str(mo.get("file_name") or "")).name
                        if mfn:
                            meta_by_name[mfn] = mo
                except Exception:
                    continue
        new_ducker_lines = []
        ducker_dirty = False
        for dln in ducker_lf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not dln.strip():
                continue
            try:
                dobj = json.loads(dln)
            except Exception:
                ducker_dirty = True
                continue
            gt_obj = dobj.get("ground_truth") or {}
            gt_str = gt_obj.get("ground_truth") if isinstance(gt_obj, dict) else ""
            if isinstance(gt_str, str) and ("REDACTED]" in gt_str):
                fn_key = Path(str(gt_obj.get("file_name") or dobj.get("image_path") or "")).name.split("__")[-1]
                clean_src = meta_by_name.get(fn_key)
                if clean_src:
                    dobj["ground_truth"] = _sanitize_meta_row(dict(clean_src))
                    labels_repaired += 1
                    ducker_dirty = True
                else:
                    gt_obj["ground_truth"] = _LEGACY_FLOAT_REDACT_RE.sub(r"\1.0", gt_str)
                    labels_repaired += 1
                    ducker_dirty = True
            if dobj.get("image_sha256"):
                ducker_by_sha[dobj["image_sha256"]] = dobj
            new_ducker_lines.append(json.dumps(dobj, ensure_ascii=False))
        if ducker_dirty:
            tmp_dlf = ducker_lf.with_suffix(".jsonl.tmp")
            tmp_dlf.write_text("\n".join(new_ducker_lines) + "\n", encoding="utf-8")
            os.replace(tmp_dlf, ducker_lf)

    sft_out = staging / "finetune" / "thai_ocr" / "real_handwriting_ocr_sft.jsonl"
    if not sft_out.exists():
        return {"kept": 0, "upgraded": 0, "pruned": 0, "backfilled": 0, "labels_repaired": labels_repaired}

    thai_only_ds = {d["dataset"] for d in REAL_THAI_OCR_DATASETS if d.get("thai_only")}
    digit_caps = {d["dataset"]: int(d["max_pure_digit_sft"]) for d in REAL_THAI_OCR_DATASETS if d.get("max_pure_digit_sft") is not None}
    pure_digit_counts = {}
    kept_rows = []
    seen_shas = set()
    upgraded = 0
    pruned = 0
    changed = False

    for ln in sft_out.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            pruned += 1
            changed = True
            continue
        src = obj.get("source") or ""
        msgs = obj.get("messages") or []
        ans = msgs[-1].get("content", "") if msgs else ""
        sha = obj.get("image_sha256") or ""
        rid_lo = str(obj.get("id") or "").lower()
        im_lo = str(obj.get("image_path") or "").lower()

        if "/error/" in rid_lo or "_error." in rid_lo or "__error__" in im_lo or "_error." in im_lo:
            pruned += 1
            changed = True
            continue
        if src.strip().lower() in (
            "reubencf/magazines-multilingual-vqa",
            "reubencf/adaption-low-resource-doc-qa",
            "datasetman/pm4bench-qgo-train",
            "ahmedheakl/docatlas-bench",
            "typhoon-ai/thaiocrbench",
            "openthaigpt/thai-ocr-evaluation",
            "botnick/netra-thai-accounting-synth",
        ):
            pruned += 1
            changed = True
            continue

        if src == "DuckerMaster/Thai-Synth-Receipts":
            md_clean = ""
            if sha in ducker_by_sha:
                md_clean = _format_meta_row_to_markdown(ducker_by_sha[sha].get("ground_truth") or {})
            elif ans.lstrip().startswith("{"):
                try:
                    parsed = json.loads(_LEGACY_FLOAT_REDACT_RE.sub(r"\1.0", ans))
                    md_clean = _format_meta_row_to_markdown(parsed)
                except Exception:
                    md_clean = ""
            else:
                md_clean = ans
            if len(md_clean) >= 10 and md_clean[:2500] != ans:
                obj["messages"][-1]["content"] = md_clean[:2500]
                ans = obj["messages"][-1]["content"]
                upgraded += 1
                changed = True
            elif len(md_clean) < 10:
                pruned += 1
                changed = True
                continue

        if src == "narawit16/thai-govern-test-ocr" and len(ans.strip()) < 45 and "\n" not in ans.strip():
            pruned += 1
            changed = True
            continue

        if src == "nvidia/OCR-Synthetic-Multilingual-v2" and _ORPHAN_THAI_COMBINING_RE.search(ans):
            pruned += 1
            changed = True
            continue

        if _OCR_CONTROL_CHAR_RE.search(ans) or "\ufffd" in ans or len(_CORRUPTED_THAI_COMBINING_RE.findall(ans)) >= 3:
            pruned += 1
            changed = True
            continue
        san_ans = _sanitize_ocr_text(ans)
        if not san_ans:
            pruned += 1
            changed = True
            continue
        if src in thai_only_ds:
            _th_c = len(re.findall(r"[\u0e00-\u0e7f]", san_ans))
            _al_c = len(re.findall(r"[^\s\d\W_]", san_ans))
            if _th_c < 4 or (_al_c >= 8 and _th_c / float(_al_c) < 0.50):
                pruned += 1
                changed = True
                continue
        if src in digit_caps and not re.search(r"[\u0e00-\u0e7fA-Za-z]", san_ans):
            if pure_digit_counts.get(src, 0) >= digit_caps[src]:
                pruned += 1
                changed = True
                continue
            pure_digit_counts[src] = pure_digit_counts.get(src, 0) + 1
        if san_ans != ans and msgs:
            obj["messages"][-1]["content"] = san_ans[:2500]
            upgraded += 1
            changed = True

        if sha:
            if sha in seen_shas:
                pruned += 1
                changed = True
                continue
            seen_shas.add(sha)
        kept_rows.append(obj)

    backfilled = 0
    for ds, slug, default_lic in (
        ("Float16-cloud/ThaiIDCardSynt", "Float16-cloud__ThaiIDCardSynt", "apache-2.0"),
        ("pepder/thai-ocr-text-images", "pepder__thai-ocr-text-images", "cc-by-4.0"),
        ("DuckerMaster/Thai-Synth-Receipts", "DuckerMaster__Thai-Synth-Receipts", "mit"),
    ):
        lf = staging / "ocr_images" / "real_commercial" / slug / "labels.jsonl"
        if not lf.exists():
            continue
        for ln in lf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            sha = r.get("image_sha256") or ""
            rel_im = r.get("image_path") or ""
            rid_s = str(r.get("id") or "")
            if not sha or sha in seen_shas or not rel_im:
                continue
            if "/error/" in rid_s.lower() or "_error." in rid_s.lower() or "__error__" in rel_im.lower() or "_error." in rel_im.lower():
                continue
            if not (staging / rel_im).exists():
                continue
            gt_md = _format_meta_row_to_markdown(r.get("ground_truth") or {})
            if len(gt_md) >= 5:
                seen_shas.add(sha)
                kept_rows.append({
                    "id": f"real-ocr:{r.get('id', ds + ':' + sha[:12])}",
                    "category": "thai_ocr",
                    "source": ds,
                    "license": r.get("license", default_lic),
                    "image_path": rel_im,
                    "image_sha256": sha,
                    "messages": [
                        {"role": "user", "content": f"<image:{rel_im}>\nอ่านข้อความภาษาไทยและโครงสร้างข้อมูลจากภาพเอกสารนี้ให้ถูกต้อง"},
                        {"role": "assistant", "content": gt_md[:2500]},
                    ],
                })
                backfilled += 1
                changed = True

    if changed:
        tmp_sft = sft_out.with_suffix(".jsonl.tmp")
        with open(tmp_sft, "w", encoding="utf-8") as wf:
            for r in kept_rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp_sft, sft_out)

    return {"kept": len(kept_rows), "upgraded": upgraded, "pruned": pruned, "backfilled": backfilled, "labels_repaired": labels_repaired}


def harvest_real_thai_ocr(staging_dir=None, max_datasets_per_run=24):
    """Download progressive shards/images of verified real Thai OCR & Handwriting datasets safely on 16 GB RAM."""
    try:
        import pyarrow.parquet as pq  # noqa: F401
    except ImportError:
        cmd = [str(VENV_PY), str(Path(__file__).resolve()), "real", "--staging-dir", str(staging_dir or DEFAULT_STAGING)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(r.stderr or r.stdout)
        return json.loads(r.stdout.strip().splitlines()[-1])

    import pyarrow.parquet as pq

    staging = Path(staging_dir or os.environ.get("DATA_FACTORY_STAGING") or DEFAULT_STAGING).expanduser()
    label_repair_stats = repair_ocr_labels(staging)
    repair_stats = repair_real_ocr_sft(staging)
    repair_stats["ocr_labels_repair"] = label_repair_stats
    state_path = staging / "state" / "ocr_harvest_state.json"
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    sft_out = staging / "finetune" / "thai_ocr" / "real_handwriting_ocr_sft.jsonl"
    seen_sft_shas = set()
    sft_pure_digit_by_ds = {}
    if sft_out.exists():
        try:
            with open(sft_out, "r", encoding="utf-8", errors="replace") as sf:
                for ln in sf:
                    if ln.strip():
                        sobj = json.loads(ln)
                        sh = sobj.get("image_sha256")
                        if sh:
                            seen_sft_shas.add(sh)
                        s_msgs = sobj.get("messages") or []
                        s_ans = s_msgs[-1].get("content", "") if s_msgs else ""
                        if s_ans and not re.search(r"[\u0e00-\u0e7fA-Za-z]", s_ans):
                            s_ds = sobj.get("source") or ""
                            sft_pure_digit_by_ds[s_ds] = sft_pure_digit_by_ds.get(s_ds, 0) + 1
        except Exception:
            pass

    tok = _hf_token()
    hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}

    total_new_shards = 0
    total_new_images = 0
    total_new_labels = 0
    per_ds_report = []

    for spec in REAL_THAI_OCR_DATASETS[:max_datasets_per_run]:
        ds = spec["dataset"]
        bucket = spec["bucket"]
        lic = spec["license"]
        slug = ds.replace("/", "__")
        tier_dir = "real_commercial" if bucket == "free_commercial" else "eval_sharealike"
        out_root = staging / "ocr_images" / tier_dir / slug
        out_root.mkdir(parents=True, exist_ok=True)
        ds_state = state.setdefault(ds, {"completed_files": [], "total_rows": 0})

        try:
            meta = json.loads(_http_bytes(f"https://huggingface.co/api/datasets/{ds}?blobs=true", headers=hdrs, timeout=20).decode("utf-8", "replace"))
            sib_objs = [s for s in (meta.get("siblings") or []) if s.get("rfilename")]
            siblings = [s["rfilename"] for s in sib_objs]
            size_map = {s["rfilename"]: int(s.get("size") or 0) for s in sib_objs}
        except Exception as e:
            per_ds_report.append({"dataset": ds, "error": str(e)[:160]})
            continue

        lic_ok, live_bucket, lic_reason = _verify_ocr_dataset_meta(ds, bucket, lic, meta)
        if not lic_ok:
            per_ds_report.append({"dataset": ds, "skipped_license_gate": f"{live_bucket}: {lic_reason[:140]}"})
            continue

        done_set = _recover_dataset_state_from_disk(out_root, ds_state, siblings)
        seen_shas = _load_seen_image_shas(out_root / "labels.jsonl")
        seen_shas.update(_load_tier_seen_image_shas(staging / "ocr_images" / tier_dir, exclude_labels_file=out_root / "labels.jsonl"))
        seen_ids = _load_seen_label_ids(out_root / "labels.jsonl")

        if spec["kind"] == "parquet_images":
            max_mb = float(spec.get("max_shard_mb", 400))
            pq_files = [f for f in siblings if f.endswith(".parquet") and f not in done_set]
            pq_files.sort(key=lambda f: size_map.get(f, 0))
            sized_pqs = [f for f in pq_files if size_map.get(f, 0) <= max_mb * 1048576] or pq_files[:1]
            batch_files = sized_pqs[: int(spec.get("max_shards_per_cycle", 2))]
            ds_rows_added = 0
            ds_imgs_extracted = 0
            shards_completed_now = 0

            for rf in batch_files:
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(rf)
                local_pq = out_root / "parquet" / rf.replace("/", "_")
                local_pq.parent.mkdir(parents=True, exist_ok=True)
                try:
                    expected_sz = size_map.get(rf, 0)
                    if not local_pq.exists() or local_pq.stat().st_size == 0 or (expected_sz and local_pq.stat().st_size != expected_sz):
                        _http_download_stream(dl_url, local_pq, headers=hdrs, timeout=240)
                    pf = pq.ParquetFile(local_pq)
                    sample_limit = int(spec.get("extract_png_samples_per_shard", 30))
                    sample_dir = out_root / "sample_images" / local_pq.stem
                    sample_dir.mkdir(parents=True, exist_ok=True)

                    labels_batch = []
                    sft_batch = []
                    row_idx = 0
                    kept_in_shard = 0
                    shard_imgs = 0
                    for record_batch in pf.iter_batches(batch_size=32):
                        for row in record_batch.to_pylist():
                            img_b = _extract_parquet_image_bytes(row.get("image") if row.get("image") is not None else row.get("images"))
                            txt_raw = _extract_parquet_ocr_text(row)
                            txt_str = _sanitize_ocr_text(txt_raw)
                            if len(txt_str.strip()) < 2:
                                row_idx += 1
                                continue
                            if ds == "narawit16/thai-govern-test-ocr":
                                _gt_ok = (row.get("gt_status") == "human_verified") if "gt_status" in row else (row.get("human_verified") is True)
                                if not _gt_ok or not re.search(r"[\u0e00-\u0e7f]{2,}", txt_str):
                                    row_idx += 1
                                    continue
                            if spec.get("thai_only"):
                                lang_val = str(row.get("page_language") or row.get("language") or row.get("lang") or "").strip().lower()
                                if lang_val and lang_val not in ("th", "tha", "thai"):
                                    row_idx += 1
                                    continue
                                _th_cnt = len(re.findall(r"[\u0e00-\u0e7f]", txt_str))
                                _alpha_cnt = len(re.findall(r"[^\s\d\W_]", txt_str))
                                if _th_cnt < 4 or (_alpha_cnt >= 8 and _th_cnt / float(_alpha_cnt) < 0.50):
                                    row_idx += 1
                                    continue
                            rec_id = f"{ds}:{local_pq.name}:{row_idx}"
                            sha = hashlib.sha256(img_b).hexdigest() if img_b else ""
                            if rec_id in seen_ids or (sha and sha in seen_shas):
                                row_idx += 1
                                continue
                            seen_ids.add(rec_id)
                            if sha:
                                seen_shas.add(sha)
                            saved_img_rel = None
                            if img_b and shard_imgs < sample_limit:
                                ext = ".png" if img_b[:4] == b"\x89PNG" else ".jpg"
                                img_file = sample_dir / f"r{row_idx:05d}{ext}"
                                img_file.write_bytes(img_b)
                                saved_img_rel = img_file.relative_to(staging).as_posix()
                                shard_imgs += 1
                                ds_imgs_extracted += 1
                                total_new_images += 1

                            rec = {
                                "id": f"{ds}:{local_pq.name}:{row_idx}",
                                "dataset": ds,
                                "parquet_shard": local_pq.relative_to(staging).as_posix(),
                                "row_index": row_idx,
                                "sample_image": saved_img_rel,
                                "image_sha256": sha,
                                "text": txt_str[:2000],
                                "license": lic,
                                "license_bucket": bucket,
                            }
                            labels_batch.append(rec)
                            kept_in_shard += 1
                            _allow_sft = (
                                bucket == "free_commercial"
                                and not spec.get("eval_only")
                                and not ds.lower().endswith("-bench")
                                and "_test-" not in local_pq.name
                                and "_test_" not in local_pq.name
                                and "test_part_" not in local_pq.name
                            )
                            _is_pure_digit_row = not re.search(r"[\u0e00-\u0e7fA-Za-z]", txt_str)
                            _max_digit_sft = spec.get("max_pure_digit_sft")
                            if (
                                _allow_sft
                                and len(txt_str) >= 2
                                and sha
                                and sha not in seen_sft_shas
                                and len(sft_batch) < 500
                                and (not _is_pure_digit_row or _max_digit_sft is None or sft_pure_digit_by_ds.get(ds, 0) < int(_max_digit_sft))
                            ):
                                seen_sft_shas.add(sha)
                                if _is_pure_digit_row:
                                    sft_pure_digit_by_ds[ds] = sft_pure_digit_by_ds.get(ds, 0) + 1
                                img_ref = f"<image:{saved_img_rel}>" if (spec.get("thai_only") and saved_img_rel) else f"<parquet_image:{local_pq.name}#{row_idx}>"
                                sft_entry = {
                                    "id": f"real-ocr:{ds}:{local_pq.stem}:{row_idx}",
                                    "category": "thai_ocr",
                                    "source": ds,
                                    "license": lic,
                                    "parquet_shard": local_pq.relative_to(staging).as_posix(),
                                    "row_index": row_idx,
                                    "image_sha256": sha,
                                    "messages": [
                                        {"role": "user", "content": f"{img_ref}\nอ่านข้อความภาษาไทยจากภาพลายมือ/เอกสารนี้ให้ถูกต้อง"},
                                        {"role": "assistant", "content": txt_str[:2000]},
                                    ],
                                }
                                if saved_img_rel:
                                    sft_entry["image_path"] = saved_img_rel
                                sft_batch.append(sft_entry)
                            row_idx += 1

                    if labels_batch:
                        with open(out_root / "labels.jsonl", "a", encoding="utf-8") as lf:
                            for r in labels_batch:
                                lf.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if sft_batch:
                        sft_out.parent.mkdir(parents=True, exist_ok=True)
                        with open(sft_out, "a", encoding="utf-8") as sf:
                            for r in sft_batch:
                                sf.write(json.dumps(r, ensure_ascii=False) + "\n")

                    if spec.get("thai_only"):
                        local_pq.unlink(missing_ok=True)

                    done_set.add(rf)
                    shards_completed_now += 1
                    ds_rows_added += kept_in_shard
                    total_new_labels += kept_in_shard
                    total_new_shards += 1
                    ds_state["completed_files"] = sorted(done_set)
                    ds_state["total_rows"] = int(ds_state.get("total_rows", 0)) + kept_in_shard
                    _save_state_atomic(state_path, state)
                except Exception as e:
                    per_ds_report.append({"dataset": ds, "shard": rf, "error": str(e)[:160]})

            ds_state["completed_files"] = sorted(done_set)
            _save_state_atomic(state_path, state)
            per_ds_report.append({
                "dataset": ds,
                "bucket": bucket,
                "new_shards": shards_completed_now,
                "remaining_shards": max(0, len([f for f in siblings if f.endswith(".parquet") and f not in done_set])),
                "rows_indexed": ds_rows_added,
                "sample_images_extracted": ds_imgs_extracted,
            })

        elif spec["kind"] == "raw_images_repo":
            sibling_set = set(siblings)
            meta_files = [f for f in siblings if f.endswith(("metadata.jsonl", "metadata.csv", ".jsonl", ".csv")) and f not in done_set]
            manifest_json = spec.get("manifest_json")
            if manifest_json and manifest_json in sibling_set and manifest_json not in done_set:
                meta_files.append(manifest_json)
            meta_dir = out_root / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            for mf in meta_files[:8]:
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(mf)
                local_mf = meta_dir / mf.replace("/", "__")
                try:
                    if not local_mf.exists() or local_mf.stat().st_size == 0:
                        raw_b = _http_bytes(dl_url, headers=hdrs, timeout=60)
                        local_mf.write_bytes(raw_b)
                    done_set.add(mf)
                except Exception:
                    continue

            label_lookup = {}
            for local_mf in sorted(meta_dir.iterdir()):
                if not local_mf.is_file():
                    continue
                try:
                    txt_m = local_mf.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                if local_mf.name.endswith(".jsonl"):
                    for ln in txt_m.splitlines():
                        try:
                            o = json.loads(ln)
                            fn = str(o.get("file_name") or o.get("image") or "").lstrip("./")
                            if fn:
                                label_lookup[Path(fn).name] = o
                        except Exception:
                            continue
                elif local_mf.name.endswith(".csv"):
                    for row in csv.DictReader(io.StringIO(txt_m)):
                        fn = str(row.get("file_name") or row.get("image") or "").lstrip("./")
                        if fn:
                            label_lookup[Path(fn).name] = row
                        fidx = str(row.get("File_Index") or row.get("file_index") or "").strip()
                        if fidx:
                            label_lookup[f"file_{fidx}.png"] = row
                            label_lookup[f"file_{fidx}.jpg"] = row
                elif manifest_json and local_mf.name == manifest_json.replace("/", "__"):
                    try:
                        parsed_manifest = json.loads(txt_m)
                        if isinstance(parsed_manifest, list):
                            for entry in parsed_manifest:
                                if not isinstance(entry, dict):
                                    continue
                                pinfo = entry.get("page_info") or {}
                                img_p = str(pinfo.get("image_path") or entry.get("image_path") or entry.get("file_name") or "").strip()
                                if not img_p:
                                    continue
                                lang_v = str((pinfo.get("page_attribute") or {}).get("language") or entry.get("language") or "").strip().lower()
                                if spec.get("thai_only"):
                                    if lang_v and lang_v not in ("th", "tha", "thai"):
                                        continue
                                    if not lang_v and not Path(img_p).name.lower().startswith("th_"):
                                        continue
                                md_txt = _format_mdpbench_layout_to_markdown(entry)
                                if len(md_txt) >= 10 and (not spec.get("thai_only") or re.search(r"[\u0e00-\u0e7f]{4,}", md_txt)):
                                    label_lookup[Path(img_p).name] = {"file_name": img_p, "text": md_txt, "language": lang_v or "thai"}
                    except Exception:
                        continue

            subdir_prefix = str(spec.get("subdir_prefix") or "").strip().strip("/")
            img_files = [
                f for f in siblings
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
                and "/error/" not in f.lower()
                and "_error." not in f.lower()
                and f not in done_set
                and (not subdir_prefix or f.startswith(subdir_prefix + "/"))
                and (
                    not spec.get("thai_only")
                    or bool(subdir_prefix)
                    or Path(f).name in label_lookup
                    or Path(f).name.lower().startswith("th_")
                )
            ]
            img_files.sort(key=lambda f: (0 if "clean" in f.lower() else 1, f))
            batch_imgs = img_files[: int(spec.get("max_images_per_cycle", 120))]
            dl_ok = 0
            new_labels = []
            sft_batch = []

            def _fetch_img_and_companion(imf):
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(imf)
                img_b = _http_bytes(dl_url, headers=hdrs, timeout=25)
                comp_obj = {}
                if Path(imf).name not in label_lookup:
                    stem_no_ext = imf.rsplit(".", 1)[0]
                    cand_jsons = [
                        imf.replace("/images/", "/json/").rsplit(".", 1)[0] + ".json",
                        imf.replace("/Images/", "/Annotations/").rsplit(".", 1)[0] + ".json",
                        imf.replace("/images/", "/annotations/").rsplit(".", 1)[0] + ".json",
                        stem_no_ext + ".json",
                    ]
                    comp_json = next((cj for cj in cand_jsons if cj in sibling_set), None)
                    if comp_json:
                        try:
                            j_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(comp_json)
                            jb = _http_bytes(j_url, headers=hdrs, timeout=20)
                            (meta_dir / comp_json.replace("/", "__")).write_bytes(jb)
                            comp_obj = json.loads(jb.decode("utf-8", "replace"))
                        except Exception:
                            comp_obj = {}
                return imf, img_b, comp_obj

            if batch_imgs:
                with ThreadPoolExecutor(max_workers=10) as pool:
                    futs = [pool.submit(_fetch_img_and_companion, imf) for imf in batch_imgs]
                    for fut in futs:
                        try:
                            imf, img_b, comp_obj = fut.result()
                            img_sha = hashlib.sha256(img_b).hexdigest()
                            done_set.add(imf)
                            rec_id = f"{ds}:{imf}"
                            if rec_id in seen_ids or img_sha in seen_shas:
                                continue
                            raw_meta = dict(label_lookup.get(Path(imf).name) or comp_obj or {})
                            if not raw_meta:
                                continue
                            raw_meta.setdefault("file_name", imf)
                            meta_row = _sanitize_meta_row(raw_meta)
                            if not _has_nonempty_ground_truth(meta_row):
                                continue
                            seen_ids.add(rec_id)
                            seen_shas.add(img_sha)
                            local_im = out_root / "images" / imf.replace("/", "__")
                            local_im.parent.mkdir(parents=True, exist_ok=True)
                            local_im.write_bytes(img_b)
                            dl_ok += 1
                            total_new_images += 1
                            rel_im = local_im.relative_to(staging).as_posix()
                            new_labels.append({
                                "id": f"{ds}:{imf}",
                                "dataset": ds,
                                "image_path": rel_im,
                                "image_sha256": img_sha,
                                "license": lic,
                                "license_bucket": bucket,
                                "ground_truth": meta_row,
                            })
                            if bucket == "free_commercial" and not spec.get("eval_only") and not ds.lower().endswith("bench") and img_sha not in seen_sft_shas:
                                gt_md = _format_meta_row_to_markdown(meta_row)
                                if len(gt_md) >= 2:
                                    seen_sft_shas.add(img_sha)
                                    sft_batch.append({
                                        "id": f"real-ocr:{ds}:{imf}",
                                        "category": "thai_ocr",
                                        "source": ds,
                                        "license": lic,
                                        "image_path": rel_im,
                                        "image_sha256": img_sha,
                                        "messages": [
                                            {"role": "user", "content": f"<image:{rel_im}>\nอ่านข้อความภาษาไทยและโครงสร้างข้อมูลจากภาพเอกสารนี้ให้ถูกต้อง"},
                                            {"role": "assistant", "content": gt_md[:2500]},
                                        ],
                                    })
                        except Exception:
                            continue

            if new_labels:
                total_new_labels += _append_dedup_jsonl_locked(out_root / "labels.jsonl", new_labels)
            if sft_batch:
                _append_dedup_jsonl_locked(sft_out, sft_batch)

            ds_state["completed_files"] = sorted(done_set)
            ds_state["total_rows"] = int(ds_state.get("total_rows", 0)) + dl_ok
            _save_state_atomic(state_path, state)
            per_ds_report.append({
                "dataset": ds,
                "bucket": bucket,
                "downloaded_images": dl_ok,
                "remaining_images": max(0, len(img_files) - len(batch_imgs)),
            })

        elif spec["kind"] == "webdataset_tar_stream":
            subdir = str(spec.get("subdir") or "").strip().strip("/")
            tar_files = [
                f for f in siblings
                if f.endswith(".tar") and (not subdir or f.startswith(subdir + "/")) and f not in done_set
            ]
            if not tar_files and subdir:
                try:
                    tree_items = json.loads(
                        _http_bytes(
                            f"https://huggingface.co/api/datasets/{ds}/tree/main/{urllib.parse.quote(subdir, safe='/')}",
                            headers=hdrs,
                            timeout=20,
                        ).decode("utf-8", "replace")
                    )
                    tar_files = sorted(
                        x["path"] for x in tree_items
                        if isinstance(x, dict) and str(x.get("path") or "").endswith(".tar") and x["path"] not in done_set
                    )
                except Exception:
                    tar_files = []
            tar_files.sort()
            batch_tars = tar_files[: int(spec.get("max_shards_per_cycle", 1))]
            max_recs = int(spec.get("max_records_per_cycle", 45))
            dl_ok = 0
            skipped_quality = 0
            shards_streamed = 0

            for tf_path in batch_tars:
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(tf_path, safe="/")
                req = urllib.request.Request(
                    dl_url,
                    headers={"User-Agent": "data-factory-ocr/2.2 (+https://github.com/Boom-Vitt/data-factory)", **hdrs},
                )
                new_labels = []
                sft_batch = []
                pending_imgs = {}
                pending_jsons = {}
                shard_stem = Path(tf_path).stem
                try:
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        with tarfile.open(fileobj=resp, mode="r|") as tf:
                            for member in tf:
                                if not member.isfile() or member.size > 12 * 1024 * 1024:
                                    continue
                                m_name = Path(member.name).name
                                if "." not in m_name:
                                    continue
                                key_stem, ext = m_name.rsplit(".", 1)
                                ext_l = ext.lower()
                                if ext_l not in ("jpg", "jpeg", "png", "webp", "json"):
                                    continue
                                fobj = tf.extractfile(member)
                                if fobj is None:
                                    continue
                                payload = fobj.read()
                                if ext_l == "json":
                                    pending_jsons[key_stem] = payload
                                else:
                                    pending_imgs[key_stem] = (ext_l, payload)
                                if key_stem in pending_imgs and key_stem in pending_jsons:
                                    img_ext, img_b = pending_imgs.pop(key_stem)
                                    json_b = pending_jsons.pop(key_stem)
                                    try:
                                        ann_obj = json.loads(json_b.decode("utf-8", "replace"))
                                    except Exception:
                                        continue
                                    md_txt = _format_nvidia_parse_blocks_to_markdown(ann_obj)
                                    if not md_txt or (spec.get("thai_only") and len(re.findall(r"[\u0e00-\u0e7f]", md_txt)) < 25):
                                        skipped_quality += 1
                                        continue
                                    img_sha = hashlib.sha256(img_b).hexdigest()
                                    rec_id = f"{ds}:{tf_path}:{key_stem}"
                                    if rec_id in seen_ids or img_sha in seen_shas:
                                        continue
                                    seen_ids.add(rec_id)
                                    seen_shas.add(img_sha)
                                    local_im = out_root / "images" / shard_stem / f"{key_stem}.{img_ext}"
                                    local_im.parent.mkdir(parents=True, exist_ok=True)
                                    local_im.write_bytes(img_b)
                                    rel_im = local_im.relative_to(staging).as_posix()
                                    new_labels.append({
                                        "id": rec_id,
                                        "dataset": ds,
                                        "tar_shard": tf_path,
                                        "image_path": rel_im,
                                        "image_sha256": img_sha,
                                        "text": md_txt[:2500],
                                        "block_classes": (ann_obj.get("block_classes") or [])[:40],
                                        "license": lic,
                                        "license_bucket": bucket,
                                    })
                                    if bucket == "free_commercial" and not spec.get("eval_only") and img_sha not in seen_sft_shas:
                                        seen_sft_shas.add(img_sha)
                                        sft_batch.append({
                                            "id": f"real-ocr:{rec_id}",
                                            "category": "thai_ocr",
                                            "source": ds,
                                            "license": lic,
                                            "image_path": rel_im,
                                            "image_sha256": img_sha,
                                            "messages": [
                                                {"role": "user", "content": f"<image:{rel_im}>\nอ่านข้อความภาษาไทยและโครงสร้างหัวข้อจากเอกสารหน้านี้เป็น Markdown ให้ถูกต้อง"},
                                                {"role": "assistant", "content": md_txt[:2500]},
                                            ],
                                        })
                                    dl_ok += 1
                                    total_new_images += 1
                                    if len(new_labels) >= max_recs:
                                        break
                    if new_labels:
                        added_lbl = _append_dedup_jsonl_locked(out_root / "labels.jsonl", new_labels)
                        total_new_labels += added_lbl
                    if sft_batch:
                        _append_dedup_jsonl_locked(sft_out, sft_batch)
                    done_set.add(tf_path)
                    shards_streamed += 1
                    total_new_shards += 1
                    ds_state["completed_files"] = sorted(done_set)
                    ds_state["total_rows"] = int(ds_state.get("total_rows", 0)) + len(new_labels)
                    _save_state_atomic(state_path, state)
                except Exception as e:
                    per_ds_report.append({"dataset": ds, "shard": tf_path, "error": str(e)[:160]})

            per_ds_report.append({
                "dataset": ds,
                "bucket": bucket,
                "streamed_tar_shards": shards_streamed,
                "remaining_tar_shards": max(0, len(tar_files) - shards_streamed),
                "downloaded_images": dl_ok,
                "skipped_spam_or_filler": skipped_quality,
            })

    _save_state_atomic(state_path, state)

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "new_parquet_shards": total_new_shards,
        "new_image_files": total_new_images,
        "new_labeled_rows": total_new_labels,
        "sft_repair": repair_stats,
        "datasets": per_ds_report,
    }


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Thai OCR & Handwriting Real Downloader + CoreText Synthetic Forge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s_syn = sub.add_parser("synth", help="Generate CC0 synthetic Thai handwriting/medical/logistics/financial/receipt/table images")
    s_syn.add_argument("--staging-dir")
    s_syn.add_argument("--count", type=int, default=300)
    s_syn.add_argument("--seed", type=int)

    s_real = sub.add_parser("real", help="Download progressive shards of real Thai OCR & handwriting datasets")
    s_real.add_argument("--staging-dir")

    s_both = sub.add_parser("run-all", help="Download real Thai OCR shards AND generate synthetic Thai handwriting/documents")
    s_both.add_argument("--staging-dir")
    s_both.add_argument("--synth-count", type=int, default=300)

    args = ap.parse_args()
    if args.cmd == "synth":
        print(json.dumps(generate_synthetic_thai_ocr(args.staging_dir, count=args.count, seed=args.seed), ensure_ascii=False))
    elif args.cmd == "real":
        print(json.dumps(harvest_real_thai_ocr(args.staging_dir), ensure_ascii=False))
    elif args.cmd == "run-all":
        r_real = harvest_real_thai_ocr(args.staging_dir)
        r_syn = generate_synthetic_thai_ocr(args.staging_dir, count=args.synth_count)
        print(json.dumps({"real_ocr": r_real, "synthetic_ocr": r_syn}, ensure_ascii=False))


if __name__ == "__main__":
    main()
