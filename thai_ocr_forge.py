#!/usr/bin/env python3
"""Thai OCR & Handwriting Industrial Engine for Data Factory.

1) Downloads REAL Thai Handwriting & OCR image datasets (Parquet shards + raw images
   + ground-truth JSONL) with strict license separation:
     - free_commercial -> ocr_images/real_commercial/<slug>/ + finetune/thai_ocr/
     - free_sharealike -> ocr_images/eval_sharealike/<slug>/ (evaluation/RAG only)
2) Generates unlimited, 100% CC0-owned Synthetic Thai Handwriting, Forms, Receipts,
   and Technical Tables using native macOS CoreText complex Thai shaping + 14 SIL OFL
   Thai handwriting/document fonts + realistic paper/notebook/scanner augmentations.
"""
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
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
_CODE_NOISE_RE = re.compile(r"([`{};=<>/\\]|Console\.|\bdef\s+|\bimport\s+|github\.com|http|word_tokenize\()", re.I)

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
        "max_shards_per_cycle": 3,
        "extract_png_samples_per_shard": 40,
        "description": "BEST 2019 + Wang Thai Handwritten Sentences (2,026 writers)",
    },
    {
        "dataset": "sivakorn-su/thai-handwriting-textdisjoint-v1",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "extract_png_samples_per_shard": 30,
        "description": "Text-disjoint Thai Handwriting train/test benchmark",
    },
    {
        "dataset": "narawit16/thai-govern-test-ocr",
        "license": "odc-by,cc-by-4.0",
        "bucket": "free_commercial",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "extract_png_samples_per_shard": 25,
        "description": "Thai Government PDF OCR (Rajakitcha, LawGoTh, Saraban, DLA)",
    },
    {
        "dataset": "DuckerMaster/Thai-Synth-Receipts",
        "license": "mit",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 250,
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
        "extract_png_samples_per_shard": 35,
        "description": "4,000 Thai OCR samples across general text, tables/invoices, and official government docs",
    },
    {
        "dataset": "Float16-cloud/ThaiIDCardSynt",
        "license": "apache-2.0",
        "bucket": "free_commercial",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 120,
        "description": "Synthetic Thai ID Card OCR images with structured Thai/English CSV labels (zero real PII)",
    },
    {
        "dataset": "typhoon-ai/ThaiOCRBench",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "extract_png_samples_per_shard": 25,
        "description": "Typhoon ThaiOCRBench (ShareAlike — evaluation & RAG only)",
    },
    {
        "dataset": "openthaigpt/thai-ocr-evaluation",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "raw_images_repo",
        "max_images_per_cycle": 120,
        "description": "OpenThaiGPT Handwritten & Document OCR Eval (ShareAlike — eval only)",
    },
    {
        "dataset": "botnick/Netra-Thai-Accounting-Synth",
        "license": "cc-by-sa-4.0",
        "bucket": "free_sharealike",
        "kind": "parquet_images",
        "max_shards_per_cycle": 2,
        "extract_png_samples_per_shard": 25,
        "description": "Netra Thai Accounting Synth: invoices, tax invoices, 50-Tawi, POS & bank slips with Markdown OCR + KIE (ShareAlike — eval only)",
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
    let pad_x: Int
    let pad_y: Int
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

    let para = NSMutableParagraphStyle()
    para.lineSpacing = CGFloat(job.line_spacing)
    para.alignment = .left

    let fgColor = NSColor(
        calibratedRed: CGFloat(job.fg[0]),
        green: CGFloat(job.fg[1]),
        blue: CGFloat(job.fg[2]),
        alpha: 1.0
    )
    let attrs: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: fgColor,
        .paragraphStyle: para
    ]

    let nsText = job.text as NSString
    let maxRect = NSSize(width: 1500, height: 2400)
    let bounds = nsText.boundingRect(with: maxRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrs)
    let w = max(120, Int(ceil(bounds.width)) + job.pad_x * 2)
    let h = max(56, Int(ceil(bounds.height)) + job.pad_y * 2)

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
    NSColor(
        calibratedRed: CGFloat(job.bg[0]),
        green: CGFloat(job.bg[1]),
        blue: CGFloat(job.bg[2]),
        alpha: 1.0
    ).setFill()
    NSRect(x: 0, y: 0, width: w, height: h).fill()

    let drawRect = NSRect(x: CGFloat(job.pad_x), y: CGFloat(job.pad_y), width: ceil(bounds.width) + 8, height: ceil(bounds.height) + 8)
    nsText.draw(with: drawRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrs)
    NSGraphicsContext.restoreGraphicsState()

    if let png = rep.representation(using: .png, properties: [:]) {
        try? png.write(to: URL(fileURLWithPath: job.out_path))
    }
}
"""

THAI_DIGITS_MAP = str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙")

THAI_STORES = [
    "บริษัท ไทยคลาวด์ ดาต้า จำกัด (สำนักงานใหญ่)",
    "ร้านกาแฟบ้านสวน อารีย์",
    "สหกรณ์ร้านค้าเทคโนไซเบอร์ จำกัด",
    "หจก. สยามซัพพลาย แอนด์ ฮาร์ดแวร์",
    "คลินิกเวชกรรมสุขใจ การแพทย์",
    "บริษัท บูรพา ซีเคียวริตี้ โซลูชันส์ จำกัด",
    "มินิมาร์ท รุ่งเรือง ๒๔ ชั่วโมง",
    "ร้านหนังสือปัญญาชน สยามสแควร์",
    "บริษัท อันดามัน โลจิสติกส์ เอ็กซ์เพรส จำกัด (สาขา ๐๐๐๐๒)",
    "ร้านขายยาเภสัชกรล้านนา เวชภัณฑ์",
    "ห้างหุ้นส่วนจำกัด อีสานเกษตรวิศวกรรม",
    "ศูนย์บริการซ่อมบำรุงอุปกรณ์สำนักงาน กรุงธนบุรี",
    "โรงพยาบาลเฉพาะทางเวชศาสตร์ฟื้นฟู ปทุมวัน",
    "บริษัท นครหลวง พลังงานสะอาด จำกัด (มหาชน)",
    "บริษัท ธนบุรี ออโตเมชัน แอนด์ โรโบติกส์ จำกัด",
    "สำนักงานบัญชีและตรวจสอบภายใน ศรีอยุธยา",
    "ร้านเครื่องเขียนและอุปกรณ์ศิลปะ วังบูรพา",
    "บริษัท เชียงราย คอฟฟี่ โรสเตอร์ส จำกัด (สาขา ๐๐๐๐๔)",
]

THAI_ITEMS = [
    ("เซิร์ฟเวอร์ SSD NVMe 2TB", 4890.00),
    ("สายแลน Cat6A 10GbE (5 เมตร)", 350.00),
    ("อเมริกาโน่เย็น ไม่หวาน", 65.00),
    ("ข้าวผัดกะเพราไก่ไข่ดาว", 75.00),
    ("สมุดบันทึกปกแข็ง ขนาด A4", 120.00),
    ("ปากกาลูกลื่นหมึกเจล สีน้ำเงิน", 25.00),
    ("ค่าบริการตรวจสอบช่องโหว่ระบบ (VA)", 15000.00),
    ("ใบอนุญาตใช้งานซอฟต์แวร์วิเคราะห์ข้อมูล", 8500.00),
    ("น้ำดื่มบริสุทธิ์ แพ็ค 12 ขวด", 69.00),
    ("กระดาษถ่ายเอกสาร 80 แกรม (5 รีม)", 625.00),
    ("ค่าขนส่งพัสดุด่วนพิเศษ กรุงเทพฯ-เชียงใหม่", 185.00),
    ("เครื่องสำรองไฟ UPS 1500VA/900W", 3490.00),
    ("ค่าตรวจสุขภาพประจำปี ชุดมาตรฐาน", 2450.00),
    ("หมึกพิมพ์เลเซอร์สีดำ ตลับแท้", 1890.00),
    ("ค่าบริการบำรุงรักษาฐานข้อมูลรายไตรมาส", 12500.00),
    ("ชาเขียวมัทฉะลาเต้ หวานน้อย", 85.00),
    ("อุปกรณ์แปลงสัญญาณ USB-C เป็น HDMI 4K", 490.00),
    ("แฟ้มเอกสารสันกว้าง ๓ นิ้ว (แพ็ค ๖ ชิ้น)", 340.00),
    ("ค่าบริการสอบบัญชีและปิดงบการเงินประจำปี", 28000.00),
    ("ฮาร์ดดิสก์ NAS Enterprise SATA 16TB", 11900.00),
    ("ค่าเช่าพื้นที่ตู้แร็คศูนย์ข้อมูล (รายเดือน)", 6800.00),
    ("อุปกรณ์อ่านบัตรสมาร์ทการ์ด USB-A", 420.00),
    ("ใบเสร็จค่าธรรมเนียมจดทะเบียนเครื่องหมายการค้า", 1000.00),
    ("ชุดตรวจคัดกรองไข้หวัดใหญ่และโควิด-19", 145.00),
]

THAI_NAMES = [
    "นายกิตติพงศ์ วัฒนากุล", "นางสาวพิมพ์ชนก ศรีสุวรรณ", "นายธนภัทร เจริญสุข",
    "ดร.ชญานิศ รัตนโชติ", "นางสาวณัฐธิดา วงศ์สวัสดิ์", "นายศุภณัฐ พงษ์ไพบูลย์",
    "นางกมลวรรณ ทองดี", "นายพีรพัฒน์ อัครเดช", "นางสาววรัญญา จันทร์เพ็ญ",
    "นายณัฐพล อภิวัฒนากูล", "นางสาวกัญญารัตน์ ภูริปัญญา", "ผศ.ดร.ธีรยุทธ วงศ์สุวรรณ",
    "นายปุญญพัฒน์ เศรษฐภักดี", "นางสาวฐิติมา กฤษณามระ", "นายฤทธิรงค์ บุญญฤทธิ์",
    "นางสาวณัฏฐนิช ฌานวรางกูร", "นายภัทรดนัย เตชะไพบูลย์", "พญ.สิริกร พิพัฒน์พงศ์",
    "นายวิชญ์พล อรุณรุ่งเรือง", "นางสาวชนัญชิดา ศิริวัฒนา", "รศ.ดร.ปิยวัฒน์ ธรรมรงค์",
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
    "๑๘/๙ ถ.นิมมานเหมินท์ ต.สุเทพ อ.เมืองเชียงใหม่ จ.เชียงใหม่ ๕๐๒๐๐",
    "888/12 ถ.พระราม 9 แขวงห้วยขวาง เขตห้วยขวาง กรุงเทพฯ 10310",
    "109 หมู่ 2 ต.คลองหนึ่ง อ.คลองหลวง จ.ปทุมธานี 12120",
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
    "ตรวจสอบความถูกต้องของพยัญชนะและเครื่องหมายพิเศษ เช่น ญ ฐ ฎ ฏ ฤ ฯลฯ และไม้ไต่คู้ (็)",
    "ใบส่งสินค้าชั่วคราว เลขที่ DO-69-1084 คลังสินค้าบางนา ตรวจนับครบถ้วนจำนวน ๑๒ ลัง",
    "สรุปรายงานงบประมาณประจำปีงบประมาณ ๒๕๖๙ หมวดค่าตอบแทน ใช้สอย และวัสดุสำนักงาน",
    "คำร้องขอเปลี่ยนแปลงที่อยู่จัดส่งเอกสารทางไปรษณีย์ลงทะเบียนตอบรับภายใน ๕ วันทำการ",
    "บันทึกคำให้การและหลักฐานประกอบการพิจารณาอนุญาตประกอบกิจการคลังข้อมูลดิจิทัล",
    "การประเมินอัตราความผิดพลาดระดับอักขระ (CER) บนชุดข้อมูลลายมือเขียนภาษาไทยแบบอิสระ",
    "รายการโอนเงินผ่านพร้อมเพย์สำเร็จ ยอดชำระ ๒,๔๕๐.๗๕ บาท เวลา ๑๔:๒๘ น. (ไม่หักภาษี)",
    "คำสั่งแต่งตั้งคณะทำงานพัฒนามาตรฐานข้อมูลเปิดภาครัฐและการเชื่อมโยงระบบ API กลาง",
    "ตรวจวัดอุณหภูมิห้องควบคุมเซิร์ฟเวอร์ ๒๑.๕ องศาเซลเซียส ความชื้นสัมพัทธ์ ๔๘%",
    "รับรองสำเนาถูกต้อง ใช้สำหรับยื่นประกอบการขอจดทะเบียนนิติบุคคลเท่านั้น",
    "หนังสือรับรองการหักภาษี ณ ที่จ่าย ตามมาตรา ๕๐ ทวิ แห่งประมวลรัษฎากร อัตราร้อยละ ๓",
    "โปรดตรวจสอบพยัญชนะหายาก ฆ ฌ ฎ ฏ ฐ ฑ ฒ ณ ษ ฬ และตัว ฤ ฤๅ ให้ตรงตามต้นฉบับทุกอักขระ",
    "ใบสั่งยาผู้ป่วยนอก: พาราเซตามอล ๕๐๐ มก. รับประทานครั้งละ ๑ เม็ด ทุก ๖ ชั่วโมงเมื่อมีไข้",
    "แจ้งเปลี่ยนรหัสผ่านระบบเครือข่ายภายในทุก ๙๐ วัน และเปิดยืนยันตัวตนสองชั้นผ่าน FIDO2",
    "รายงานการตรวจรับงานจ้างงวดที่ ๒ ครบถ้วนตามขอบเขตงาน (TOR) ลงวันที่ ๑๘ พฤศจิกายน ๒๕๖๙",
    "สรุปยอดคงเหลือสินค้าในคลังพัสดุกลาง สาขาแหลมฉบัง ณ สิ้นไตรมาสที่ ๔ ประจำปี ๒๕๖๙",
    "ขอหนังสือรับรองเงินเดือนและอายุงาน เพื่อประกอบการพิจารณาสินเชื่อที่อยู่อาศัยกับธนาคาร",
    "บันทึกรายการปรับปรุงบัญชีค่าเสื่อมราคาอุปกรณ์คอมพิวเตอร์ประจำเดือนพฤศจิกายน ๒๕๖๙",
    "ใบตรวจสภาพรถยนต์ประจำปี ตรอ. ผ่านเกณฑ์ค่าควันดำ เสียงท่อไอเสีย และระบบเบรกครบทุกจุด",
    "สัญญาจ้างพัฒนาระบบถอดความเอกสารอัตโนมัติ กำหนดส่งมอบต้นแบบภายใน ๔๕ วันนับจากวันลงนาม",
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
    hdrs = {"User-Agent": "data-factory-ocr/2.0 (+https://github.com/Boom-Vitt/data-factory)"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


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
    if CORETEXT_BIN.exists() and os.access(str(CORETEXT_BIN), os.X_OK):
        return CORETEXT_BIN
    CORETEXT_BIN.parent.mkdir(parents=True, exist_ok=True)
    src_path = CORETEXT_BIN.with_suffix(".swift")
    src_path.write_text(SWIFT_BATCH_RENDERER_SRC, encoding="utf-8")
    try:
        r = subprocess.run(["swiftc", "-O", str(src_path), "-o", str(CORETEXT_BIN)], capture_output=True, text=True, timeout=45)
        src_path.unlink(missing_ok=True)
        if r.returncode == 0 and CORETEXT_BIN.exists():
            return CORETEXT_BIN
    except Exception:
        src_path.unlink(missing_ok=True)
    return None


def _mine_clean_thai_sentences(staging_dir, max_Pool=250):
    pool = list(THAI_HANDWRITING_SENTENCES)
    rag_th = Path(staging_dir) / "rag" / "thai_nlp_code" / "chunks.jsonl"
    if rag_th.exists():
        try:
            for line in rag_th.read_text(encoding="utf-8", errors="replace").splitlines()[-150:]:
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
                    if 24 <= len(sent) <= 130 and re.search(r"[\u0e01-\u0e2e]{5,}", sent) and not _CODE_NOISE_RE.search(sent):
                        pool.append(sent)
                        if len(pool) >= max_Pool:
                            return pool
        except Exception:
            pass
    return pool


def _build_synthetic_sample(idx, rng, thai_pool):
    mode = rng.choices(
        ["handwriting_line", "handwriting_form", "thai_receipt_invoice", "thai_technical_table"],
        weights=[0.42, 0.22, 0.22, 0.14],
        k=1,
    )[0]
    use_thai_digits = rng.random() < 0.35

    if mode == "handwriting_line":
        n_lines = rng.choice([1, 1, 2, 2, 3])
        chosen = rng.sample(thai_pool, k=min(n_lines, len(thai_pool)))
        text = "\n".join(chosen)
        if use_thai_digits:
            text = text.translate(THAI_DIGITS_MAP)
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
        variant = rng.choice(["application", "saraban_memo", "shipping_slip", "withholding_tax"])
        if variant == "saraban_memo":
            doc_no = f"ศธ 0512.{rng.randint(10, 99)}/{rng.randint(100, 9999)}"
            dept = rng.choice(["สำนักเทคโนโลยีดิจิทัล", "กองคลังและพัสดุ", "ฝ่ายวิจัยและพัฒนาข้อมูลเปิด", "ศูนย์ปฏิบัติการความมั่นคงไซเบอร์"])
            lines = [
                f"บันทึกข้อความ ส่วนราชการ: {dept}",
                f"ที่: {doc_no}  วันที่: {day} {month} พ.ศ. {year}",
                f"เรื่อง: ขออนุมัติเบิกจ่ายและรับรองเอกสารโครงการ",
                f"เรียน: ผู้อำนวยการ{dept}",
                f"ผู้เสนอเรื่อง: {person} | วงเงิน: {amt} บาท",
                f"รายละเอียด: {note[:85]}",
            ]
        elif variant == "withholding_tax":
            doc_no = f"WHT-{rng.randint(2567, 2570)}-{rng.randint(10000, 99999)}"
            payer = rng.choice(THAI_STORES)
            payer_tax = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
            base_val = round(rng.uniform(3500.0, 85000.0), 2)
            wht_rate = rng.choice([1, 3, 5])
            wht_amt = round(base_val * wht_rate / 100.0, 2)
            amt = f"{wht_amt:,.2f}"
            lines = [
                f"หนังสือรับรองการหักภาษี ณ ที่จ่าย (๕๐ ทวิ) เลขที่: {doc_no}",
                f"ผู้มีหน้าที่หักภาษี: {payer} (เลขผู้เสียภาษี {payer_tax})",
                f"ผู้ถูกหักภาษี: {person} | ที่อยู่: {addr}",
                f"วันเดือนปีที่จ่าย: {day} {month} พ.ศ. {year}",
                f"ประเภทเงินได้: ค่าจ้างทำของ/บริการ | เงินที่จ่าย: {base_val:,.2f} บาท",
                f"ภาษีที่หักนำส่ง ({wht_rate}%): {wht_amt:,.2f} บาท",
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
                f"หมายเหตุผู้ส่ง: {note[:85]}",
            ]
        else:
            doc_no = f"TH-FRM-{rng.randint(2567, 2570)}-{rng.randint(10000, 99999)}"
            lines = [
                f"แบบฟอร์มบันทึกข้อมูล เลขที่: {doc_no}",
                f"วันที่: {day} {month} พ.ศ. {year}",
                f"ชื่อผู้ยื่นคำขอ: {person}",
                f"ที่อยู่ติดต่อ: {addr}",
                f"จำนวนเงินรวม: {amt} บาท",
                f"หมายเหตุ: {note[:85]}",
            ]
        if use_thai_digits:
            lines = [ln.translate(THAI_DIGITS_MAP) for ln in lines]
            doc_no = doc_no.translate(THAI_DIGITS_MAP)
            amt = amt.translate(THAI_DIGITS_MAP)
        raw = "\n".join(lines)
        return {
            "doc_type": "handwriting_form",
            "preferred_style": "handwriting",
            "text": raw,
            "markdown": f"### {lines[0]}\n" + "\n".join(f"- {ln}" for ln in lines[1:]),
            "structured": {"doc_no": doc_no, "applicant": person, "amount_thb": amt, "variant": variant},
            "paper": rng.choice(["ruled", "cream", "white"]),
        }

    if mode == "thai_receipt_invoice":
        store = rng.choice(THAI_STORES)
        inv_id = f"INV-{rng.randint(2025, 2027)}-{rng.randint(100000, 999999)}"
        # Synthetic juristic-entity prefix (0105599...) so it never collides with citizen IDs [1-8]\d{12}
        tax_id = "0105599" + "".join(str(rng.randint(0, 9)) for _ in range(6))
        items = rng.sample(THAI_ITEMS, k=rng.randint(2, 4))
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

    # thai_technical_table
    if rng.random() < 0.5:
        cve_rows = [
            (f"CVE-2026-{rng.randint(10000, 49999)}", rng.choice(["วิกฤต (Critical)", "สูง (High)", "ปานกลาง (Medium)"]), rng.choice(["อัปเดตแพตช์ทันที", "จำกัดสิทธิ์เครือข่าย", "ตรวจสอบบันทึก SIEM"])),
            (f"CVE-2025-{rng.randint(20000, 59999)}", rng.choice(["สูง (High)", "วิกฤต (Critical)"]), rng.choice(["เปลี่ยนคีย์การเข้าถึง", "บล็อกพอร์ตขาเข้า", "เปิดใช้งาน MFA"])),
            (f"CVE-2026-{rng.randint(50000, 79999)}", rng.choice(["ปานกลาง (Medium)", "สูง (High)"]), rng.choice(["ตรวจสอบ SBOM", "อัปเกรดไลบรารี", "เพิ่มกฎตรวจจับ Sigma"])),
        ]
        lines = ["ตารางสรุปช่องโหว่และการแก้ไข (Security Advisory Summary)", "รหัสช่องโหว่ | ระดับความรุนแรง | แนวทางแก้ไข"]
        md_lines = ["| รหัสช่องโหว่ | ระดับความรุนแรง | แนวทางแก้ไข |", "|---|---|---|"]
        for cid, sev, act in cve_rows:
            lines.append(f"{cid} | {sev} | {act}")
            md_lines.append(f"| {cid} | {sev} | {act} |")
        structured_tbl = {"rows": [{"cve": c, "severity": s, "action": a} for c, s, a in cve_rows]}
    else:
        proc_items = rng.sample(THAI_ITEMS, k=3)
        lines = ["ตารางสรุปการจัดซื้อจัดจ้างและงบประมาณ (Procurement Summary)", "รายการพัสดุ | จำนวน | งบประมาณ (บาท) | สถานะ"]
        md_lines = ["| รายการพัสดุ | จำนวน | งบประมาณ (บาท) | สถานะ |", "|---|---:|---:|---|"]
        proc_rows = []
        for pname, uprice in proc_items:
            qty = rng.randint(2, 12)
            budget = qty * uprice
            status = rng.choice(["อนุมัติแล้ว", "รอตรวจรับ", "เบิกจ่ายครบถ้วน"])
            lines.append(f"{pname} | {qty} | {budget:,.2f} | {status}")
            md_lines.append(f"| {pname} | {qty} | {budget:,.2f} | {status} |")
            proc_rows.append({"item": pname, "qty": qty, "budget_thb": budget, "status": status})
        structured_tbl = {"rows": proc_rows}
    return {
        "doc_type": "thai_technical_table",
        "preferred_style": "document",
        "text": "\n".join(lines),
        "markdown": "\n".join(md_lines),
        "structured": structured_tbl,
        "paper": rng.choice(["white", "cream"]),
    }


def _augment_ocr_image(png_path, paper_kind, rng, out_jpg_path):
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    img = Image.open(png_path).convert("RGB")
    w, h = img.size

    # Overlay subtle ruled notebook or grid lines behind dark ink using multiply-like blending
    overlay = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(overlay)
    if paper_kind == "ruled":
        step = rng.randint(36, 48)
        for y in range(step, h, step):
            draw.line([(0, y), (w, y)], fill=(205, 220, 242), width=1)
        draw.line([(28, 0), (28, h)], fill=(242, 195, 195), width=1)
    elif paper_kind == "grid":
        step = rng.randint(26, 34)
        for y in range(0, h, step):
            draw.line([(0, y), (w, y)], fill=(224, 232, 240), width=1)
        for x in range(0, w, step):
            draw.line([(x, 0), (x, h)], fill=(224, 232, 240), width=1)
    elif paper_kind == "thermal":
        for _ in range(max(4, w // 45)):
            x = rng.randint(0, w - 1)
            draw.line([(x, 0), (x, h)], fill=(246, 246, 244), width=1)

    if paper_kind in ("ruled", "grid", "thermal"):
        from PIL import ImageChops
        img = ImageChops.multiply(img, overlay)

    angle = rng.uniform(-2.3, 2.3)
    bg_fill = (250, 248, 240) if paper_kind == "cream" else (252, 252, 250)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_fill)

    if rng.random() < 0.55:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.65)))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.84, 1.16))
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.91, 1.06))

    qual = rng.randint(74, 94)
    img.save(out_jpg_path, format="JPEG", quality=qual, optimize=True)
    return img.size


def generate_synthetic_thai_ocr(staging_dir=None, count=300, seed=None):
    """Generate `count` CC0-licensed Thai Handwriting, Form, Receipt & Table OCR images + Parquet + SFT."""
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

    rng = random.Random(seed if seed is not None else int(datetime.now(timezone.utc).timestamp() * 1000))
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    synth_root = staging / "ocr_images" / "synthetic_thai_cc0"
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
    tmp_pngs = []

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
        fsize = rng.uniform(25.0, 38.0) if sample["doc_type"] == "handwriting_line" else rng.uniform(21.0, 29.0)
        ink_choices = [
            [0.07, 0.11, 0.30],  # blue ballpoint ink
            [0.10, 0.10, 0.12],  # black gel pen / print
            [0.16, 0.13, 0.36],  # fountain navy
            [0.18, 0.18, 0.20],  # faded charcoal thermal
        ]
        bg_choices = {
            "cream": [0.985, 0.972, 0.935],
            "ruled": [0.99, 0.99, 0.98],
            "grid": [0.99, 0.995, 0.99],
            "thermal": [0.97, 0.97, 0.96],
            "white": [0.995, 0.995, 0.995],
        }
        fg = rng.choice(ink_choices)
        bg = bg_choices.get(sample["paper"], [0.99, 0.99, 0.99])
        item_id = f"synth_th_{batch_id}_{i:05d}"
        raw_png = img_dir / f".raw_{item_id}.png"
        final_jpg = img_dir / f"{item_id}.jpg"
        specs.append((item_id, sample, font_choice, raw_png, final_jpg))
        tmp_pngs.append(raw_png)
        render_jobs.append({
            "out_path": str(raw_png),
            "font_path": font_choice["file"],
            "text": sample["text"],
            "font_size": round(fsize, 1),
            "fg": fg,
            "bg": bg,
            "line_spacing": round(rng.uniform(6.0, 13.0), 1),
            "pad_x": rng.randint(22, 42),
            "pad_y": rng.randint(18, 34),
        })

    if ct_bin is not None:
        job_file = img_dir / ".jobs.json"
        job_file.write_text(json.dumps(render_jobs, ensure_ascii=False), encoding="utf-8")
        subprocess.run([str(ct_bin), str(job_file)], check=False, timeout=120)
        job_file.unlink(missing_ok=True)
    else:
        for job in render_jobs:
            fnt = ImageFont.truetype(job["font_path"], int(job["font_size"]))
            lines = job["text"].splitlines() or [job["text"]]
            w = max(220, max(len(ln) for ln in lines) * int(job["font_size"] * 0.62) + job["pad_x"] * 2)
            h = max(64, len(lines) * int(job["font_size"] * 1.55) + job["pad_y"] * 2)
            bg_rgb = tuple(int(c * 255) for c in job["bg"])
            fg_rgb = tuple(int(c * 255) for c in job["fg"])
            im = Image.new("RGB", (w, h), bg_rgb)
            dr = ImageDraw.Draw(im)
            dr.multiline_text((job["pad_x"], job["pad_y"]), job["text"], font=fnt, fill=fg_rgb, spacing=int(job["line_spacing"]))
            im.save(job["out_path"], format="PNG")

    labels_records = []
    sft_records = []
    pq_rows = {"id": [], "image_bytes": [], "text": [], "markdown": [], "doc_type": [], "font_family": [], "width": [], "height": [], "sha256": [], "license": []}

    for item_id, sample, font_choice, raw_png, final_jpg in specs:
        if not raw_png.exists():
            continue
        w, h = _augment_ocr_image(raw_png, sample["paper"], rng, final_jpg)
        raw_png.unlink(missing_ok=True)
        img_bytes = final_jpg.read_bytes()
        sha = hashlib.sha256(img_bytes).hexdigest()
        rel_img = final_jpg.relative_to(staging).as_posix()

        rec = {
            "id": item_id,
            "category": "thai_ocr",
            "doc_type": sample["doc_type"],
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
        pq_rows["doc_type"].append(sample["doc_type"])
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
        "images_dir": str(img_dir),
        "parquet_shard": pq_written,
        "labels_jsonl": str(labels_path),
        "vlm_sft_jsonl": str(sft_path),
    }


def _extract_parquet_image_bytes(val):
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    if isinstance(val, dict):
        b = val.get("bytes")
        if isinstance(b, (bytes, bytearray)):
            return bytes(b)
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


_THAI_ID_RE = re.compile(r"\b[1-8]\d{12}\b")
_THAI_PHONE_RE = re.compile(r"\b0[689]\d[- ]?\d{3}[- ]?\d{4}\b")


def _sanitize_ocr_text(txt_str):
    txt_str = txt_str or ""
    if cf is not None:
        txt_str = cf.redact(txt_str)
        if (
            cf.DISTILLATION_TAINT_RE.search(txt_str)
            or cf.CARD_CONTRADICTION_RE.search(txt_str)
            or cf.SFT_UNSAFE_CARD_RE.search(txt_str)
            or cf.SYNTHETIC_STUB_SLOP_RE.search(txt_str)
        ):
            return ""
    txt_str = _THAI_ID_RE.sub("[TH_ID_REDACTED]", txt_str)
    txt_str = _THAI_PHONE_RE.sub("[PHONE_REDACTED]", txt_str)
    return txt_str


def _sanitize_meta_row(meta_row):
    if not isinstance(meta_row, dict):
        return {}
    out = {}
    for k, v in meta_row.items():
        if isinstance(v, str):
            out[k] = _sanitize_ocr_text(v)
        else:
            out[k] = v
    return out


def _load_seen_image_shas(labels_file):
    seen = set()
    if labels_file.exists():
        try:
            for ln in labels_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                s = json.loads(ln).get("image_sha256")
                if s:
                    seen.add(s)
        except Exception:
            pass
    return seen


def harvest_real_thai_ocr(staging_dir=None, max_datasets_per_run=12):
    """Download progressive shards/images of verified real Thai OCR & Handwriting datasets."""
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
    state_path = staging / "state" / "ocr_harvest_state.json"
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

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
        done_set = set(ds_state.get("completed_files") or [])

        try:
            meta = json.loads(_http_bytes(f"https://huggingface.co/api/datasets/{ds}", headers=hdrs, timeout=15).decode("utf-8", "replace"))
            siblings = [s.get("rfilename", "") for s in (meta.get("siblings") or []) if s.get("rfilename")]
        except Exception as e:
            per_ds_report.append({"dataset": ds, "error": str(e)[:160]})
            continue

        lic_ok, live_bucket, lic_reason = _verify_ocr_dataset_meta(ds, bucket, lic, meta)
        if not lic_ok:
            per_ds_report.append({"dataset": ds, "skipped_license_gate": f"{live_bucket}: {lic_reason[:140]}"})
            continue

        seen_shas = _load_seen_image_shas(out_root / "labels.jsonl")

        if spec["kind"] == "parquet_images":
            pq_files = [f for f in siblings if f.endswith(".parquet") and f not in done_set]
            batch_files = pq_files[: int(spec.get("max_shards_per_cycle", 2))]
            ds_rows_added = 0
            ds_imgs_extracted = 0
            for rf in batch_files:
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(rf)
                local_pq = out_root / "parquet" / rf.replace("/", "_")
                local_pq.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if local_pq.exists() and local_pq.stat().st_size > 1024 and (out_root / "labels.jsonl").exists():
                        done_set.add(rf)
                        continue
                    if not local_pq.exists() or local_pq.stat().st_size == 0:
                        try:
                            import tempfile as _tempfile
                            from huggingface_hub import hf_hub_download
                            _ocr_cache = _tempfile.mkdtemp(prefix="hf_ocr_cache_")
                            try:
                                dl_cached = hf_hub_download(repo_id=ds, filename=rf, repo_type="dataset", token=tok or None, cache_dir=_ocr_cache)
                                shutil.copyfile(dl_cached, local_pq)
                            finally:
                                shutil.rmtree(_ocr_cache, ignore_errors=True)
                        except Exception:
                            raw_bytes = _http_bytes(dl_url, headers=hdrs, timeout=120)
                            local_pq.write_bytes(raw_bytes)
                    pf = pq.ParquetFile(local_pq)
                    sample_limit = int(spec.get("extract_png_samples_per_shard", 30))
                    sample_dir = out_root / "sample_images" / local_pq.stem
                    sample_dir.mkdir(parents=True, exist_ok=True)

                    labels_batch = []
                    sft_batch = []
                    row_idx = 0
                    for rg_idx in range(pf.num_row_groups):
                        tbl = pf.read_row_group(rg_idx)
                        cols = set(tbl.column_names)
                        rows_py = tbl.to_pylist()
                        for row in rows_py:
                            img_b = _extract_parquet_image_bytes(row.get("image"))
                            txt_val = (
                                row.get("text")
                                or row.get("ocr_text")
                                or row.get("transcription")
                                or row.get("ground_truth")
                                or row.get("embedded_text_preview")
                                or row.get("question")
                                or row.get("title")
                                or ""
                            )
                            txt_str = _sanitize_ocr_text(str(txt_val).strip())
                            sha = hashlib.sha256(img_b).hexdigest() if img_b else ""
                            if sha and sha in seen_shas:
                                row_idx += 1
                                continue
                            if sha:
                                seen_shas.add(sha)
                            saved_img_rel = None
                            if img_b and ds_imgs_extracted < sample_limit:
                                ext = ".png" if img_b[:4] == b"\x89PNG" else ".jpg"
                                img_file = sample_dir / f"r{row_idx:05d}{ext}"
                                img_file.write_bytes(img_b)
                                saved_img_rel = img_file.relative_to(staging).as_posix()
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
                            if bucket == "free_commercial" and len(txt_str) >= 2 and sha:
                                sft_batch.append({
                                    "id": f"real-ocr:{ds}:{local_pq.stem}:{row_idx}",
                                    "category": "thai_ocr",
                                    "source": ds,
                                    "license": lic,
                                    "parquet_shard": local_pq.relative_to(staging).as_posix(),
                                    "row_index": row_idx,
                                    "image_sha256": sha,
                                    "messages": [
                                        {"role": "user", "content": f"<parquet_image:{local_pq.name}#{row_idx}>\nอ่านข้อความภาษาไทยจากภาพลายมือ/เอกสารนี้ให้ถูกต้อง"},
                                        {"role": "assistant", "content": txt_str[:2000]},
                                    ],
                                })
                            row_idx += 1

                    with open(out_root / "labels.jsonl", "a", encoding="utf-8") as lf:
                        for r in labels_batch:
                            lf.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if sft_batch:
                        sft_out = staging / "finetune" / "thai_ocr" / "real_handwriting_ocr_sft.jsonl"
                        sft_out.parent.mkdir(parents=True, exist_ok=True)
                        with open(sft_out, "a", encoding="utf-8") as sf:
                            for r in sft_batch[:500]:
                                sf.write(json.dumps(r, ensure_ascii=False) + "\n")

                    done_set.add(rf)
                    ds_rows_added += row_idx
                    total_new_labels += row_idx
                    total_new_shards += 1
                except Exception as e:
                    per_ds_report.append({"dataset": ds, "shard": rf, "error": str(e)[:160]})

            ds_state["completed_files"] = sorted(done_set)
            ds_state["total_rows"] = int(ds_state.get("total_rows", 0)) + ds_rows_added
            per_ds_report.append({
                "dataset": ds,
                "bucket": bucket,
                "new_shards": len(batch_files),
                "remaining_shards": max(0, len(pq_files) - len(batch_files)),
                "rows_indexed": ds_rows_added,
                "sample_images_extracted": ds_imgs_extracted,
            })

        elif spec["kind"] == "raw_images_repo":
            # Download any new metadata files first, then index all cached metadata files
            meta_files = [f for f in siblings if f.endswith(("metadata.jsonl", "metadata.csv", ".jsonl", ".csv")) and f not in done_set]
            meta_dir = out_root / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            for mf in meta_files[:6]:
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(mf)
                local_mf = meta_dir / mf.replace("/", "__")
                try:
                    raw_b = _http_bytes(dl_url, headers=hdrs, timeout=45)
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

            img_files = [f for f in siblings if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and f not in done_set]
            batch_imgs = img_files[: int(spec.get("max_images_per_cycle", 150))]
            dl_ok = 0
            new_labels = []
            from concurrent.futures import ThreadPoolExecutor

            def _fetch_img_bytes(imf):
                dl_url = f"https://huggingface.co/datasets/{ds}/resolve/main/" + urllib.parse.quote(imf)
                return imf, _http_bytes(dl_url, headers=hdrs, timeout=25)

            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [pool.submit(_fetch_img_bytes, imf) for imf in batch_imgs]
                for fut in futs:
                    try:
                        imf, img_b = fut.result()
                        img_sha = hashlib.sha256(img_b).hexdigest()
                        done_set.add(imf)
                        if img_sha in seen_shas:
                            continue
                        seen_shas.add(img_sha)
                        local_im = out_root / "images" / imf.replace("/", "__")
                        local_im.parent.mkdir(parents=True, exist_ok=True)
                        local_im.write_bytes(img_b)
                        dl_ok += 1
                        total_new_images += 1
                        meta_row = _sanitize_meta_row(label_lookup.get(Path(imf).name, {}))
                        new_labels.append({
                            "id": f"{ds}:{imf}",
                            "dataset": ds,
                            "image_path": local_im.relative_to(staging).as_posix(),
                            "image_sha256": img_sha,
                            "license": lic,
                            "license_bucket": bucket,
                            "ground_truth": meta_row,
                        })
                    except Exception:
                        continue
            if new_labels:
                with open(out_root / "labels.jsonl", "a", encoding="utf-8") as lf:
                    for r in new_labels:
                        lf.write(json.dumps(r, ensure_ascii=False) + "\n")
                total_new_labels += len(new_labels)

            ds_state["completed_files"] = sorted(done_set)
            ds_state["total_rows"] = int(ds_state.get("total_rows", 0)) + dl_ok
            per_ds_report.append({
                "dataset": ds,
                "bucket": bucket,
                "downloaded_images": dl_ok,
                "remaining_images": max(0, len(img_files) - len(batch_imgs)),
            })

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "new_parquet_shards": total_new_shards,
        "new_image_files": total_new_images,
        "new_labeled_rows": total_new_labels,
        "datasets": per_ds_report,
    }


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Thai OCR & Handwriting Real Downloader + CoreText Synthetic Forge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s_syn = sub.add_parser("synth", help="Generate CC0 synthetic Thai handwriting/receipts/forms/tables")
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
