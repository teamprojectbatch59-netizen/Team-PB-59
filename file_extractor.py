"""Universal file-reading and text-extraction engine for Hybim AI.

Supports:
- Raster images (detected by extension or Pillow magic bytes)
- PDF documents (text + metadata + embedded-image fallback for scanned PDFs)
- Microsoft Office (.docx, .docm, .pptx, .pptm, .xlsx, .xlsm, legacy .doc/.xls/.ppt)
- OpenDocument (.odt, .ods, .odp)
- Rich Text (.rtf), Ebooks (.epub), Emails (.eml), Property Lists (.plist)
- Archives (.zip, .tar, .tar.gz, .tgz, .tar.bz2, .tar.xz, .gz) with zip-bomb protection
- Databases (.sqlite, .sqlite3, .db) — schema + sample rows
- Scientific/Tabular (.ipynb, .npy, .npz, .parquet, .csv, .tsv)
- Any text, code, config, markup, or extensionless file (auto-detected encoding)
- Audio/Media & unknown binary files (magic-byte signature, metadata, strings, hex header)
"""

from __future__ import annotations

import base64
import bz2
import codecs
from collections import OrderedDict
import email
from email import policy as email_policy
import gzip
import hashlib
import html
from html.parser import HTMLParser
import io
from itertools import islice
import json
import lzma
import math
import mimetypes
import os
from pathlib import Path
import plistlib
import posixpath
import re
import sqlite3
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import warnings
import wave
import xml.etree.ElementTree as ET
import zipfile


class ExtractionSecurityError(ValueError):
    """Raised when file extraction is blocked due to a security policy or resource limit."""
    pass

DOCUMENT_OCR_VERSION = 2
DOCUMENT_OCR_EXTS = {".doc", ".docx", ".docm", ".pdf", ".ppt", ".pptx", ".pptm"}

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff",
    ".ico", ".ppm", ".pgm", ".pbm", ".tga", ".qoi", ".dds", ".pcx", ".dib",
    ".jfif", ".pjpeg", ".pjp", ".avif", ".heic", ".heif",
}

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".ndjson",
    ".log", ".xml", ".xsl", ".xslt", ".xsd", ".svg", ".yaml", ".yml", ".ini", ".cfg",
    ".conf", ".toml", ".env", ".properties", ".sql", ".graphql", ".gql", ".proto",
    ".html", ".htm", ".xhtml", ".css", ".scss", ".sass", ".less",
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts", ".vue", ".svelte",
    ".py", ".pyi", ".pyw", ".rb", ".go", ".rs", ".java", ".kt", ".kts", ".scala",
    ".swift", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".cs", ".fs", ".vb",
    ".php", ".pl", ".pm", ".lua", ".dart", ".zig", ".nim", ".cr", ".ex", ".exs",
    ".erl", ".hrl", ".hs", ".clj", ".cljs", ".ml", ".mli", ".jl", ".r", ".m",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".psm1", ".bat", ".cmd",
    ".dockerfile", ".makefile", ".cmake", ".gradle", ".tf", ".tfvars", ".hcl",
    ".tex", ".bib", ".cls", ".sty", ".org", ".adoc", ".asciidoc",
    ".diff", ".patch", ".srt", ".vtt", ".ics", ".vcf", ".gitignore", ".gitattributes",
    ".editorconfig", ".npmrc", ".eslintrc", ".prettierrc", ".htaccess",
    ".asm", ".s", ".v", ".sv", ".vhd", ".vhdl", ".awk", ".sed",
}

TEXT_FILENAMES = {
    "dockerfile", "makefile", "gnumakefile", "cmakelists.txt", "jenkinsfile",
    "vagrantfile", "procfile", "gemfile", "rakefile", "pipfile", "brewfile",
    "readme", "license", "licence", "copying", "authors", "changelog", "notice",
    "todo", "hosts", "fstab",
}

_ARCHIVE_MAX_ENTRIES = 200
_ARCHIVE_MAX_FILES_READ = 30
_ARCHIVE_MAX_SINGLE_BYTES = 2 * 1024 * 1024
_ARCHIVE_MAX_TOTAL_BYTES = 6 * 1024 * 1024
_ARCHIVE_MAX_FILE_CHARS = 16000
_ZIP_CONTAINER_MAX_SINGLE_BYTES = 64 * 1024 * 1024
_ZIP_CONTAINER_MAX_TOTAL_BYTES = 256 * 1024 * 1024
_ZIP_BOMB_MAX_RATIO = 100
_ZIP_RATIO_MIN_SINGLE_BYTES = 2 * 1024 * 1024
_ZIP_RATIO_MIN_TOTAL_BYTES = 4 * 1024 * 1024
_OFFICE_XML_MAX_BYTES = 16 * 1024 * 1024
_OFFICE_MEDIA_MAX_BYTES = 16 * 1024 * 1024
_OCR_MAX_EMBEDDED_IMAGES = 16
_OCR_MAX_PDF_IMAGES = 30
_OCR_MAX_PDF_RENDER_PAGES = 25
_OCR_MAX_FRAMES_PER_IMAGE = 8
_OCR_MIN_EMBEDDED_BYTES = 1024
_OCR_CACHE_MAX_ENTRIES = 256

_RAPIDOCR_LOCK = threading.Lock()
_RAPIDOCR_ENGINE = None
_RAPIDOCR_INIT_FAILED = False
_OCR_CACHE_LOCK = threading.Lock()
_OCR_RESULT_CACHE: OrderedDict[str, tuple[str, str, float]] = OrderedDict()

_MAGIC_SIGNATURES: list[tuple[bytes, str]] = [
    (b"%PDF-", "PDF document"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF87a", "GIF image"),
    (b"GIF89a", "GIF image"),
    (b"PK\x03\x04", "ZIP / OOXML / JAR / APK archive"),
    (b"Rar!\x1a\x07", "RAR archive"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x1f\x8b\x08", "GZIP compressed data"),
    (b"BZh", "BZIP2 compressed data"),
    (b"\xfd7zXZ\x00", "XZ compressed data"),
    (b"\x7fELF", "ELF executable / shared object"),
    (b"MZ", "Windows PE executable / DLL"),
    (b"\xca\xfe\xba\xbe", "Java class / Mach-O universal binary"),
    (b"\x00asm", "WebAssembly binary (.wasm)"),
    (b"SQLite format 3\x00", "SQLite 3 database"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "Microsoft OLE2 Compound Document (.doc/.xls/.ppt/.msg)"),
    (b"ID3", "MP3 audio (ID3)"),
    (b"fLaC", "FLAC audio"),
    (b"OggS", "Ogg container (audio/video)"),
    (b"RIFF", "RIFF container (WAV/AVI/WebP)"),
    (b"\x1a\x45\xdf\xa3", "Matroska / WebM media"),
    (b"\x93NUMPY", "NumPy array (.npy)"),
    (b"PAR1", "Apache Parquet columnar data"),
    (b"bplist00", "Apple Binary Property List"),
    (b"{\\rtf", "Rich Text Format (RTF)"),
]


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text converter."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
    _BLOCK_TAGS = {
        "p", "div", "section", "article", "header", "footer", "main", "aside",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "hr", "blockquote", "pre",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0:
            if low in self._BLOCK_TAGS:
                self._parts.append("\n")
            elif low in ("td", "th"):
                self._parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for line in lines:
            if not line:
                blank_run += 1
                if blank_run <= 1:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(line)
        return "\n".join(cleaned).strip()


def html_to_text(html_str: str) -> str:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(html_str)
        parser.close()
    except Exception:
        return re.sub(r"<[^>]+>", " ", html_str).strip()
    return parser.get_text()


def decode_text(data: bytes) -> str:
    """Decode bytes into text using BOM, UTF-8, charset-normalizer, or fallback."""
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        try:
            return data.decode("utf-32")
        except UnicodeDecodeError:
            pass
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(data[:65536]).best()
        if best is not None and best.encoding:
            return data.decode(best.encoding, errors="replace")
    except Exception:
        pass
    for encoding in ("cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def is_probably_text(data: bytes, sample_size: int = 8192) -> bool:
    """Heuristic to check whether arbitrary bytes represent readable text."""
    if not data:
        return False
    sample = data[:sample_size]
    is_complete = len(data) <= sample_size
    # UTF-32 with BOM is text even though it contains NUL bytes.
    if sample.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        try:
            decoded = codecs.getincrementaldecoder("utf-32")().decode(sample, final=is_complete)
            printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
            return len(decoded) > 0 and (printable / len(decoded)) >= 0.85
        except UnicodeDecodeError:
            return False
    # UTF-16 with BOM is text even though it contains NUL bytes.
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            decoded = codecs.getincrementaldecoder("utf-16")().decode(sample, final=is_complete)
            printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
            return len(decoded) > 0 and (printable / len(decoded)) >= 0.85
        except UnicodeDecodeError:
            return False
    if b"\x00" in sample:
        return False
    try:
        decoded = codecs.getincrementaldecoder("utf-8")().decode(sample, final=is_complete)
        printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
        return len(decoded) > 0 and (printable / len(decoded)) >= 0.85
    except UnicodeDecodeError:
        pass
    # Fall back to single-byte printable ratio
    text_bytes = sum(1 for b in sample if b in (9, 10, 13) or 32 <= b <= 126 or b >= 160)
    return (text_bytes / len(sample)) >= 0.88


def is_raster_image(name: str, data: bytes) -> bool:
    """Return True if the file is a raster image Pillow can decode."""
    ext = Path(name).suffix.lower()
    if ext == ".svg" or not data or len(data) < 8:
        return False
    is_known_ext = ext in IMAGE_EXTS
    has_magic = (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or data.startswith((b"GIF87a", b"GIF89a"))
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
        or data.startswith(b"BM")
    )
    if not is_known_ext and not has_magic:
        return False
    try:
        from PIL import Image

        if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS > _MAX_IMAGE_PIXELS:
            Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
        with Image.open(io.BytesIO(data)) as img:
            if (img.width or 0) * (img.height or 0) > _MAX_IMAGE_PIXELS:
                return True
            img.verify()
        return True
    except Exception as exc:
        try:
            from PIL import Image as _PILImage

            if isinstance(exc, (_PILImage.DecompressionBombError, _PILImage.DecompressionBombWarning)):
                return True
        except Exception:
            pass
        return False


def detect_magic_type(data: bytes, name: str = "") -> str:
    for sig, label in _MAGIC_SIGNATURES:
        if data.startswith(sig):
            if sig == b"RIFF" and len(data) >= 12:
                sub = data[8:12]
                if sub == b"WAVE":
                    return "WAV audio"
                if sub == b"AVI ":
                    return "AVI video"
                if sub == b"WEBP":
                    return "WebP image"
            return label
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12].decode("ascii", errors="ignore").strip()
        return f"ISO Base Media / MP4 / M4A ({brand or 'ftyp'})"
    mime, _ = mimetypes.guess_type(name)
    return mime or "Binary data"


# --------------------------------------------------------------------------- #
# Offline Image OCR & Embedded Metadata Extraction                            #
# --------------------------------------------------------------------------- #

_WINRT_OCR_SCRIPT = r"""
param([string]$ManifestPath)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $ocrEngine) {
    $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($langs.Count -gt 0) {
        $ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0])
    }
}
$paths = @(Get-Content -Raw -Encoding UTF8 -LiteralPath $ManifestPath | ConvertFrom-Json)
$results = New-Object System.Collections.ArrayList
foreach ($p in $paths) {
    if ($null -eq $ocrEngine -or -not (Test-Path -LiteralPath $p)) {
        [void]$results.Add(@())
        continue
    }
    $fs = $null
    $stream = $null
    $bitmap = $null
    try {
        $fs = [System.IO.File]::OpenRead($p)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocrRes = Await ($ocrEngine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $lines = New-Object System.Collections.ArrayList
        foreach ($line in $ocrRes.Lines) {
            $minX = [double]::MaxValue
            $maxR = 0.0
            $minY = [double]::MaxValue
            $maxB = 0.0
            foreach ($w in $line.Words) {
                $r = $w.BoundingRect
                if ($r.X -lt $minX) { $minX = $r.X }
                if (($r.X + $r.Width) -gt $maxR) { $maxR = $r.X + $r.Width }
                if ($r.Y -lt $minY) { $minY = $r.Y }
                if (($r.Y + $r.Height) -gt $maxB) { $maxB = $r.Y + $r.Height }
            }
            if ($minX -eq [double]::MaxValue) { $minX = 0.0; $minY = 0.0 }
            [void]$lines.Add([PSCustomObject]@{
                text   = $line.Text
                x      = [math]::Round($minX, 1)
                right  = [math]::Round($maxR, 1)
                y      = [math]::Round($minY, 1)
                bottom = [math]::Round($maxB, 1)
            })
        }
        [void]$results.Add($lines)
    } catch {
        [void]$results.Add(@())
    } finally {
        if ($null -ne $bitmap) { $bitmap.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
        if ($null -ne $fs) { $fs.Dispose() }
    }
}
Write-Output "__WINRT_OCR_JSON__"
ConvertTo-Json -InputObject $results -Depth 6 -Compress
"""

_IMAGE_META_SKIP_KEYS = frozenset({
    "icc_profile", "exif", "dpi", "jfif", "jfif_version", "jfif_unit", "jfif_density",
    "gamma", "chromaticity", "transparency", "background", "compression", "progressive",
    "loop", "duration", "photoshop", "adobe", "adobe_transform", "xmp", "aspect",
    "interlace", "srgb", "tiles", "version", "extension",
})

_EXIF_TEXT_TAGS: dict[int, str] = {
    270: "ImageDescription",
    315: "Artist",
    33432: "Copyright",
    37510: "UserComment",
    40091: "XPTitle",
    40092: "XPComment",
    40093: "XPAuthor",
    40094: "XPKeywords",
    40095: "XPSubject",
}


def extract_image_metadata_text(data: bytes) -> str:
    """Extract readable text metadata (PNG text chunks, JPEG comments, EXIF descriptions/comments)."""
    try:
        from PIL import Image
    except Exception:
        return ""

    entries: list[str] = []
    seen: set[str] = set()

    def _add(label: str, raw_val) -> None:
        if raw_val is None:
            return
        if isinstance(raw_val, bytes):
            # EXIF UserComment often begins with b"ASCII\x00\x00\x00" or b"UNICODE\x00"
            payload = raw_val
            if payload.startswith(b"ASCII\x00\x00\x00"):
                text = payload[8:].decode("utf-8", errors="ignore")
            elif payload.startswith(b"UNICODE\x00"):
                text = payload[8:].decode("utf-16", errors="ignore")
            elif label.startswith("XP"):
                text = payload.decode("utf-16le", errors="ignore")
            else:
                if not is_probably_text(payload):
                    return
                text = decode_text(payload)
        elif isinstance(raw_val, str):
            text = raw_val
        else:
            return
        cleaned = text.replace("\x00", "").strip()
        if len(cleaned) < 4:
            return
        # Ignore benign software generator strings (e.g. "Pillow", "Adobe Photoshop") unless lengthy
        if label.lower() == "software" and len(cleaned) < 40 and "\n" not in cleaned:
            return
        key = f"{label.lower()}::{cleaned}"
        if key not in seen:
            seen.add(key)
            entries.append(f"{label}: {cleaned[:4000]}")

    try:
        if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS > _MAX_IMAGE_PIXELS:
            Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
        with Image.open(io.BytesIO(data)) as img:
            info = getattr(img, "info", None)
            if isinstance(info, dict):
                for k, v in info.items():
                    k_str = str(k).strip()
                    if not k_str or k_str.lower() in _IMAGE_META_SKIP_KEYS:
                        continue
                    _add(k_str, v)
            try:
                exif = img.getexif()
                if exif:
                    ifds = [exif]
                    try:
                        exif_sub = exif.get_ifd(0x8769)
                        if exif_sub:
                            ifds.append(exif_sub)
                    except Exception:
                        pass
                    for ifd in ifds:
                        for tag_id, label in _EXIF_TEXT_TAGS.items():
                            val = ifd.get(tag_id)
                            if val is not None:
                                _add(label, val)
            except Exception:
                pass
    except Exception:
        return ""

    return "\n".join(entries).strip()


def _flatten_alpha_for_ocr(frame):
    """Flatten transparent images onto a high-contrast background (dark if foreground is light, else white)."""
    from PIL import Image, ImageStat

    rgba = frame.convert("RGBA")
    alpha = rgba.split()[3]
    # Check average luminance of opaque pixels to avoid white text disappearing onto a white background
    opaque_mask = alpha.point(lambda a: 255 if a > 32 else 0)
    bg_color = (255, 255, 255)
    try:
        lum = ImageStat.Stat(rgba.convert("L"), mask=opaque_mask).mean[0]
        if lum > 215.0:
            bg_color = (18, 18, 22)
    except Exception:
        pass
    bg = Image.new("RGB", rgba.size, bg_color)
    bg.paste(rgba, mask=alpha)
    return bg


def _add_ocr_quiet_zone(frame, pad: int = 16):
    """Add a small border around the image so text touching the edges is not clipped by text detectors."""
    from PIL import ImageOps

    w, h = frame.size
    if w < 16 or h < 16:
        return frame
    # Sample corner pixels to pick a matching border color (avoids harsh artificial edge box)
    try:
        corners = [
            frame.getpixel((0, 0)),
            frame.getpixel((w - 1, 0)),
            frame.getpixel((0, h - 1)),
            frame.getpixel((w - 1, h - 1)),
        ]
        fill = tuple(int(round(sum(c[i] for c in corners) / 4.0)) for i in range(3))
    except Exception:
        fill = (255, 255, 255)
    return ImageOps.expand(frame, border=pad, fill=fill)


def _is_dark_background(frame) -> bool:
    """Detect dark-mode screenshots or inverted light-on-dark images."""
    from PIL import ImageStat

    try:
        gray = frame.convert("L")
        median_lum = ImageStat.Stat(gray).median[0]
        return median_lum < 95
    except Exception:
        return False


def _build_enhanced_ocr_png(png_bytes: bytes, *, invert: bool = False, rotate_deg: int = 0) -> bytes:
    """Create an enhanced PNG variant (autocontrast, sharpening, optional inversion/rotation) for retry passes."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    with Image.open(io.BytesIO(png_bytes)) as src:
        img = src.convert("RGB")
        if rotate_deg in (90, 180, 270):
            img = img.rotate(rotate_deg, expand=True)
        if invert:
            img = ImageOps.invert(img)
        gray = img.convert("L")
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = gray.filter(ImageFilter.UnsharpMask(radius=1.4, percent=140, threshold=3))
        enhanced = ImageEnhance.Contrast(gray.convert("RGB")).enhance(1.25)
        buf = io.BytesIO()
        enhanced.save(buf, format="PNG")
        return buf.getvalue()


def _build_binarized_ocr_png(png_bytes: bytes, *, invert: bool = False) -> bytes:
    """Illumination-normalized adaptive binarization for shadowed photos, uneven scans, and watermarked pages."""
    from PIL import Image, ImageFilter, ImageOps

    with Image.open(io.BytesIO(png_bytes)) as src:
        img = src.convert("RGB")
        if invert:
            img = ImageOps.invert(img)
        gray = img.convert("L")
        # Estimate local illumination background with a wide Gaussian blur and divide it out
        blur_radius = max(12.0, min(42.0, min(gray.size) / 28.0))
        bg = gray.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        try:
            import numpy as np

            g_arr = np.asarray(gray, dtype=np.float32)
            bg_arr = np.maximum(np.asarray(bg, dtype=np.float32), 1.0)
            norm = np.clip((g_arr / bg_arr) * 245.0, 0.0, 255.0)
            # Soft adaptive threshold: keep crisp dark ink while pushing uneven background to clean white
            p20 = float(np.percentile(norm, 20))
            p80 = float(np.percentile(norm, 80))
            span = max(12.0, p80 - p20)
            stretched = np.clip((norm - (p20 - span * 0.15)) * (255.0 / (span * 1.15)), 0.0, 255.0)
            out_img = Image.fromarray(stretched.astype(np.uint8), mode="L").convert("RGB")
        except Exception:
            out_img = ImageOps.autocontrast(gray, cutoff=2).convert("RGB")

        out_img = out_img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return buf.getvalue()


def _estimate_skew_angle_from_boxes(boxes: list) -> float:
    """Estimate median text-line skew angle in degrees from RapidOCR 4-point quad polygons."""
    angles: list[float] = []
    for box in boxes:
        try:
            if not box or len(box) < 2:
                continue
            p0, p1 = box[0], box[1]
            dx = float(p1[0]) - float(p0[0])
            dy = float(p1[1]) - float(p0[1])
            seg_len = math.hypot(dx, dy)
            if seg_len < 24.0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            if -25.0 <= angle <= 25.0:
                angles.append(angle)
        except Exception:
            continue
    if len(angles) < 2:
        return 0.0
    return float(statistics.median(angles))


def _deskew_ocr_png(png_bytes: bytes, angle_deg: float) -> bytes:
    """Rotate a slightly tilted image back to horizontal with a clean corner-matched fill."""
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as src:
        img = src.convert("RGB")
        w, h = img.size
        try:
            corners = [
                img.getpixel((0, 0)),
                img.getpixel((w - 1, 0)),
                img.getpixel((0, h - 1)),
                img.getpixel((w - 1, h - 1)),
            ]
            fill = tuple(int(round(sum(c[i] for c in corners) / 4.0)) for i in range(3))
        except Exception:
            fill = (255, 255, 255)
        rotated = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)
        buf = io.BytesIO()
        rotated.save(buf, format="PNG")
        return buf.getvalue()


_MAX_IMAGE_PIXELS = 36_000_000


def _prepare_ocr_png_frames(img_bytes: bytes, max_frames: int = _OCR_MAX_FRAMES_PER_IMAGE) -> list[bytes]:
    """Normalize any Pillow-supported image (incl. multi-page TIFF / animated GIF) into sharp RGB PNG frames."""
    try:
        from PIL import Image, ImageOps
    except Exception:
        return []

    safe_pil_limit = max(1, _MAX_IMAGE_PIXELS // 2)
    if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS > safe_pil_limit:
        Image.MAX_IMAGE_PIXELS = safe_pil_limit

    frames_png: list[bytes] = []
    try:
        with Image.open(io.BytesIO(img_bytes)) as src:
            if (src.width or 0) * (src.height or 0) > _MAX_IMAGE_PIXELS:
                raise ExtractionSecurityError("Image pixel dimensions exceed safe processing limit.")
            total_frames = max(1, int(getattr(src, "n_frames", 1) or 1))
            if total_frames <= max_frames:
                indices = list(range(total_frames))
            else:
                # Sample evenly across animated GIFs/WebPs while always including first and last frames
                fmt_name = str(getattr(src, "format", "") or "").upper()
                if fmt_name in ("TIFF", "TIF"):
                    indices = list(range(min(total_frames, max_frames)))
                else:
                    step = (total_frames - 1) / max(1, max_frames - 1)
                    indices = sorted({int(round(i * step)) for i in range(max_frames)})

            target_set = set(indices)
            # GIF delta/disposal frames require sequential stepping from frame 0.
            walk_order = (
                range(max(indices) + 1)
                if (total_frames > 1 and str(getattr(src, "format", "") or "").upper() == "GIF")
                else indices
            )
            for idx in walk_order:
                try:
                    if total_frames > 1:
                        src.seek(idx)
                        if (src.width or 0) * (src.height or 0) > _MAX_IMAGE_PIXELS:
                            raise ExtractionSecurityError("Image pixel dimensions exceed safe processing limit.")
                    if idx not in target_set:
                        continue
                    # Downscale huge frames before EXIF transpose and alpha flattening to prevent OOM bombs.
                    work = src.copy()
                    if max(work.size) > 3200:
                        work.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
                    frame = ImageOps.exif_transpose(work)
                    if frame.mode in ("RGBA", "LA", "PA", "RGBa") or (frame.mode == "P" and "transparency" in frame.info):
                        frame = _flatten_alpha_for_ocr(frame)
                    elif frame.mode != "RGB":
                        frame = frame.convert("RGB")
                    else:
                        frame = frame.copy()

                    w, h = frame.size
                    if w < 2 or h < 2:
                        continue
                    # Upscale small screenshots / cropped snippets / narrow banners so fine text reads crisply
                    if min(w, h) < 900 and max(w, h) < 2000:
                        scale = min(2.5, 2200.0 / max(w, h))
                        if scale > 1.15:
                            frame = frame.resize(
                                (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
                                Image.Resampling.LANCZOS,
                            )
                    elif max(w, h) > 3200:
                        frame.thumbnail((3200, 3200), Image.Resampling.LANCZOS)

                    frame = _add_ocr_quiet_zone(frame, pad=16)
                    buf = io.BytesIO()
                    frame.save(buf, format="PNG", compress_level=1)
                    frames_png.append(buf.getvalue())
                except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                    raise ExtractionSecurityError("Image pixel dimensions exceed safe processing limit.") from exc
                except Exception as exc:
                    if _is_security_or_limit_error(exc):
                        raise
                    continue
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ExtractionSecurityError("Image pixel dimensions exceed safe processing limit.") from exc
    except Exception as exc:
        if _is_security_or_limit_error(exc):
            raise
        return []
    return frames_png


def _split_two_column_blocks(valid: list[dict]) -> list[list[dict]]:
    """Detect clean two-column prose layouts and order left column before right column."""
    if len(valid) < 8:
        return [valid]
    min_x = min(item["x"] for item in valid)
    max_r = max(item["right"] for item in valid)
    page_w = max_r - min_x
    if page_w < 360.0:
        return [valid]

    mid_x = min_x + page_w * 0.5
    gutter_margin = page_w * 0.04
    left_only = [it for it in valid if it["right"] <= mid_x - gutter_margin]
    right_only = [it for it in valid if it["x"] >= mid_x + gutter_margin]
    spanning = [it for it in valid if it not in left_only and it not in right_only]

    # Only treat as a two-column document when both columns have multi-line prose blocks
    # and very few lines cross the center gutter.
    if (
        len(left_only) >= 4
        and len(right_only) >= 4
        and len(spanning) <= max(2, len(valid) // 6)
    ):
        left_avg_len = sum(len(it["text"]) for it in left_only) / len(left_only)
        right_avg_len = sum(len(it["text"]) for it in right_only) / len(right_only)
        # Tables have short cells; prose columns have longer wrapped lines.
        if left_avg_len >= 22.0 and right_avg_len >= 22.0:
            col_top = min(min(it["y"] for it in left_only), min(it["y"] for it in right_only))
            col_bot = max(max(it["bottom"] for it in left_only), max(it["bottom"] for it in right_only))
            header = [it for it in spanning if it["bottom"] <= col_top + 12.0]
            footer = [it for it in spanning if it["y"] >= col_bot - 12.0]
            middle_span = [it for it in spanning if it not in header and it not in footer]
            if not middle_span:
                groups: list[list[dict]] = []
                if header:
                    groups.append(header)
                groups.append(left_only)
                groups.append(right_only)
                if footer:
                    groups.append(footer)
                return groups
    return [valid]


def _reconstruct_ocr_block(valid: list[dict]) -> str:
    """Reconstruct reading order, table rows, and paragraphs for a single column/block of OCR boxes."""
    if not valid:
        return ""

    med_h = statistics.median(item["h"] for item in valid)
    valid_sorted = sorted(valid, key=lambda item: (item["y"], item["x"]))

    # Group OCR fragments sharing the same visual horizontal line (handles multi-column tables cleanly).
    rows: list[list[dict]] = []
    for item in valid_sorted:
        placed = False
        item_mid = (item["y"] + item["bottom"]) / 2.0
        for row in reversed(rows[-4:]):
            row_y = sum(r["y"] for r in row) / len(row)
            row_b = sum(r["bottom"] for r in row) / len(row)
            row_mid = (row_y + row_b) / 2.0
            row_h = max(med_h, sum(r["h"] for r in row) / len(row))
            if abs(item_mid - row_mid) <= row_h * 0.52:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    visual_lines: list[dict] = []
    for row in rows:
        row.sort(key=lambda r: r["x"])
        row_parts: list[str] = [row[0]["text"]]
        is_tabular = False
        for prev_cell, cur_cell in zip(row, row[1:]):
            h_gap = cur_cell["x"] - prev_cell["right"]
            if h_gap > med_h * 2.4:
                row_parts.append(" | ")
                is_tabular = True
            else:
                row_parts.append(" ")
            row_parts.append(cur_cell["text"])
        line_text = "".join(row_parts).strip()
        visual_lines.append({
            "text": line_text,
            "x": row[0]["x"],
            "y": min(r["y"] for r in row),
            "bottom": max(r["bottom"] for r in row),
            "h": max(med_h, sum(r["h"] for r in row) / len(row)),
            "tabular": is_tabular,
        })

    visual_lines.sort(key=lambda r: (r["y"], r["x"]))

    # Group visual lines into logical paragraphs using vertical spacing and punctuation cues.
    paragraphs: list[str] = []
    cur_para_lines: list[str] = []
    prev_line: dict | None = None

    for line in visual_lines:
        txt = line["text"]
        if prev_line is None:
            cur_para_lines = [txt]
            prev_line = line
            continue

        v_gap = line["y"] - prev_line["bottom"]
        ref_h = max(med_h, min(prev_line["h"], line["h"]))
        starts_bullet = bool(re.match(r"^(?:[-*•·▪]|\d+[.)]|[A-Za-z][.)])\s+", txt))
        prev_ends_sentence = prev_line["text"].endswith((".", "!", "?", ":"))

        if v_gap > ref_h * 1.15:
            paragraphs.append("\n".join(cur_para_lines).strip())
            cur_para_lines = [txt]
        elif prev_line["tabular"] or line["tabular"] or starts_bullet:
            # Keep table rows and bullet lists on distinct lines within the same block
            cur_para_lines.append(txt)
        elif prev_ends_sentence and v_gap > ref_h * 0.65:
            paragraphs.append("\n".join(cur_para_lines).strip())
            cur_para_lines = [txt]
        elif (
            len(prev_line["text"]) >= 28
            and not prev_line["text"].endswith((":", ";"))
            and abs(line["x"] - prev_line["x"]) <= ref_h * 3.0
        ):
            # Wrapped prose line inside the same paragraph: join smoothly with a space
            if cur_para_lines[-1].endswith("-") and txt and txt[0].islower():
                cur_para_lines[-1] = cur_para_lines[-1][:-1] + txt
            else:
                cur_para_lines[-1] = cur_para_lines[-1] + " " + txt
        else:
            cur_para_lines.append(txt)
        prev_line = line

    if cur_para_lines:
        paragraphs.append("\n".join(cur_para_lines).strip())

    cleaned = [p for p in paragraphs if p]
    return "\n\n".join(cleaned).strip()


def _reconstruct_ocr_paragraphs(lines_meta: list[dict]) -> str:
    """Reconstruct natural reading order, multi-column layouts, table rows, and paragraphs from OCR bounding boxes."""
    valid: list[dict] = []
    for item in lines_meta:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        x = float(item.get("x") or 0.0)
        y = float(item.get("y") or 0.0)
        bottom = float(item.get("bottom") or (y + 16.0))
        right = float(item.get("right") or (x + len(text) * 8.0))
        height = max(8.0, bottom - y)
        valid.append({"text": text, "x": x, "right": right, "y": y, "bottom": bottom, "h": height})

    if not valid:
        return ""

    blocks = _split_two_column_blocks(valid)
    rendered = [_reconstruct_ocr_block(block) for block in blocks]
    return "\n\n".join(part for part in rendered if part).strip()


def _get_rapidocr_engine():
    """Return a cached, thread-safe RapidOCR (PP-OCRv4 ONNX) engine instance, or None if unavailable."""
    global _RAPIDOCR_ENGINE, _RAPIDOCR_INIT_FAILED
    if _RAPIDOCR_ENGINE is not None:
        return _RAPIDOCR_ENGINE
    if _RAPIDOCR_INIT_FAILED:
        return None
    with _RAPIDOCR_LOCK:
        if _RAPIDOCR_ENGINE is not None:
            return _RAPIDOCR_ENGINE
        if _RAPIDOCR_INIT_FAILED:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            _RAPIDOCR_ENGINE = RapidOCR()
            return _RAPIDOCR_ENGINE
        except Exception:
            _RAPIDOCR_INIT_FAILED = True
            return None


_REVERSED_PCT_GARBLE_RE = re.compile(r"%\d{2}['.,]\d{2}")
_JAMMED_PCT_RE = re.compile(r"\d%\d")
_SPLIT_DEC_PCT_RE = re.compile(r"\b(\d{1,3})\.\s+(\d{1,2})%")


def normalize_ocr_text_spacing(text: str) -> str:
    """Clean common OCR spacing glitches in charts/tables (e.g., '98. 45%' -> '98.45%', '97.24%97.26%' -> '97.24% 97.26%')."""
    if not text:
        return ""
    cleaned = _SPLIT_DEC_PCT_RE.sub(r"\1.\2%", text)
    cleaned = re.sub(r"(?<=\d)%(?=\d)", "% ", cleaned)
    cleaned = re.sub(r"(?<=\d)%(?=[A-Za-z])", "% ", cleaned)
    return cleaned


def has_garbled_ocr_artifacts(text: str) -> bool:
    """Detect rotated/upside-down/garbled OCR artifacts (especially vertical bar-graph labels like \"%09'96\")."""
    if not text or not text.strip():
        return True
    if _REVERSED_PCT_GARBLE_RE.search(text):
        return True
    if len(_JAMMED_PCT_RE.findall(text)) >= 2:
        return True
    non_ws = [ch for ch in text if not ch.isspace()]
    if len(non_ws) >= 16:
        alnum = sum(1 for ch in non_ws if ch.isalnum())
        if (alnum / len(non_ws)) < 0.45:
            return True
    return False


def _ocr_quality_score(text: str, conf: float) -> float:
    """Score an OCR candidate by meaningful word/alnum yield, low noise ratio, and confidence."""
    if not text:
        return 0.0
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    alnum = sum(1 for ch in non_ws if ch.isalnum())
    if alnum == 0:
        return 0.0
    words = len(re.findall(r"[A-Za-z0-9]{2,}", text))
    alnum_ratio = alnum / len(non_ws)
    noise_factor = 0.65 + 0.35 * min(1.0, alnum_ratio / 0.72)
    garble_hits = len(_REVERSED_PCT_GARBLE_RE.findall(text))
    garble_penalty = max(0.35, 1.0 - 0.22 * garble_hits) if garble_hits else 1.0
    return (alnum + words * 2.5) * noise_factor * garble_penalty * max(0.25, min(1.0, conf))


_RAPIDOCR_INFERENCE_LOCK = threading.Lock()


def _rapidocr_single_png_detailed(engine, png_bytes: bytes) -> tuple[str, float, list]:
    """Run RapidOCR on a single PNG and return (reconstructed_text, avg_confidence, raw_boxes)."""
    try:
        with _RAPIDOCR_INFERENCE_LOCK:
            res, _ = engine(png_bytes)
    except Exception:
        return "", 0.0, []
    if not res:
        return "", 0.0, []

    lines_meta: list[dict] = []
    confs: list[float] = []
    raw_boxes: list = []
    for item in res:
        if not item or len(item) < 2:
            continue
        box = item[0]
        text = str(item[1] or "").strip()
        conf = float(item[2]) if len(item) >= 3 and item[2] is not None else 0.85
        if not text:
            continue
        # Drop ultra-low-confidence single-character noise
        if conf < 0.35 and len(text) <= 2:
            continue
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            raw_boxes.append(box)
        except Exception:
            x_min, x_max, y_min, y_max = 0.0, float(len(text) * 8), 0.0, 16.0
        lines_meta.append({
            "text": text,
            "x": x_min,
            "right": x_max,
            "y": y_min,
            "bottom": y_max,
        })
        confs.append(conf)

    if not lines_meta:
        return "", 0.0, []
    reconstructed = normalize_ocr_text_spacing(_reconstruct_ocr_paragraphs(lines_meta))
    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    return reconstructed, avg_conf, raw_boxes


def _rapidocr_single_png(engine, png_bytes: bytes) -> tuple[str, float]:
    """Run RapidOCR on a single PNG and return (reconstructed_text, avg_confidence)."""
    text, conf, _boxes = _rapidocr_single_png_detailed(engine, png_bytes)
    return text, conf


def _run_rapidocr_batch(
    png_list: list[bytes],
    *,
    deep: bool = False,
    deadline_seconds: float = 20.0,
    timed_out_out: set[int] | None = None,
) -> tuple[list[str], list[float], str]:
    """Run cached RapidOCR (PP-OCRv4) with adaptive dark-mode, binarization, deskew, and rotation rescue."""
    if not png_list:
        return [], [], ""
    engine = _get_rapidocr_engine()
    if engine is None:
        return [""] * len(png_list), [0.0] * len(png_list), ""

    deadline = time.monotonic() + max(5.0, float(deadline_seconds))
    texts: list[str] = []
    confs: list[float] = []
    for frame_idx, raw_png in enumerate(png_list):
        if time.monotonic() >= deadline:
            texts.append("")
            confs.append(0.0)
            if timed_out_out is not None:
                timed_out_out.add(frame_idx)
            continue
        best_text, best_conf, primary_boxes = _rapidocr_single_png_detailed(engine, raw_png)
        best_score = _ocr_quality_score(best_text, best_conf)
        skew_angle = _estimate_skew_angle_from_boxes(primary_boxes)

        # Fine-angle deskew when primary boxes show noticeable tilt (e.g. phone photo / crooked scan)
        if abs(skew_angle) >= 2.2 and (deep or best_conf < 0.90) and time.monotonic() < deadline:
            try:
                deskewed_png = _deskew_ocr_png(raw_png, skew_angle)
                dk_text, dk_conf, _ = _rapidocr_single_png_detailed(engine, deskewed_png)
                dk_score = _ocr_quality_score(dk_text, dk_conf)
                if dk_score > best_score * 1.04 or (not best_text and dk_text):
                    best_text, best_conf, best_score = dk_text, dk_conf, dk_score
                    raw_png = deskewed_png
            except Exception:
                pass

        # Adaptive retry when primary pass is empty, low-confidence, sparse, garbled, or deep mode is requested
        has_garble = has_garbled_ocr_artifacts(best_text) if best_text else False
        needs_retry = (
            deep or (not best_text) or has_garble or (best_conf < 0.72) or (len(best_text) < 12 and best_conf < 0.85)
        )
        retry_timed_out = False
        if needs_retry:
            if time.monotonic() >= deadline:
                retry_timed_out = True
            else:
                try:
                    from PIL import Image

                    with Image.open(io.BytesIO(raw_png)) as pil_im:
                        is_dark = _is_dark_background(pil_im)
                        w, h = pil_im.size
                except Exception:
                    is_dark = False
                    w, h = 0, 0

                variants: list[tuple[str, bool, int]] = []
                if is_dark:
                    variants.append(("enhanced", True, 0))
                variants.append(("enhanced", False, 0))
                # Illumination-normalized binarization rescues shadowed scans, watermarks, and colored backgrounds
                if deep or (not best_text) or (best_conf < 0.75):
                    variants.append(("binarized", is_dark, 0))
                    if deep and not is_dark:
                        variants.append(("enhanced", True, 0))

                for mode, invert, deg in variants:
                    if time.monotonic() >= deadline:
                        retry_timed_out = True
                        break
                    try:
                        if mode == "binarized":
                            alt_png = _build_binarized_ocr_png(raw_png, invert=invert)
                        else:
                            alt_png = _build_enhanced_ocr_png(raw_png, invert=invert, rotate_deg=deg)
                        alt_text, alt_conf, alt_boxes = _rapidocr_single_png_detailed(engine, alt_png)
                        alt_score = _ocr_quality_score(alt_text, alt_conf)
                        if alt_score > best_score * 1.06 or (not best_text and alt_text):
                            best_text, best_conf, best_score = alt_text, alt_conf, alt_score
                        # If binarized/enhanced pass uncovered tilted boxes, deskew and re-read
                        if not primary_boxes and alt_boxes and time.monotonic() < deadline:
                            alt_skew = _estimate_skew_angle_from_boxes(alt_boxes)
                            if abs(alt_skew) >= 2.2:
                                dk_png = _deskew_ocr_png(alt_png, alt_skew)
                                dk_text, dk_conf, _ = _rapidocr_single_png_detailed(engine, dk_png)
                                dk_score = _ocr_quality_score(dk_text, dk_conf)
                                if dk_score > best_score * 1.04:
                                    best_text, best_conf, best_score = dk_text, dk_conf, dk_score
                    except Exception:
                        continue

                # Rotation rescue for sideways/upside-down scans or garbled vertical chart labels when still empty or weak
                if (not best_text or has_garbled_ocr_artifacts(best_text) or best_conf < (0.65 if deep else 0.52)) and min(w, h) >= 48:
                    if time.monotonic() >= deadline:
                        retry_timed_out = True
                    else:
                        for deg in (90, 270, 180):
                            if time.monotonic() >= deadline:
                                retry_timed_out = True
                                break
                            try:
                                rot_png = _build_enhanced_ocr_png(raw_png, invert=is_dark, rotate_deg=deg)
                                rot_text, rot_conf = _rapidocr_single_png(engine, rot_png)
                                rot_score = _ocr_quality_score(rot_text, rot_conf)
                                if rot_score > best_score * 1.12 and rot_conf >= 0.55:
                                    best_text, best_conf, best_score = rot_text, rot_conf, rot_score
                                    if best_conf >= 0.82 and len(best_text) >= 20:
                                        break
                            except Exception:
                                continue

        if retry_timed_out and timed_out_out is not None:
            timed_out_out.add(frame_idx)

        texts.append(best_text)
        confs.append(best_conf)

    engine_label = "RapidOCR (PP-OCRv4 Deep)" if deep else "RapidOCR (PP-OCRv4)"
    return texts, confs, engine_label


def _run_windows_ocr_batch(png_list: list[bytes], timeout: float = 30.0) -> tuple[list[str], str]:
    """Run offline Windows WinRT OCR on a batch of PNG images in a single PowerShell call."""
    if sys.platform != "win32" or not png_list:
        return [""] * len(png_list), ""

    try:
        with tempfile.TemporaryDirectory(prefix="hybim_ocr_") as tmpdir:
            tmp_path = Path(tmpdir)
            img_paths: list[str] = []
            for idx, png_bytes in enumerate(png_list):
                p = tmp_path / f"img_{idx:03d}.png"
                p.write_bytes(png_bytes)
                img_paths.append(str(p))

            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(img_paths, ensure_ascii=False), encoding="utf-8")
            script_path = tmp_path / "run_ocr.ps1"
            script_path.write_text(_WINRT_OCR_SCRIPT, encoding="utf-8")

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script_path),
                    "-ManifestPath",
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=creationflags,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return [""] * len(png_list), ""

            raw_out = proc.stdout.strip()
            # Prefer explicit sentinel marker so PowerShell warnings with brackets cannot corrupt JSON parsing
            sentinel = "__WINRT_OCR_JSON__"
            if sentinel in raw_out:
                json_payload = raw_out.rsplit(sentinel, 1)[-1].strip()
            else:
                arr_start = raw_out.find("[")
                if arr_start < 0:
                    return [""] * len(png_list), ""
                json_payload = raw_out[arr_start:]
            parsed = json.loads(json_payload)
            # PowerShell ConvertTo-Json unwraps single-element nested arrays in some cases
            if len(png_list) == 1 and isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                return [""] * len(png_list), ""

            texts: list[str] = []
            for idx in range(len(png_list)):
                entry = parsed[idx] if idx < len(parsed) else []
                if isinstance(entry, dict):
                    entry = [entry]
                elif not isinstance(entry, list):
                    entry = []
                texts.append(_reconstruct_ocr_paragraphs(entry))
            return texts, "Windows OCR"
    except Exception:
        return [""] * len(png_list), ""


def _run_fallback_ocr_batch(png_list: list[bytes]) -> tuple[list[str], str]:
    """Optional cross-platform fallback using pytesseract if installed."""
    if not png_list:
        return [], ""
    try:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image
    except Exception:
        return [""] * len(png_list), ""

    texts: list[str] = []
    any_ok = False
    for raw in png_list:
        try:
            with Image.open(io.BytesIO(raw)) as img:
                texts.append((pytesseract.image_to_string(img, timeout=10) or "").strip())
                any_ok = True
        except Exception:
            texts.append("")
    return texts, ("Tesseract OCR" if any_ok else "")


def _ocr_cache_get(key: str) -> tuple[str, str, float] | None:
    with _OCR_CACHE_LOCK:
        hit = _OCR_RESULT_CACHE.get(key)
        if hit is not None:
            _OCR_RESULT_CACHE.move_to_end(key)
        return hit


def _ocr_cache_put(key: str, text: str, engine: str, conf: float) -> None:
    with _OCR_CACHE_LOCK:
        _OCR_RESULT_CACHE[key] = (text, engine, conf)
        _OCR_RESULT_CACHE.move_to_end(key)
        while len(_OCR_RESULT_CACHE) > _OCR_CACHE_MAX_ENTRIES:
            _OCR_RESULT_CACHE.popitem(last=False)


def ocr_images_batch_with_meta(
    images: list[bytes],
    *,
    max_frames_per_image: int = _OCR_MAX_FRAMES_PER_IMAGE,
    deep: bool = False,
    deadline_seconds: float | None = None,
) -> tuple[list[str], list[float], str]:
    """Run upgraded offline OCR on a batch of raw image byte payloads.

    Uses RapidOCR (PP-OCRv4 ONNX) as the primary engine with adaptive preprocessing
    (quiet-zone padding, dark-mode inversion, illumination-normalized binarization,
    fine-angle deskew, contrast/sharpening, and rotation rescue), falling back to
    Windows WinRT OCR or Tesseract OCR if needed.

    Returns (per_image_texts, per_image_confidences, ocr_engine_name).
    """
    if not images or (deadline_seconds is not None and deadline_seconds <= 0.0):
        return [""] * len(images), [0.0] * len(images), ""

    results: list[str] = [""] * len(images)
    confidences: list[float] = [0.0] * len(images)
    engines_seen: list[str] = []

    uncached_indices: list[int] = []
    uncached_hashes: list[str] = []
    for idx, raw in enumerate(images):
        cache_key = f"{max_frames_per_image}:{int(bool(deep))}:{hashlib.sha256(raw).hexdigest()}"
        hit = _ocr_cache_get(cache_key)
        if hit is not None:
            results[idx], eng, confidences[idx] = hit
            if eng:
                engines_seen.append(eng)
        else:
            uncached_indices.append(idx)
            uncached_hashes.append(cache_key)

    if not uncached_indices:
        primary_eng = engines_seen[0] if engines_seen else ""
        return results, confidences, primary_eng

    flat_pngs: list[bytes] = []
    frame_ranges: list[tuple[int, int]] = []
    for idx in uncached_indices:
        start = len(flat_pngs)
        try:
            frames = _prepare_ocr_png_frames(images[idx], max_frames=max_frames_per_image)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            frames = []
        flat_pngs.extend(frames)
        frame_ranges.append((start, len(flat_pngs)))

    if not flat_pngs:
        primary_eng = engines_seen[0] if engines_seen else ""
        return results, confidences, primary_eng

    # 1. Primary engine: RapidOCR (PP-OCRv4 ONNX)
    timed_out_frames: set[int] = set()
    rapid_budget = max(1.0, float(deadline_seconds)) if deadline_seconds is not None else 20.0
    flat_texts, flat_confs, engine = _run_rapidocr_batch(
        flat_pngs,
        deep=deep,
        deadline_seconds=rapid_budget,
        timed_out_out=timed_out_frames,
    )

    # 2. Fallback if RapidOCR is unavailable
    if not engine:
        win_timeout = max(2.0, min(30.0, float(deadline_seconds))) if deadline_seconds is not None else 30.0
        flat_texts, engine = _run_windows_ocr_batch(flat_pngs, timeout=win_timeout)
        flat_confs = [0.85 if t else 0.0 for t in flat_texts]
    if not engine:
        flat_texts, engine = _run_fallback_ocr_batch(flat_pngs)
        flat_confs = [0.80 if t else 0.0 for t in flat_texts]

    # 3. Optional Windows OCR second-pass rescue ONLY during explicit deep OCR
    rescued_frames: set[int] = set()
    if deep and engine.startswith("RapidOCR") and sys.platform == "win32":
        empty_frame_idxs = [i for i, t in enumerate(flat_texts) if not (t and t.strip())]
        if empty_frame_idxs:
            rescue_texts, rescue_eng = _run_windows_ocr_batch([flat_pngs[i] for i in empty_frame_idxs])
            if rescue_eng:
                for pos, r_txt in zip(empty_frame_idxs, rescue_texts):
                    if r_txt and r_txt.strip():
                        flat_texts[pos] = r_txt.strip()
                        flat_confs[pos] = 0.80
                        rescued_frames.add(pos)

    for idx, cache_key, (start, end) in zip(uncached_indices, uncached_hashes, frame_ranges):
        slice_pairs = [
            (t.strip(), c)
            for t, c in zip(flat_texts[start:end], flat_confs[start:end])
            if t and t.strip()
        ]
        if not slice_pairs:
            text_out = ""
            conf_out = 0.0
        elif len(slice_pairs) == 1:
            text_out, conf_out = slice_pairs[0]
        else:
            # Deduplicate identical animated GIF frames while preserving multi-page TIFF pages
            unique: list[str] = []
            unique_confs: list[float] = []
            seen: set[str] = set()
            for t, c in slice_pairs:
                norm = re.sub(r"\s+", " ", t).casefold()
                if norm not in seen:
                    seen.add(norm)
                    unique.append(t)
                    unique_confs.append(c)
            conf_out = round(sum(unique_confs) / len(unique_confs), 4) if unique_confs else 0.0
            if len(unique) == 1:
                text_out = unique[0]
            else:
                text_out = "\n\n".join(f"--- Frame {i} ---\n{t}" for i, t in enumerate(unique, 1))
        results[idx] = text_out
        confidences[idx] = conf_out
        had_unrescued_timeout = any(
            f_idx in timed_out_frames and f_idx not in rescued_frames
            for f_idx in range(start, end)
        )
        if engine and not had_unrescued_timeout:
            _ocr_cache_put(cache_key, text_out, engine, conf_out)

    final_engine = engine or (engines_seen[0] if engines_seen else "")
    return results, confidences, final_engine


def ocr_images_batch(
    images: list[bytes],
    *,
    max_frames_per_image: int = _OCR_MAX_FRAMES_PER_IMAGE,
    deep: bool = False,
) -> tuple[list[str], str]:
    """Run offline OCR on a batch of raw image byte payloads.

    Returns (per_image_texts, ocr_engine_name).
    """
    texts, _confs, engine = ocr_images_batch_with_meta(
        images, max_frames_per_image=max_frames_per_image, deep=deep
    )
    return texts, engine


def extract_image_text(data: bytes, name: str = "", *, deep: bool = False) -> dict:
    """Extract all visible OCR text and hidden text metadata from an image."""
    ocr_list, conf_list, engine = ocr_images_batch_with_meta([data], deep=deep)
    ocr_text = ocr_list[0].strip() if ocr_list else ""
    ocr_conf = float(conf_list[0]) if conf_list else 0.0
    meta_text = extract_image_metadata_text(data)

    sections: list[str] = []
    if ocr_text:
        sections.append(ocr_text)
    if meta_text:
        sections.append(f"[Image Metadata]\n{meta_text}")
    combined = "\n\n".join(sections).strip()
    return {
        "text": combined,
        "ocr_text": ocr_text,
        "metadata_text": meta_text,
        "ocr_engine": engine,
        "ocr_confidence": round(ocr_conf, 4),
        "ocr_used": bool(ocr_text),
    }


_DATA_URI_IMG_RE = re.compile(
    r"data:image/(?:png|jpe?g|webp|bmp|gif|tiff?);base64,([A-Za-z0-9+/=\s]{64,})",
    re.IGNORECASE,
)


_SVG_ACTIVE_RE = re.compile(
    r"<\s*(?:script|foreignObject)\b|javascript\s*:|data\s*:\s*text/html|\bsrcdoc\s*=|\bon[a-z]+\s*=",
    re.IGNORECASE,
)


def extract_svg(data: bytes, *, deep_ocr: bool = False) -> str:
    """Extract visible SVG text elements and OCR embedded base64 raster images."""
    raw = decode_text(data).strip()
    visible: list[str] = []
    try:
        root = _safe_parse_xml(data)
        for elem in root.iter():
            tag = elem.tag.rsplit("}", 1)[-1].lower()
            if tag in ("text", "tspan", "title", "desc"):
                txt = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
                if txt and txt not in visible:
                    visible.append(txt)
    except Exception as exc:
        if _is_security_or_limit_error(exc):
            raise
        pass

    # OCR any embedded base64 raster images inside the SVG
    max_b64_len = (_ARCHIVE_MAX_SINGLE_BYTES * 4 // 3) + 64
    embedded_raw: list[bytes] = []
    for match in _DATA_URI_IMG_RE.finditer(raw):
        if len(embedded_raw) >= 4:
            break
        b64_compact = re.sub(r"\s+", "", match.group(1))
        if len(b64_compact) > max_b64_len:
            continue
        try:
            decoded = base64.b64decode(b64_compact, validate=False)
            if _OCR_MIN_EMBEDDED_BYTES <= len(decoded) <= _ARCHIVE_MAX_SINGLE_BYTES:
                embedded_raw.append(decoded)
        except Exception:
            continue
    if embedded_raw:
        ocr_texts, _eng = ocr_images_batch(embedded_raw, max_frames_per_image=1, deep=deep_ocr)
        for idx, otxt in enumerate(ocr_texts, 1):
            if otxt and otxt.strip():
                visible.append(f"[Embedded SVG Image OCR #{idx}]\n{otxt.strip()}")

    decoded_for_check = html.unescape(raw)
    has_active = bool(_SVG_ACTIVE_RE.search(raw) or _SVG_ACTIVE_RE.search(decoded_for_check))
    if visible and not has_active:
        return "\n\n".join(visible)
    if visible:
        return "\n\n".join(visible) + "\n\n[SVG Source]\n" + raw
    return raw


def _render_pdf_pages_to_png(
    data: bytes,
    page_indices_1based: list[int],
    dpi: int = 200,
    *,
    deadline: float | None = None,
) -> dict[int, bytes]:
    """Render specific 1-based PDF pages to RGB PNG bytes using pypdfium2 (handles vector text & scanned pages)."""
    if not page_indices_1based:
        return {}
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except Exception:
        return {}

    rendered: dict[int, bytes] = {}
    doc = None
    try:
        doc = pdfium.PdfDocument(data)
        num_pages = len(doc)
        scale = float(dpi) / 72.0
        for pno in page_indices_1based:
            if deadline is not None and time.monotonic() >= deadline:
                break
            idx0 = pno - 1
            if idx0 < 0 or idx0 >= num_pages:
                continue
            page = None
            bitmap = None
            try:
                page = doc[idx0]
                pw, ph = page.get_size()
                max_dim = max(pw, ph, 1.0)
                max_side = 3200 if dpi > 200 else 2400
                eff_scale = min(scale, max_side / max_dim)
                bitmap = page.render(scale=max(0.05, eff_scale))
                pil_img = bitmap.to_pil()
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                rendered[pno] = buf.getvalue()
            except Exception:
                continue
            finally:
                if bitmap is not None:
                    try:
                        bitmap.close()
                    except Exception:
                        pass
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        pass
    except Exception:
        return {}
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return rendered


def extract_pdf_with_meta(
    data: bytes, *, deep_ocr: bool = False, page_details: list[dict] | None = None,
) -> tuple[str, bytes | None, dict]:
    """Extract text from all PDF pages plus OCR on scanned/vector pages and embedded raster images.

    Returns (text, fallback_image_bytes, ocr_meta) where ocr_meta contains
    {"ocr_used": bool, "ocr_engine": str, "ocr_confidence": float}.
    """
    from pypdf import PdfReader

    pdf_deadline = time.monotonic() + (90.0 if deep_ocr else 45.0)
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            if type(exc).__name__ == "DependencyError":
                raise ExtractionSecurityError("Password-protected or encrypted PDF files cannot be read.") from exc
            raise ExtractionSecurityError("This PDF is password protected.") from exc
        if not unlocked:
            raise ExtractionSecurityError("This PDF is password protected.")

    header_lines: list[str] = []
    meta = getattr(reader, "metadata", None)
    if meta:
        for label, attr in (("Title", "title"), ("Author", "author"), ("Subject", "subject")):
            val = getattr(meta, attr, None)
            if val and str(val).strip():
                header_lines.append(f"{label}: {str(val).strip()}")
    total_pages = len(reader.pages)
    if header_lines:
        header_lines.append(f"Pages: {total_pages}")

    page_texts: dict[int, str] = {}
    sparse_pages: list[int] = []
    embedded_imgs: list[tuple[str, bytes]] = []
    image_pages: dict[str, list[int]] = {}
    fallback_image: bytes | None = None
    best_score: tuple[int, int, int] = (-1, -1, -1)

    for index, page in enumerate(reader.pages[:500], start=1):
        if time.monotonic() >= pdf_deadline:
            break
        try:
            body_text = (page.extract_text() or "").strip()
            # Standard PDF bullet fonts (Symbol/ZapfDingbats) often extract as ASCII DEL (\x7f)
            # at line starts; normalize those bullets to '•' so safety screening doesn't mistake them
            # for hidden control-character obfuscation (embedded \x7f inside words is preserved).
            if "\x7f" in body_text:
                body_text = re.sub(r"(?m)(^[ \t]*)\x7f(?=[ \t]+\S)", r"\1•", body_text)
        except Exception:
            body_text = ""
        if len(body_text) < 40 and len(sparse_pages) < _OCR_MAX_PDF_RENDER_PAGES:
            sparse_pages.append(index)
        text = body_text
        # Extract PDF annotation comments (/Annots -> /Contents) to prevent hidden indirect prompt injection
        annot_texts: list[str] = []
        try:
            annots = page.get("/Annots")
            if hasattr(annots, "get_object"):
                annots = annots.get_object()
            if isinstance(annots, (list, tuple)):
                for annot_ref in annots[:50]:
                    annot_obj = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
                    if isinstance(annot_obj, dict):
                        contents = annot_obj.get("/Contents")
                        if contents and str(contents).strip():
                            annot_texts.append(str(contents).strip())
        except Exception:
            pass
        if annot_texts:
            annot_block = "[PDF Annotations]\n" + "\n".join(annot_texts)
            text = (text + "\n\n" + annot_block).strip() if text else annot_block
        if text:
            page_texts[index] = text

        # Collect substantial embedded images for OCR (hybrid text+image pages and fallback if no renderer)
        if time.monotonic() < pdf_deadline:
            try:
                imgs = list(islice(getattr(page, "images", []), _OCR_MAX_PDF_IMAGES))
            except Exception:
                imgs = []
            for img_idx, img_file in enumerate(imgs, start=1):
                if time.monotonic() >= pdf_deadline:
                    break
                try:
                    raw_img = getattr(img_file, "data", None)
                    img_name = str(getattr(img_file, "name", "") or f"page{index}_img{img_idx}")
                except Exception:
                    continue
                if not raw_img or len(raw_img) > _OFFICE_MEDIA_MAX_BYTES or not _ocr_image_candidate(raw_img):
                    continue
                img_hash = hashlib.sha256(raw_img).hexdigest()
                if img_hash in image_pages:
                    if image_pages[img_hash][-1] != index:
                        image_pages[img_hash].append(index)
                    continue
                if len(embedded_imgs) >= _OCR_MAX_PDF_IMAGES:
                    continue
                pixels = 0
                try:
                    from PIL import Image

                    if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS > _MAX_IMAGE_PIXELS:
                        Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
                    with Image.open(io.BytesIO(raw_img)) as pil_img:
                        w, h = pil_img.size
                        if min(w, h) >= 8 and max(w, h) >= 48:
                            pixels = w * h
                except Exception:
                    pass
                if pixels == 0 and len(raw_img) < 4096:
                    continue
                image_pages[img_hash] = [index]
                embedded_imgs.append((img_hash, raw_img))
                if index <= 5:
                    is_substantial = 1 if (len(raw_img) >= 10240 or pixels >= 40000) else 0
                    score = (is_substantial, pixels, len(raw_img))
                    if score > best_score:
                        best_score = score
                        fallback_image = raw_img

    # 1. Direct PDF page rendering for scanned / vector-outlined / sparse pages via pypdfium2
    render_dpi = 240 if deep_ocr else 200
    rendered_pages = (
        _render_pdf_pages_to_png(data, sparse_pages, dpi=render_dpi, deadline=pdf_deadline)
        if sparse_pages
        else {}
    )
    rendered_page_set = set(rendered_pages.keys())
    if rendered_pages and fallback_image is None:
        first_pno = min(rendered_pages.keys())
        fallback_image = rendered_pages[first_pno]

    # 2. Batch-OCR rendered sparse/scanned pages AND embedded images from text-rich pages in one pass
    ocr_targets: list[tuple[list[int], bytes]] = []
    for pno in sorted(rendered_pages.keys()):
        ocr_targets.append(([pno], rendered_pages[pno]))
    for img_hash, raw_img in embedded_imgs:
        target_pages = [number for number in image_pages[img_hash] if number not in rendered_page_set]
        if target_pages:
            ocr_targets.append((target_pages, raw_img))

    page_ocr: dict[int, list[str]] = {}
    page_confidences: dict[int, list[float]] = {}
    used_confs: list[float] = []
    used_engine = ""
    if ocr_targets:
        remaining_budget = max(0.0, pdf_deadline - time.monotonic())
        if remaining_budget > 0.25:
            ocr_texts, ocr_confs, used_engine = ocr_images_batch_with_meta(
                [raw for _, raw in ocr_targets],
                max_frames_per_image=1,
                deep=deep_ocr,
                deadline_seconds=remaining_budget,
            )
        else:
            ocr_texts, ocr_confs, used_engine = [""] * len(ocr_targets), [0.0] * len(ocr_targets), ""
        for (target_pages, _), ocr_txt, ocr_conf in zip(ocr_targets, ocr_texts, ocr_confs):
            if not ocr_txt.strip():
                continue
            for page_idx in target_pages:
                existing_txt = page_texts.get(page_idx, "")
                if existing_txt and re.sub(r"\s+", " ", ocr_txt).strip().casefold() == re.sub(r"\s+", " ", existing_txt).strip().casefold():
                    continue
                page_ocr.setdefault(page_idx, []).append(ocr_txt.strip())
                if ocr_conf > 0.0:
                    used_confs.append(float(ocr_conf))
                    page_confidences.setdefault(page_idx, []).append(float(ocr_conf))

    ocr_meta = {
        "ocr_used": bool(page_ocr),
        "ocr_engine": used_engine if page_ocr else "",
        "ocr_confidence": round(sum(used_confs) / len(used_confs), 4) if used_confs else 0.0,
    }

    if page_details is not None:
        for number in range(1, min(total_pages, 500) + 1):
            snippets = page_ocr.get(number, [])
            scores = page_confidences.get(number, [])
            page_details.append({
                "text": page_texts.get(number, ""),
                "ocr_text": "\n\n".join(snippets),
                "confidence": statistics.mean(scores) if scores else 0.0,
            })
        ocr_meta["page_count"] = total_pages

    has_selectable_text = bool(page_texts)
    pages: list[str] = []
    all_page_nums = sorted(set(page_texts.keys()) | set(page_ocr.keys()))
    for page_num in all_page_nums:
        parts_for_page: list[str] = [f"--- Page {page_num} ---"]
        if page_num in page_texts:
            parts_for_page.append(page_texts[page_num])
        if page_num in page_ocr:
            ocr_block = "\n\n".join(page_ocr[page_num])
            if page_num in page_texts:
                parts_for_page.append(f"[Page {page_num} · Embedded Image OCR]\n{ocr_block}")
            else:
                parts_for_page.append(f"[Page {page_num} · Scanned Page OCR]\n{ocr_block}")
        pages.append("\n".join(parts_for_page))

    if pages:
        prefix = ("\n".join(header_lines) + "\n\n") if header_lines else ""
        if total_pages > 500:
            pages.append(f"[Showing first 500 of {total_pages} pages]")
        combined_text = prefix + "\n\n".join(pages)
        # If the PDF was scanned (no selectable text), return BOTH full OCR text AND preview image
        return combined_text, (None if has_selectable_text else fallback_image), ocr_meta

    if fallback_image:
        return "", fallback_image, ocr_meta

    summary = "\n".join(header_lines) if header_lines else f"Pages: {total_pages}"
    return (
        f"[PDF Document — {total_pages} page(s), no selectable text layer detected]\n{summary}\n"
        "Note: This PDF appears to contain vector graphics or scanned pages without embedded text."
    ), None, ocr_meta


def extract_pdf(data: bytes, *, deep_ocr: bool = False) -> tuple[str, bytes | None]:
    """Extract text from all PDF pages plus OCR on scanned/vector pages and embedded raster images."""
    text, fallback_img, _meta = extract_pdf_with_meta(data, deep_ocr=deep_ocr)
    return text, fallback_img


_SAFE_DOCTYPE_TAIL_B = (
    rb"(?:"
    rb"\s+html\s*>"
    rb"|\s+plist\s+PUBLIC\s+"
    rb"(?:\"-//Apple(?:\s+Computer)?//DTD\s+PLIST\s+[0-9.]+//EN\"|'-//Apple(?:\s+Computer)?//DTD\s+PLIST\s+[0-9.]+//EN')"
    rb"(?:\s+(?:\"https?://(?:www\.)?apple\.com/DTDs/[A-Za-z0-9._/-]+\.dtd\"|'https?://(?:www\.)?apple\.com/DTDs/[A-Za-z0-9._/-]+\.dtd'))?\s*>"
    rb"|\s+(?:html|svg)\s+PUBLIC\s+"
    rb"(?:\"-//W3C//DTD\s+(?:X?HTML|SVG)\s+[A-Za-z0-9.\s/_-]+//EN\"|'-//W3C//DTD\s+(?:X?HTML|SVG)\s+[A-Za-z0-9.\s/_-]+//EN')"
    rb"(?:\s+(?:\"https?://(?:www\.)?w3\.org/[A-Za-z0-9._/-]+\.dtd\"|'https?://(?:www\.)?w3\.org/[A-Za-z0-9._/-]+\.dtd'))?\s*>"
    rb")"
)
_SAFE_DOCTYPE_TAIL_S = (
    r"(?:"
    r"\s+html\s*>"
    r"|\s+plist\s+PUBLIC\s+"
    r"(?:\"-//Apple(?:\s+Computer)?//DTD\s+PLIST\s+[0-9.]+//EN\"|'-//Apple(?:\s+Computer)?//DTD\s+PLIST\s+[0-9.]+//EN')"
    r"(?:\s+(?:\"https?://(?:www\.)?apple\.com/DTDs/[A-Za-z0-9._/-]+\.dtd\"|'https?://(?:www\.)?apple\.com/DTDs/[A-Za-z0-9._/-]+\.dtd'))?\s*>"
    r"|\s+(?:html|svg)\s+PUBLIC\s+"
    r"(?:\"-//W3C//DTD\s+(?:X?HTML|SVG)\s+[A-Za-z0-9.\s/_-]+//EN\"|'-//W3C//DTD\s+(?:X?HTML|SVG)\s+[A-Za-z0-9.\s/_-]+//EN')"
    r"(?:\s+(?:\"https?://(?:www\.)?w3\.org/[A-Za-z0-9._/-]+\.dtd\"|'https?://(?:www\.)?w3\.org/[A-Za-z0-9._/-]+\.dtd'))?\s*>"
    r")"
)
_XML_ENTITY_RE = re.compile(rb"<!(?:ENTITY\b|DOCTYPE\b(?!" + _SAFE_DOCTYPE_TAIL_B + rb"))", re.IGNORECASE)
_XML_ENTITY_STR_RE = re.compile(r"<!(?:ENTITY\b|DOCTYPE\b(?!" + _SAFE_DOCTYPE_TAIL_S + r"))", re.IGNORECASE)


def _check_xml_entities_safe(xml_bytes: bytes) -> None:
    """Reject DTD/ENTITY declarations across ASCII, UTF-8, UTF-16, and UTF-32 encodings."""
    if len(xml_bytes) > _OFFICE_XML_MAX_BYTES:
        raise ExtractionSecurityError("XML payload exceeds safe size limit.")
    if _XML_ENTITY_RE.search(xml_bytes) or _XML_ENTITY_RE.search(xml_bytes.replace(b"\x00", b"")):
        raise ExtractionSecurityError("XML DTD/entity declarations are disallowed for security reasons.")
    for enc in ("utf-16", "utf-32"):
        if xml_bytes.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00")):
            try:
                if _XML_ENTITY_STR_RE.search(xml_bytes.decode(enc, errors="ignore")):
                    raise ExtractionSecurityError("XML DTD/entity declarations are disallowed for security reasons.")
            except ExtractionSecurityError:
                raise
            except ValueError:
                raise
            except Exception:
                pass


def _safe_parse_xml(xml_bytes: bytes) -> ET.Element:
    """Parse untrusted XML safely while blocking DTD entity-expansion (Billion Laughs) attacks."""
    _check_xml_entities_safe(xml_bytes)
    try:
        from defusedxml import ElementTree as DefusedET  # type: ignore[import-untyped]

        return DefusedET.fromstring(xml_bytes)
    except ImportError as exc:
        raise RuntimeError("Safe XML parsing is temporarily unavailable.") from exc


def _check_zip_uncompressed_bounds(
    data: bytes,
    max_total_bytes: int = _ZIP_CONTAINER_MAX_TOTAL_BYTES,
    max_entries: int = 2000,
    *,
    max_single_bytes: int = _ZIP_CONTAINER_MAX_SINGLE_BYTES,
    max_ratio: int = _ZIP_BOMB_MAX_RATIO,
    check_xml_dtd: bool = True,
) -> None:
    """Verify actual decompressed stream sizes, compression ratios, and block XML DTD/entity declarations in ZIP archives."""
    archive_len = max(1, len(data))
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ExtractionSecurityError(f"Archive contains too many entries ({len(infos)} > {max_entries}).")
        total_uncompressed = 0
        for info in infos:
            if info.is_dir():
                continue
            compress_size = max(1, int(info.compress_size))
            if info.file_size > max_single_bytes:
                raise ExtractionSecurityError("Document archive entry exceeds maximum safe uncompressed size.")
            if info.file_size > _ZIP_RATIO_MIN_SINGLE_BYTES and info.file_size > compress_size * max_ratio:
                raise ExtractionSecurityError("Document archive entry exceeds maximum safe compression ratio.")
            is_xml_member = check_xml_dtd and info.filename.lower().endswith((".xml", ".rels", ".xhtml", ".svg"))
            sniff_xml = check_xml_dtd and not is_xml_member
            entry_bytes = 0
            xml_head = bytearray()
            xml_prev_tail = b""
            with zf.open(info) as member_fp:
                while True:
                    chunk = member_fp.read(65536)
                    if not chunk:
                        break
                    entry_bytes += len(chunk)
                    total_uncompressed += len(chunk)
                    if entry_bytes > max_single_bytes:
                        raise ExtractionSecurityError("Archive entry decompressed stream exceeds safe size limit.")
                    if entry_bytes > _ZIP_RATIO_MIN_SINGLE_BYTES and entry_bytes > compress_size * max_ratio:
                        raise ExtractionSecurityError("Archive entry decompressed stream exceeds safe compression ratio.")
                    if total_uncompressed > max_total_bytes:
                        raise ExtractionSecurityError("Archive total decompressed size exceeds safe limit.")
                    if total_uncompressed > _ZIP_RATIO_MIN_TOTAL_BYTES and total_uncompressed > archive_len * max_ratio:
                        raise ExtractionSecurityError("Archive total decompressed size exceeds safe compression ratio.")
                    if sniff_xml:
                        sample = chunk
                        if entry_bytes == len(chunk):
                            for bom in (b"\xef\xbb\xbf", b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00", b"\xff\xfe", b"\xfe\xff"):
                                if sample.startswith(bom):
                                    sample = sample[len(bom):]
                                    break
                        stripped = sample.replace(b"\x00", b"").lstrip()
                        if stripped:
                            sniff_xml = False
                            if stripped.startswith((b"<?xml", b"<!", b"<")):
                                is_xml_member = True
                    if is_xml_member:
                        if len(xml_head) < 131072:
                            xml_head.extend(chunk[: 131072 - len(xml_head)])
                        window = xml_prev_tail + chunk
                        if len(window) > 1024:
                            scan_slice = window[:-512]
                            if _XML_ENTITY_RE.search(scan_slice) or _XML_ENTITY_RE.search(scan_slice.replace(b"\x00", b"")):
                                raise ExtractionSecurityError("XML DTD/entity declarations are disallowed for security reasons.")
                            # Retain 1024 bytes so the 512 bytes before the cut point overlap with the next chunk
                            xml_prev_tail = window[-1024:]
                        else:
                            xml_prev_tail = window
            if is_xml_member and xml_prev_tail:
                if _XML_ENTITY_RE.search(xml_prev_tail) or _XML_ENTITY_RE.search(xml_prev_tail.replace(b"\x00", b"")):
                    raise ExtractionSecurityError("XML DTD/entity declarations are disallowed for security reasons.")
            if is_xml_member and xml_head:
                _check_xml_entities_safe(bytes(xml_head))


def _ocr_image_candidate(raw: bytes) -> bool:
    if len(raw) >= _OCR_MIN_EMBEDDED_BYTES:
        return True
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as image:
            return min(image.size) >= 8 and max(image.size) >= 48
    except (OSError, ValueError):
        return False


def _office_image_blocks(zf: zipfile.ZipFile, prefixes: tuple[str, ...], *, deep_ocr: bool = False) -> dict[str, str]:
    """Batch-OCR raster images embedded inside Office / OpenDocument ZIP containers."""
    candidates: list[tuple[str, bytes]] = []
    for name in zf.namelist():
        if len(candidates) >= _OCR_MAX_EMBEDDED_IMAGES:
            break
        low = name.lower()
        if not any(low.startswith(pref) for pref in prefixes):
            continue
        ext = Path(name).suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        try:
            raw = _safe_zip_read(zf, name, _OFFICE_MEDIA_MAX_BYTES)
        except Exception:
            continue
        if _ocr_image_candidate(raw):
            candidates.append((name, raw))
    if not candidates:
        return {}
    ocr_texts, _engine = ocr_images_batch([raw for _, raw in candidates], max_frames_per_image=1, deep=deep_ocr)
    return {
        member: f"[Embedded Image OCR: {Path(member).name}]\n{text.strip()}"
        for (member, _), text in zip(candidates, ocr_texts) if text.strip()
    }


def _ocr_zip_media_entries(zf: zipfile.ZipFile, prefixes: tuple[str, ...], *, deep_ocr: bool = False) -> list[str]:
    return list(_office_image_blocks(zf, prefixes, deep_ocr=deep_ocr).values())


def _slide_image_members(zf: zipfile.ZipFile, slide_member: str) -> list[str]:
    folder, base = posixpath.split(slide_member)
    relationships = f"{folder}/_rels/{base}.rels"
    try:
        xml = _safe_zip_read(zf, relationships)
    except KeyError:
        return []
    members = []
    for rel in _safe_parse_xml(xml):
        if rel.get("TargetMode") == "External" or not rel.get("Type", "").endswith("/image"):
            continue
        part = posixpath.normpath(posixpath.join(folder, urllib.parse.unquote(rel.get("Target", "")))).lstrip("/")
        if part.startswith("ppt/media/") and part not in members:
            members.append(part)
    return members


def _word_picture_members(element, related_parts: dict) -> list[str]:
    """Find embedded DrawingML and legacy VML images in document order."""
    members = []
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    for item in element.iter():
        if item.tag.rsplit("}", 1)[-1] not in ("blip", "imagedata"):
            continue
        rid = item.get(rel_ns + "embed") or item.get(rel_ns + "id")
        part = related_parts.get(rid)
        if part is not None:
            member = str(part.partname).lstrip("/")
            if member not in members:
                members.append(member)
    return members


def extract_docx(data: bytes, *, deep_ocr: bool = False) -> str:
    from docx import Document

    _check_zip_uncompressed_bounds(data)
    document = Document(io.BytesIO(data))
    parts: list[str] = []
    # Headers & footers
    seen_headers: set[str] = set()
    for section in document.sections:
        for hdr in (section.header, section.footer):
            if not hdr:
                continue
            hdr_text = "\n".join(p.text.strip() for p in hdr.paragraphs if p.text.strip())
            if hdr_text and hdr_text not in seen_headers:
                seen_headers.add(hdr_text)
                parts.append(hdr_text)
    with zipfile.ZipFile(io.BytesIO(data)) as image_zip:
        images = _office_image_blocks(image_zip, ("word/media/",), deep_ocr=deep_ocr)
    placed = set()
    related_parts = document.part.related_parts
    paragraphs = {p._element: p for p in document.paragraphs}
    tables = {table._element: table for table in document.tables}
    for child in document.element.body.iterchildren():
        if child in paragraphs:
            text = paragraphs[child].text.strip()
            if text:
                parts.append(text)
        elif child in tables:
            for row in tables[child].rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        for member in _word_picture_members(child, related_parts):
            if member in images:
                parts.append(images[member])
                placed.add(member)

    # Also extract textboxes, comments, footnotes, and embedded images from the DOCX container
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            existing_norm = {re.sub(r"\s+", " ", p).strip() for p in parts}
            for xml_member, label in (
                ("word/document.xml", None),
                ("word/comments.xml", "Comment"),
                ("word/footnotes.xml", "Footnote"),
                ("word/endnotes.xml", "Endnote"),
                ("docProps/core.xml", "Metadata"),
            ):
                if xml_member not in names:
                    continue
                try:
                    info = zf.getinfo(xml_member)
                    if info.file_size > _OFFICE_XML_MAX_BYTES:
                        continue
                    try:
                        xml_raw = _safe_zip_read(zf, info, _OFFICE_XML_MAX_BYTES)
                    except ExtractionSecurityError:
                        raise
                    except ValueError:
                        continue
                    root = _safe_parse_xml(xml_raw)
                    if xml_member == "word/document.xml":
                        # Capture floating text boxes (txbxContent) that python-docx skips
                        for elem in root.iter():
                            if elem.tag.rsplit("}", 1)[-1] == "txbxContent":
                                box_txt = " ".join(
                                    t.strip() for t in elem.itertext() if t and t.strip()
                                ).strip()
                                norm_box = re.sub(r"\s+", " ", box_txt)
                                if box_txt and norm_box not in existing_norm:
                                    existing_norm.add(norm_box)
                                    parts.append(f"[Text Box]\n{box_txt}")
                    elif xml_member == "docProps/core.xml":
                        meta_lines: list[str] = []
                        for elem in root.iter():
                            tag_short = elem.tag.rsplit("}", 1)[-1]
                            if tag_short in ("title", "subject", "description", "keywords", "creator") and elem.text and elem.text.strip():
                                meta_lines.append(f"{tag_short.capitalize()}: {elem.text.strip()}")
                        if meta_lines:
                            parts.append("[Document Metadata]\n" + "\n".join(meta_lines))
                    else:
                        extra_lines: list[str] = []
                        for elem in root.iter():
                            if elem.tag.rsplit("}", 1)[-1] == "p":
                                txt = "".join(
                                    c.text for c in elem.iter() if c.tag.rsplit("}", 1)[-1] == "t" and c.text
                                ).strip()
                                if txt:
                                    extra_lines.append(txt)
                        if extra_lines:
                            parts.append(f"[{label}s]\n" + "\n".join(extra_lines))
                except ExtractionSecurityError:
                    raise
                except Exception as exc:
                    if _is_security_or_limit_error(exc):
                        raise
                    continue
            parts.extend(block for member, block in images.items() if member not in placed)
    except Exception as exc:
        if _is_security_or_limit_error(exc):
            raise
    return "\n\n".join(parts)


def extract_xlsx(data: bytes, *, deep_ocr: bool = False) -> str:
    from openpyxl import load_workbook

    _check_zip_uncompressed_bounds(data)
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    parts: list[str] = []
    try:
        for sheet_idx, sheet in enumerate(workbook.worksheets):
            if sheet_idx >= 32:
                parts.append("[workbook truncated at 32 sheets]")
                break
            parts.append(f"# Sheet: {sheet.title}")
            for row_index, row in enumerate(sheet.iter_rows(max_row=502, max_col=128, values_only=True)):
                if row_index >= 500:
                    parts.append("[sheet truncated at 500 rows]")
                    break
                cells = ["" if value is None else str(value) for value in row]
                if any(cell.strip() for cell in cells):
                    parts.append(" | ".join(cells))
    finally:
        workbook.close()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            # Extract cell comments (xl/comments*.xml) to catch hidden spreadsheet notes/injections
            comment_lines: list[str] = []
            for member_name in sorted(zf.namelist()):
                low = member_name.lower()
                if low.startswith("xl/comments") and low.endswith(".xml"):
                    try:
                        info = zf.getinfo(member_name)
                        if info.file_size > _ARCHIVE_MAX_SINGLE_BYTES:
                            continue
                        try:
                            c_raw = _safe_zip_read(zf, info, _ARCHIVE_MAX_SINGLE_BYTES)
                        except ExtractionSecurityError:
                            raise
                        except ValueError:
                            continue
                        croot = _safe_parse_xml(c_raw)
                        for elem in croot.iter():
                            if elem.tag.rsplit("}", 1)[-1] == "comment":
                                txt = "".join(
                                    c.text for c in elem.iter() if c.tag.rsplit("}", 1)[-1] == "t" and c.text
                                ).strip()
                                if txt:
                                    comment_lines.append(txt)
                    except ExtractionSecurityError:
                        raise
                    except Exception as exc:
                        if _is_security_or_limit_error(exc):
                            raise
                        continue
            if comment_lines:
                parts.append("")
                parts.append("[Spreadsheet Comments]")
                parts.extend(comment_lines)
            media_blocks = _ocr_zip_media_entries(zf, ("xl/media/",), deep_ocr=deep_ocr)
            if media_blocks:
                parts.append("")
                parts.extend(media_blocks)
    except Exception as exc:
        if _is_security_or_limit_error(exc):
            raise
    return "\n".join(parts)


def _safe_zip_read(
    zf: zipfile.ZipFile,
    name_or_info: str | zipfile.ZipInfo,
    max_bytes: int = _ARCHIVE_MAX_SINGLE_BYTES,
) -> bytes:
    """Safely read a ZIP member up to max_bytes to prevent zip-bomb memory exhaustion."""
    with zf.open(name_or_info) as member_fp:
        chunk = member_fp.read(max_bytes + 1)
    if len(chunk) > max_bytes:
        raise ValueError(f"ZIP entry exceeds maximum allowed size ({max_bytes} bytes)")
    return chunk


def _xml_slide_index(member_name: str) -> int:
    match = re.search(r"(\d+)\.xml$", member_name)
    return int(match.group(1)) if match else 0


def extract_pptx(data: bytes, *, deep_ocr: bool = False) -> str:
    """Extract slide text, tables, and speaker notes from .pptx / .pptm files."""
    _check_zip_uncompressed_bounds(data)
    parts: list[str] = []
    total_read = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        slide_files = sorted(
            [n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=_xml_slide_index,
        )
        notes_map = {
            _xml_slide_index(n): n
            for n in zf.namelist()
            if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)
        }
        images = _office_image_blocks(zf, ("ppt/media/",), deep_ocr=deep_ocr)
        placed = set()
        for slide_file in slide_files[:200]:
            remaining = _ARCHIVE_MAX_TOTAL_BYTES - total_read
            if remaining <= 0:
                parts.append("[Presentation truncated]")
                break
            idx = _xml_slide_index(slide_file)
            try:
                slide_bytes = _safe_zip_read(zf, slide_file, min(_ARCHIVE_MAX_SINGLE_BYTES, remaining))
            except ExtractionSecurityError:
                raise
            except ValueError:
                parts.append("[Presentation truncated]")
                break
            total_read += len(slide_bytes)
            slide_lines = _extract_drawingml_text(slide_bytes)
            block = [f"## Slide {idx}"]
            if slide_lines:
                block.extend(slide_lines)
            else:
                block.append("(no text on slide)")
            notes_file = notes_map.get(idx)
            truncated_notes = False
            if notes_file:
                remaining = _ARCHIVE_MAX_TOTAL_BYTES - total_read
                if remaining > 0:
                    try:
                        notes_bytes = _safe_zip_read(zf, notes_file, min(_ARCHIVE_MAX_SINGLE_BYTES, remaining))
                        total_read += len(notes_bytes)
                        notes_lines = _extract_drawingml_text(notes_bytes)
                        if notes_lines:
                            block.append("Speaker Notes: " + " ".join(notes_lines))
                    except ExtractionSecurityError:
                        raise
                    except ValueError:
                        truncated_notes = True
            for member in _slide_image_members(zf, slide_file):
                if member in images:
                    block.append(images[member])
                    placed.add(member)
            parts.append("\n".join(block))
            if truncated_notes:
                parts.append("[Presentation truncated]")
                break
        parts.extend(block for member, block in images.items() if member not in placed)
    return "\n\n".join(parts)


def _extract_drawingml_text(xml_bytes: bytes) -> list[str]:
    try:
        root = _safe_parse_xml(xml_bytes)
    except ExtractionSecurityError:
        raise
    except (ET.ParseError, ValueError):
        return []
    lines: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "p":
            texts = [
                child.text
                for child in elem.iter()
                if child.tag.rsplit("}", 1)[-1] == "t" and child.text
            ]
            line = "".join(texts).strip()
            if line:
                lines.append(line)
    return lines


def extract_opendocument(data: bytes, ext: str, *, deep_ocr: bool = False) -> str:
    """Extract text from OpenDocument files (.odt, .ods, .odp)."""
    _check_zip_uncompressed_bounds(data)
    media_ocr: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "content.xml" not in zf.namelist():
            return ""
        root = _safe_parse_xml(_safe_zip_read(zf, "content.xml", _ARCHIVE_MAX_TOTAL_BYTES))
        media_ocr = _ocr_zip_media_entries(zf, ("pictures/",), deep_ocr=deep_ocr)

    parts: list[str] = []
    if ext == ".ods":
        for table in root.iter():
            if table.tag.rsplit("}", 1)[-1] != "table":
                continue
            sheet_name = next(
                (v for k, v in table.attrib.items() if k.rsplit("}", 1)[-1] == "name"),
                "Sheet",
            )
            parts.append(f"# Sheet: {sheet_name}")
            row_count = 0
            for row in table:
                if row.tag.rsplit("}", 1)[-1] != "table-row":
                    continue
                row_count += 1
                if row_count > 500:
                    parts.append("[sheet truncated at 500 rows]")
                    break
                cells: list[str] = []
                for cell in row:
                    if cell.tag.rsplit("}", 1)[-1] not in ("table-cell", "covered-table-cell"):
                        continue
                    cell_text = " ".join(t.strip() for t in cell.itertext() if t and t.strip())
                    cells.append(cell_text)
                if any(cells):
                    parts.append(" | ".join(cells))
    elif ext == ".odp":
        slide_idx = 0
        for page in root.iter():
            if page.tag.rsplit("}", 1)[-1] != "page":
                continue
            slide_idx += 1
            texts = [t.strip() for t in page.itertext() if t and t.strip()]
            parts.append(f"## Slide {slide_idx}\n" + ("\n".join(texts) if texts else "(empty slide)"))
    else:
        for elem in root.iter():
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag in ("h", "p"):
                text = "".join(elem.itertext()).strip()
                if text:
                    parts.append(text)
    if media_ocr:
        parts.extend(media_ocr)
    return "\n\n".join(parts)


def extract_rtf(data: bytes) -> str:
    """Strip RTF control groups and control words into clean plain text."""
    text = decode_text(data)
    # Remove destination groups like {\*\...}, {\fonttbl ...}, {\colortbl ...}, {\stylesheet ...}
    skip_destinations = {
        "fonttbl", "colortbl", "stylesheet", "pict", "object",
        "themedata", "colorschememapping", "latentstyles",
    }
    out: list[str] = []
    stack: list[tuple[bool, int]] = []
    skip = False
    uc = 1
    i = 0
    _rtf_dest_re = re.compile(r"\\([a-zA-Z]+)")
    _rtf_word_re = re.compile(r"([a-zA-Z]+)(-?\d+)? ?")
    _rtf_ctrl_re = re.compile(r"\\[a-zA-Z]+(?:-?\d+)? ?")
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "{":
            stack.append((skip, uc))
            i += 1
            # Check for \* or known non-content destination immediately after {
            if i < n and text[i] == "\\":
                if i + 1 < n and text[i + 1] == "*":
                    skip = True
                    i += 2
                else:
                    m = _rtf_dest_re.match(text, i)
                    if m and m.group(1).lower() in skip_destinations:
                        skip = True
        elif ch == "}":
            if stack:
                skip, uc = stack.pop()
            else:
                skip, uc = False, 1
            i += 1
        elif ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = text[i]
            if nxt in ("\\", "{", "}"):
                if not skip:
                    out.append(nxt)
                i += 1
            elif nxt == "'":
                hex_part = text[i + 1 : i + 3]
                if len(hex_part) == 2 and all(c in "0123456789abcdefABCDEF" for c in hex_part):
                    if not skip:
                        out.append(bytes([int(hex_part, 16)]).decode("cp1252", errors="replace"))
                    i += 3
                else:
                    i += 1
            elif nxt == "~":
                if not skip:
                    out.append(" ")
                i += 1
            elif nxt in ("\r", "\n"):
                if not skip:
                    out.append("\n")
                i += 1
            else:
                m = _rtf_word_re.match(text, i)
                if m:
                    word = m.group(1).lower()
                    param = m.group(2)
                    i = m.end()
                    if word == "uc" and param is not None:
                        try:
                            uc = min(16, max(0, int(param)))
                        except ValueError:
                            pass
                    elif word == "u" and param is not None:
                        if not skip:
                            try:
                                code = int(param)
                                if code < 0:
                                    code += 65536
                                if 0 <= code <= 0x10FFFF and not (0xD800 <= code <= 0xDFFF):
                                    out.append(chr(code))
                            except (ValueError, OverflowError):
                                pass
                        # Skip the next `uc` ANSI fallback character(s)
                        rem = uc
                        while rem > 0 and i < n:
                            if text[i] in ("\r", "\n"):
                                i += 1
                                continue
                            if text[i] in ("{", "}"):
                                break
                            if text[i] == "\\":
                                if i + 1 < n and text[i + 1] == "'" and i + 4 <= n:
                                    hex_part = text[i + 2 : i + 4]
                                    if all(c in "0123456789abcdefABCDEF" for c in hex_part):
                                        i += 4
                                        rem -= 1
                                        continue
                                if i + 1 < n and text[i + 1] in ("\\", "{", "}", "~", "-", "_"):
                                    i += 2
                                    rem -= 1
                                    continue
                                cm = _rtf_ctrl_re.match(text, i)
                                if cm:
                                    i = cm.end()
                                    rem -= 1
                                    continue
                            i += 1
                            rem -= 1
                    elif not skip:
                        if word in ("par", "line"):
                            out.append("\n")
                        elif word == "tab":
                            out.append("\t")
                else:
                    i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if not skip:
                out.append(ch)
            i += 1
    result = "".join(out)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def extract_epub(data: bytes, *, deep_ocr: bool = False) -> str:
    """Extract chapter text and metadata from an .epub ebook."""
    _check_zip_uncompressed_bounds(data)
    parts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        opf_path: str | None = None
        if "META-INF/container.xml" in names:
            try:
                croot = _safe_parse_xml(_safe_zip_read(zf, "META-INF/container.xml", _ARCHIVE_MAX_SINGLE_BYTES))
                for elem in croot.iter():
                    if elem.tag.rsplit("}", 1)[-1] == "rootfile" and elem.attrib.get("full-path"):
                        opf_path = elem.attrib["full-path"]
                        break
            except ExtractionSecurityError:
                raise
            except Exception:
                opf_path = None

        ordered_chapters: list[str] = []
        if opf_path and opf_path in names:
            try:
                opf_dir = posixpath.dirname(opf_path)
                oroot = _safe_parse_xml(_safe_zip_read(zf, opf_path, _ARCHIVE_MAX_SINGLE_BYTES))
                manifest: dict[str, str] = {}
                for elem in oroot.iter():
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag in ("title", "creator") and elem.text and elem.text.strip():
                        parts.append(f"{tag.capitalize()}: {elem.text.strip()}")
                    elif tag == "item" and elem.attrib.get("id") and elem.attrib.get("href"):
                        href = urllib.parse.unquote(elem.attrib["href"].split("#", 1)[0])
                        if not href:
                            continue
                        full = posixpath.normpath(posixpath.join(opf_dir, href))
                        if full not in names and href.startswith("/"):
                            full = posixpath.normpath(href.lstrip("/"))
                        manifest[elem.attrib["id"]] = full
                for elem in oroot.iter():
                    if elem.tag.rsplit("}", 1)[-1] == "itemref":
                        idref = elem.attrib.get("idref")
                        if idref and idref in manifest:
                            ordered_chapters.append(manifest[idref])
            except ExtractionSecurityError:
                raise
            except Exception:
                ordered_chapters = []

        ordered_chapters = [c for c in ordered_chapters if c in names]
        if not ordered_chapters:
            ordered_chapters = sorted(
                n for n in names if Path(n).suffix.lower() in (".xhtml", ".html", ".htm")
            )

        total_read = 0
        for chap in ordered_chapters[:100]:
            if chap not in names:
                continue
            remaining = _ARCHIVE_MAX_TOTAL_BYTES - total_read
            if remaining <= 0:
                break
            max_entry_bytes = min(_ARCHIVE_MAX_SINGLE_BYTES, remaining)
            try:
                chap_bytes = _safe_zip_read(zf, chap, max_entry_bytes)
                total_read += len(chap_bytes)
                raw_html = decode_text(chap_bytes)
                text = html_to_text(raw_html)
                if text:
                    parts.append(f"### {Path(chap).name}\n{text}")
            except ExtractionSecurityError:
                raise
            except ValueError:
                total_read += max_entry_bytes
                continue
            except Exception:
                continue
        # Also OCR embedded raster images inside the EPUB (scanned comics, diagrams, charts)
        parts.extend(_ocr_zip_media_entries(zf, ("",), deep_ocr=deep_ocr))
    return "\n\n".join(parts)


_MAX_EML_MIME_PARTS = 200


def _safe_eml_part_bytes(part, max_bytes: int = _ARCHIVE_MAX_SINGLE_BYTES) -> tuple[bytes | None, int]:
    """Check encoded MIME part size before decoding to prevent unbounded memory allocation."""
    raw_payload = part.get_payload(decode=False)
    if isinstance(raw_payload, list):
        return b"", 0
    if isinstance(raw_payload, str):
        cte = str(part.get("Content-Transfer-Encoding") or "").strip().lower()
        est_bytes = (len(raw_payload) * 3) // 4 if cte == "base64" else len(raw_payload)
        if est_bytes > max_bytes:
            return None, est_bytes
    elif isinstance(raw_payload, (bytes, bytearray)):
        if len(raw_payload) > max_bytes:
            return None, len(raw_payload)
    decoded = part.get_payload(decode=True) or b""
    if len(decoded) > max_bytes:
        return None, len(decoded)
    return decoded, len(decoded)


def extract_eml(data: bytes, *, _depth: int = 0, deep_ocr: bool = False) -> str:
    """Extract headers, body, and attachment listing from an .eml email file."""
    if _depth > 3:
        return "[Nested email depth limit reached]"
    msg = email.message_from_bytes(data, policy=email_policy.default)
    headers: list[str] = []
    for key in ("From", "To", "Cc", "Date", "Subject"):
        val = msg.get(key)
        if val:
            headers.append(f"{key}: {val}")

    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[str] = []
    att_text_blocks: list[str] = []
    att_images: list[tuple[str, bytes]] = []

    if msg.is_multipart():
        part_count = 0
        for part in msg.walk():
            part_count += 1
            if part_count > _MAX_EML_MIME_PARTS:
                attachments.append(f"- [truncated: exceeded {_MAX_EML_MIME_PARTS} MIME parts]")
                break
            disp = part.get_content_disposition()
            ctype = part.get_content_type()
            fname = part.get_filename()
            if disp == "attachment" or fname:
                payload, payload_size = _safe_eml_part_bytes(part, _ARCHIVE_MAX_SINGLE_BYTES)
                att_name = fname or "attachment"
                if payload is None:
                    attachments.append(f"- {att_name} ({ctype}, ~{payload_size} bytes, skipped: exceeds limit)")
                    continue
                attachments.append(f"- {att_name} ({ctype}, {len(payload)} bytes)")
                if payload:
                    is_svg = ctype == "image/svg+xml" or Path(att_name).suffix.lower() == ".svg"
                    if is_svg:
                        if len(att_text_blocks) < 8:
                            try:
                                inner = extract_svg(payload, deep_ocr=deep_ocr)
                            except Exception as exc:
                                if _is_security_or_limit_error(exc):
                                    raise
                                inner = ""
                            if inner:
                                att_text_blocks.append(f"[Attachment: {att_name}]\n{inner[:_ARCHIVE_MAX_FILE_CHARS]}")
                    elif (ctype.startswith("image/") or is_raster_image(att_name, payload)) and len(att_images) < _OCR_MAX_EMBEDDED_IMAGES:
                        att_images.append((att_name, payload))
                    elif len(att_text_blocks) < 8:
                        inner = _extract_archive_member(att_name, payload, _depth=_depth + 1, deep_ocr=deep_ocr)
                        if inner:
                            att_text_blocks.append(f"[Attachment: {att_name}]\n{inner[:_ARCHIVE_MAX_FILE_CHARS]}")
                continue
            if ctype == "text/plain":
                payload, _ = _safe_eml_part_bytes(part, _ARCHIVE_MAX_SINGLE_BYTES)
                if payload is None:
                    continue
                try:
                    content = part.get_content()
                    plain_parts.append(decode_text(bytes(content)) if isinstance(content, (bytes, bytearray)) else str(content))
                except Exception:
                    if payload:
                        plain_parts.append(decode_text(payload))
            elif ctype == "text/html":
                payload, _ = _safe_eml_part_bytes(part, _ARCHIVE_MAX_SINGLE_BYTES)
                if payload is None:
                    continue
                try:
                    content = part.get_content()
                    html_parts.append(decode_text(bytes(content)) if isinstance(content, (bytes, bytearray)) else str(content))
                except Exception:
                    if payload:
                        html_parts.append(decode_text(payload))
            elif ctype == "image/svg+xml":
                payload, _ = _safe_eml_part_bytes(part, _ARCHIVE_MAX_SINGLE_BYTES)
                if payload and len(att_text_blocks) < 8:
                    cid = str(part.get("Content-ID") or "").strip("<> ")
                    inline_name = cid or f"inline-svg-{len(att_text_blocks) + 1}.svg"
                    try:
                        inner = extract_svg(payload, deep_ocr=deep_ocr)
                    except Exception as exc:
                        if _is_security_or_limit_error(exc):
                            raise
                        inner = ""
                    if inner:
                        att_text_blocks.append(f"[Inline SVG: {inline_name}]\n{inner[:_ARCHIVE_MAX_FILE_CHARS]}")
            elif ctype.startswith("image/"):
                payload, _ = _safe_eml_part_bytes(part, _ARCHIVE_MAX_SINGLE_BYTES)
                if payload and len(att_images) < _OCR_MAX_EMBEDDED_IMAGES:
                    cid = str(part.get("Content-ID") or "").strip("<> ")
                    inline_name = cid or f"inline-image-{len(att_images) + 1}.{ctype.split('/', 1)[-1].split(';')[0] or 'png'}"
                    att_images.append((inline_name, payload))
    else:
        ctype = msg.get_content_type()
        try:
            body = msg.get_content()
        except Exception:
            decoded_body, _ = _safe_eml_part_bytes(msg, _ARCHIVE_MAX_TOTAL_BYTES)
            body = decode_text(decoded_body or b"")
        if isinstance(body, (bytes, bytearray)):
            body_text = decode_text(bytes(body))
        else:
            body_text = str(body)
        if ctype == "text/html":
            html_parts.append(body_text)
        else:
            plain_parts.append(body_text)

    if att_images:
        ocr_texts, _ = ocr_images_batch([raw for _, raw in att_images], max_frames_per_image=1, deep=deep_ocr)
        for (att_name, _), txt in zip(att_images, ocr_texts):
            if txt and txt.strip():
                att_text_blocks.append(f"[Attachment Image OCR: {att_name}]\n{txt.strip()}")

    sections: list[str] = []
    if headers:
        sections.append("\n".join(headers))
    plain_body = "\n\n".join(p.strip() for p in plain_parts if p and p.strip())
    html_body = "\n\n".join(
        cleaned for h in html_parts if h and (cleaned := html_to_text(h).strip())
    )
    if plain_body:
        sections.append(plain_body)
    if html_body:
        # Include HTML body whenever it differs from plain text so multipart/alternative cannot hide injections
        if not plain_body or re.sub(r"\s+", " ", html_body).casefold() != re.sub(r"\s+", " ", plain_body).casefold():
            sections.append(f"[HTML Body]\n{html_body}" if plain_body else html_body)
    if attachments:
        sections.append("Attachments:\n" + "\n".join(attachments))
    if att_text_blocks:
        sections.extend(att_text_blocks)
    return "\n\n".join(sections).strip()


def extract_ipynb(data: bytes, *, deep_ocr: bool = False) -> str:
    """Extract clean markdown, code cells, and text outputs without base64 bloat."""
    raw = decode_text(data)
    try:
        notebook = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(notebook, dict):
        return raw
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        return raw
    parts: list[str] = []
    cell_images: list[tuple[int, bytes]] = []
    for idx, cell in enumerate(cells[:200], start=1):
        if not isinstance(cell, dict):
            continue
        cell_type = str(cell.get("cell_type") or "code")
        source = cell.get("source")
        if isinstance(source, list):
            source_text = "".join(str(line) for line in source).strip()
        else:
            source_text = str(source or "").strip()
        if cell_type == "markdown":
            if source_text:
                parts.append(f"### Cell {idx} (markdown)\n{source_text}")
        else:
            if source_text:
                parts.append(f"### Cell {idx} ({cell_type})\n```python\n{source_text}\n```")
            outputs = cell.get("outputs")
            if isinstance(outputs, list):
                text_outs: list[str] = []
                for output in outputs[:8]:
                    if not isinstance(output, dict):
                        continue
                    if output.get("text"):
                        chunk = "".join(str(x) for x in output["text"]) if isinstance(output["text"], list) else str(output["text"])
                        text_outs.append(chunk.strip()[:1200])
                    elif isinstance(output.get("data"), dict):
                        out_data = output["data"]
                        if out_data.get("text/plain"):
                            plain = out_data["text/plain"]
                            chunk = "".join(str(x) for x in plain) if isinstance(plain, list) else str(plain)
                            text_outs.append(chunk.strip()[:1200])
                        if len(cell_images) < _OCR_MAX_EMBEDDED_IMAGES:
                            for mime_key in ("image/png", "image/jpeg"):
                                b64_val = out_data.get(mime_key)
                                if not b64_val:
                                    continue
                                b64_str = "".join(str(x) for x in b64_val) if isinstance(b64_val, list) else str(b64_val)
                                b64_compact = re.sub(r"\s+", "", b64_str)
                                if len(b64_compact) > (_ARCHIVE_MAX_SINGLE_BYTES * 4 // 3) + 64:
                                    continue
                                try:
                                    img_raw = base64.b64decode(b64_compact, validate=False)
                                    if _OCR_MIN_EMBEDDED_BYTES <= len(img_raw) <= _ARCHIVE_MAX_SINGLE_BYTES:
                                        cell_images.append((idx, img_raw))
                                        break
                                except Exception:
                                    continue
                if text_outs:
                    if not source_text:
                        parts.append(f"### Cell {idx} ({cell_type})")
                    parts.append("Output:\n" + "\n".join(text_outs))
    if cell_images:
        ocr_texts, _eng = ocr_images_batch([raw_img for _, raw_img in cell_images], max_frames_per_image=1, deep=deep_ocr)
        for (cell_idx, _), otxt in zip(cell_images, ocr_texts):
            if otxt and otxt.strip():
                parts.append(f"[Cell {cell_idx} Image Output OCR]\n{otxt.strip()}")
    return "\n\n".join(parts) if parts else raw


def extract_sqlite(data: bytes, name: str) -> str:
    """Inspect a SQLite database: table schemas, row counts, and sample rows."""
    if len(data) > 64 * 1024 * 1024:
        raise ExtractionSecurityError("SQLite database exceeds 64 MB inspection limit.")
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="hybim_db_", suffix=".sqlite", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
        db_uri = Path(tmp_path).resolve().as_uri() + "?mode=ro&immutable=1"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            conn.execute("PRAGMA trusted_schema = OFF")
            deadline = time.monotonic() + 2.5
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5000)
            cur = conn.cursor()
            tables = cur.execute(
                "SELECT name, type, sql FROM sqlite_master "
                "WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' "
                "AND (sql IS NULL OR UPPER(sql) NOT LIKE 'CREATE VIRTUAL TABLE%') "
                "ORDER BY name"
            ).fetchall()
            if not tables:
                return f"# SQLite Database: {name}\n(No user tables or views found.)"
            parts = [f"# SQLite Database: {name}", f"Tables/Views ({len(tables)}): " + ", ".join(t[0] for t in tables)]
            for tbl_name, obj_type, tbl_sql in tables[:30]:
                if time.monotonic() > deadline:
                    parts.append("\n[SQLite inspection timed out]")
                    break
                if str(obj_type).lower() != "table":
                    parts.append(f"\n## {tbl_name} (view)")
                    if tbl_sql:
                        parts.append(f"```sql\n{tbl_sql.strip()}\n```")
                    continue
                quoted = '"' + tbl_name.replace('"', '""') + '"'
                try:
                    count = cur.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]  # nosec B608 - table name is schema-derived and identifier-quoted.
                except Exception:
                    count = "?"
                parts.append(f"\n## {tbl_name} ({count} rows)")
                if tbl_sql:
                    parts.append(f"```sql\n{tbl_sql.strip()}\n```")
                try:
                    xinfo = cur.execute(f"PRAGMA table_xinfo({quoted})").fetchall()
                    safe_cols = [str(row[1]) for row in xinfo if len(row) >= 7 and int(row[6] or 0) in (0, 3)][:64]
                    if safe_cols:
                        col_exprs = []
                        for col_name in safe_cols:
                            qcol = '"' + col_name.replace('"', '""') + '"'
                            col_exprs.append(
                                f"CASE WHEN typeof({qcol}) = 'blob' THEN '<BLOB ' || length({qcol}) || 'B>' "
                                f"WHEN typeof({qcol}) = 'text' THEN substr({qcol}, 1, 2000) "
                                f"ELSE {qcol} END AS {qcol}"
                            )
                        rows = cur.execute(f"SELECT {', '.join(col_exprs)} FROM {quoted} LIMIT 25").fetchall()  # nosec B608 - table and column names are schema-derived and identifier-quoted.
                        cols = safe_cols
                    else:
                        rows = []
                        cols = []
                    if cols and rows:
                        parts.append("| " + " | ".join(cols) + " |")
                        parts.append("| " + " | ".join(["---"] * len(cols)) + " |")
                        for row in rows:
                            cells = []
                            for val in row:
                                if isinstance(val, bytes):
                                    s = f"<BLOB {len(val)}B>"
                                elif val is None:
                                    s = "NULL"
                                else:
                                    s = str(val).replace("\n", " ").replace("|", "\\|")
                                    if len(s) > 120:
                                        s = s[:117] + "..."
                                cells.append(s)
                            parts.append("| " + " | ".join(cells) + " |")
                except Exception:
                    pass
            return "\n".join(parts)
        finally:
            conn.close()
    finally:
        if tmp_path:
            for sidecar in ("", "-shm", "-wal"):
                try:
                    os.unlink(tmp_path + sidecar)
                except OSError:
                    pass


def _check_plist_expansion_bounds(
    obj,
    *,
    max_nodes: int = 10_000,
    max_depth: int = 32,
    max_bytes: int = 8 * 1024 * 1024,
) -> None:
    """Guard against binary plist DAG exponential expansion before JSON serialization."""
    stack: list[tuple[object, int]] = [(obj, 0)]
    visited = 0
    estimated_bytes = 0
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ExtractionSecurityError("Plist structure exceeds safe expansion limit.")
        visited += 1
        if visited > max_nodes:
            raise ExtractionSecurityError("Plist structure exceeds safe expansion limit.")
        if isinstance(node, str):
            estimated_bytes += len(node)
        elif isinstance(node, (bytes, bytearray)):
            estimated_bytes += len(node) * 4
        else:
            estimated_bytes += 16
        if estimated_bytes > max_bytes:
            raise ExtractionSecurityError("Plist structure exceeds safe expansion limit.")
        if isinstance(node, dict):
            next_depth = depth + 1
            for k, v in node.items():
                if visited + len(stack) >= max_nodes:
                    raise ExtractionSecurityError("Plist structure exceeds safe expansion limit.")
                stack.append((k, next_depth))
                stack.append((v, next_depth))
        elif isinstance(node, (list, tuple, set)):
            next_depth = depth + 1
            for item in node:
                if visited + len(stack) >= max_nodes:
                    raise ExtractionSecurityError("Plist structure exceeds safe expansion limit.")
                stack.append((item, next_depth))


def extract_plist(data: bytes) -> str:
    if len(data) > _ARCHIVE_MAX_TOTAL_BYTES:
        raise ExtractionSecurityError("Plist payload exceeds safe size limit.")
    if not data.startswith(b"bplist00"):
        _check_xml_entities_safe(data)
    obj = plistlib.loads(data)
    _check_plist_expansion_bounds(obj)
    return json.dumps(obj, indent=2, default=str, ensure_ascii=False)


def extract_numpy(data: bytes, ext: str, name: str) -> str:
    import numpy as np

    buf = io.BytesIO(data)
    if ext == ".npy" or data.startswith(b"\x93NUMPY"):
        if len(data) > 64 * 1024 * 1024:
            raise ExtractionSecurityError("NumPy .npy file exceeds 64 MB in-memory inspection limit.")
        arr = np.load(buf, allow_pickle=False)
        return _summarize_ndarray(name, arr)
    _check_zip_uncompressed_bounds(data)
    parts = [f"# NumPy Archive: {name}"]
    with np.load(buf, allow_pickle=False) as archive:
        for key in list(archive.files)[:30]:
            parts.append(_summarize_ndarray(key, archive[key]))
    return "\n\n".join(parts)


def _summarize_ndarray(label: str, arr) -> str:
    import numpy as np

    lines = [f"## Array: {label}", f"Shape: {arr.shape}, Dtype: {arr.dtype}, Size: {arr.size}"]
    if np.issubdtype(arr.dtype, np.number) and arr.size > 0:
        try:
            lines.append(
                f"Min: {np.nanmin(arr)}, Max: {np.nanmax(arr)}, Mean: {np.nanmean(arr):.6g}, Std: {np.nanstd(arr):.6g}"
            )
        except Exception:
            pass
    with np.printoptions(threshold=40, edgeitems=4, linewidth=120):
        lines.append("Sample:\n" + str(arr))
    return "\n".join(lines)


def extract_parquet(data: bytes, name: str) -> str:
    if len(data) > 64 * 1024 * 1024:
        raise ExtractionSecurityError("Parquet file exceeds 64 MB in-memory inspection limit.")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        return (
            f"# Parquet Dataset: {name}\n"
            "Note: This Parquet file could not be read on this system.\n\n"
            + extract_binary_summary(data, name)
        )
    table = pq.ParquetFile(io.BytesIO(data))
    schema = table.schema_arrow
    preview_cols = schema.names[:40]
    metadata = table.metadata
    lines = [
        f"# Parquet Dataset: {name}",
        f"Rows: {metadata.num_rows}, Columns: {len(schema)}",
        "Columns: " + ", ".join(f"{field.name} ({field.type})" for field in list(schema)[:40]),
    ]
    if not metadata.num_rows:
        return "\n".join(lines)
    max_decoded_bytes = 64 * 1024 * 1024
    # Stop before reading a row group that would exceed the decoded-byte budget.
    groups = []
    rows = 0
    decoded = 0
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        decoded += group.total_byte_size
        if decoded > max_decoded_bytes:
            break
        groups.append(index)
        rows += group.num_rows
        if rows >= 50:
            break
    if not rows:
        return "\n".join([*lines, "Row preview exceeds the 64 MB inspection limit."])
    actual_bytes = 0
    collected_batches = []
    collected_rows = 0
    exceeded_budget = False
    for batch in table.iter_batches(batch_size=50, row_groups=groups, columns=preview_cols):
        batch_bytes = int(getattr(batch, "nbytes", 0) or 0)
        actual_bytes += batch_bytes
        if actual_bytes > max_decoded_bytes:
            exceeded_budget = True
            break
        collected_batches.append(batch)
        collected_rows += batch.num_rows
        if collected_rows >= 50:
            break
    if exceeded_budget and not collected_batches:
        raise ExtractionSecurityError("Parquet decompressed batch exceeds 64 MB inspection limit.")
    if collected_batches:
        import pyarrow as pa

        preview_tbl = pa.Table.from_batches(collected_batches).slice(0, 50)
        col_dict = preview_tbl.to_pydict()
        col_names = list(col_dict.keys())
        preview_lines: list[str] = []
        if col_names:
            preview_lines.append(" | ".join(str(c) for c in col_names))
            preview_lines.append(" | ".join("---" for _ in col_names))
            for r_idx in range(preview_tbl.num_rows):
                row_vals = []
                for c in col_names:
                    val = col_dict[c][r_idx]
                    s = "NULL" if val is None else str(val).replace("\n", " ").replace("|", "\\|")
                    if len(s) > 200:
                        s = s[:197] + "..."
                    row_vals.append(s)
                preview_lines.append(" | ".join(row_vals))
        preview_str = "\n".join(preview_lines)
        if len(preview_str.encode("utf-8", errors="ignore")) > max_decoded_bytes:
            raise ExtractionSecurityError("Parquet preview text exceeds 64 MB inspection limit.")
        lines.extend((f"\nFirst {preview_tbl.num_rows} rows:", preview_str))
    return "\n".join(lines)


def extract_archive(data: bytes, ext: str, name: str, *, deep_ocr: bool = False) -> str:
    """Safely inspect and extract readable text from .zip, .tar*, .gz, .bz2, and .xz archives."""
    lower_name = name.lower()
    if ext == ".gz" and not lower_name.endswith((".tar.gz", ".tgz")):
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gf:
            raw = gf.read(_ARCHIVE_MAX_TOTAL_BYTES + 1)
        truncated = len(raw) > _ARCHIVE_MAX_TOTAL_BYTES
        decompressed = raw[:_ARCHIVE_MAX_TOTAL_BYTES]
        inner_name = name[:-3] if lower_name.endswith(".gz") else f"{name}.out"
        if is_probably_text(decompressed):
            text = decode_text(decompressed)
            if truncated:
                text += "\n[archive truncated]"
            return f"# GZIP Archive: {name} (inner: {inner_name})\n\n" + text
        return extract_binary_summary(decompressed, inner_name)

    if ext == ".bz2" and not lower_name.endswith((".tar.bz2", ".tbz2", ".tbz")):
        with bz2.BZ2File(io.BytesIO(data), mode="rb") as bf:
            raw = bf.read(_ARCHIVE_MAX_TOTAL_BYTES + 1)
        truncated = len(raw) > _ARCHIVE_MAX_TOTAL_BYTES
        decompressed = raw[:_ARCHIVE_MAX_TOTAL_BYTES]
        inner_name = name[:-4] if lower_name.endswith(".bz2") else f"{name}.out"
        if is_probably_text(decompressed):
            text = decode_text(decompressed)
            if truncated:
                text += "\n[archive truncated]"
            return f"# BZIP2 Archive: {name} (inner: {inner_name})\n\n" + text
        return extract_binary_summary(decompressed, inner_name)

    if ext in (".xz", ".lzma") and not lower_name.endswith((".tar.xz", ".txz", ".tar.lzma")):
        with lzma.LZMAFile(io.BytesIO(data), mode="rb") as lf:
            raw = lf.read(_ARCHIVE_MAX_TOTAL_BYTES + 1)
        truncated = len(raw) > _ARCHIVE_MAX_TOTAL_BYTES
        decompressed = raw[:_ARCHIVE_MAX_TOTAL_BYTES]
        if lower_name.endswith(".xz"):
            inner_name = name[:-3]
        elif lower_name.endswith(".lzma"):
            inner_name = name[:-5]
        else:
            inner_name = f"{name}.out"
        if is_probably_text(decompressed):
            text = decode_text(decompressed)
            if truncated:
                text += "\n[archive truncated]"
            return f"# XZ Archive: {name} (inner: {inner_name})\n\n" + text
        return extract_binary_summary(decompressed, inner_name)

    entries_tree: list[str] = []
    file_blocks: list[str] = []
    archive_images: list[tuple[str, bytes]] = []
    total_read = 0
    files_read = 0

    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if len(infos) > 2000:
                raise ExtractionSecurityError(f"ZIP archive contains too many entries ({len(infos)} > 2000).")
            for info in infos[:_ARCHIVE_MAX_ENTRIES]:
                entries_tree.append(f"- {info.filename} ({info.file_size} bytes)")
            if len(infos) > _ARCHIVE_MAX_ENTRIES:
                entries_tree.append(f"... and {len(infos) - _ARCHIVE_MAX_ENTRIES} more entries")
            for info in infos:
                if info.is_dir() or files_read >= _ARCHIVE_MAX_FILES_READ:
                    continue
                if info.file_size < 0 or info.file_size > _ARCHIVE_MAX_SINGLE_BYTES:
                    continue
                remaining = _ARCHIVE_MAX_TOTAL_BYTES - total_read
                if remaining <= 0:
                    break
                if info.file_size > remaining:
                    continue
                max_entry_bytes = min(_ARCHIVE_MAX_SINGLE_BYTES, remaining)
                try:
                    raw = _safe_zip_read(zf, info, max_entry_bytes)
                except ValueError:
                    total_read += max_entry_bytes
                    continue
                except Exception:
                    continue
                if not raw:
                    continue
                total_read += len(raw)
                if is_raster_image(info.filename, raw):
                    if len(archive_images) < _OCR_MAX_EMBEDDED_IMAGES and len(raw) >= _OCR_MIN_EMBEDDED_BYTES:
                        archive_images.append((info.filename, raw))
                    continue
                inner_text = _extract_archive_member(info.filename, raw, deep_ocr=deep_ocr)
                if inner_text:
                    files_read += 1
                    snippet = inner_text[:_ARCHIVE_MAX_FILE_CHARS]
                    if len(inner_text) > _ARCHIVE_MAX_FILE_CHARS:
                        snippet += "\n[entry truncated]"
                    file_blocks.append(f"### {info.filename}\n{snippet}")
    else:
        # Stream TAR headers incrementally so compressed tar bombs cannot exhaust CPU/RAM in getmembers().
        seen_entries = 0
        total_header_bytes = 0
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|*") as tf:
            for member in tf:
                seen_entries += 1
                total_header_bytes += max(0, int(member.size or 0))
                if seen_entries > _ARCHIVE_MAX_ENTRIES * 2 or total_header_bytes > _ARCHIVE_MAX_TOTAL_BYTES * 2:
                    entries_tree.append("... [archive scan stopped at safe size/entry limit]")
                    break
                if seen_entries <= _ARCHIVE_MAX_ENTRIES:
                    entries_tree.append(f"- {member.name} ({member.size} bytes)")
                elif seen_entries == _ARCHIVE_MAX_ENTRIES + 1:
                    entries_tree.append("... more entries omitted")
                if not member.isfile() or files_read >= _ARCHIVE_MAX_FILES_READ:
                    continue
                if member.size <= 0 or member.size > _ARCHIVE_MAX_SINGLE_BYTES:
                    continue
                remaining = _ARCHIVE_MAX_TOTAL_BYTES - total_read
                if remaining <= 0:
                    continue
                if member.size > remaining:
                    continue
                fobj = tf.extractfile(member)
                if not fobj:
                    continue
                max_entry_bytes = min(_ARCHIVE_MAX_SINGLE_BYTES, remaining)
                try:
                    with fobj:
                        raw = fobj.read(max_entry_bytes + 1)
                except Exception:
                    continue
                if len(raw) > max_entry_bytes:
                    total_read += max_entry_bytes
                    continue
                total_read += len(raw)
                if is_raster_image(member.name, raw):
                    if len(archive_images) < _OCR_MAX_EMBEDDED_IMAGES and len(raw) >= _OCR_MIN_EMBEDDED_BYTES:
                        archive_images.append((member.name, raw))
                    continue
                inner_text = _extract_archive_member(member.name, raw, deep_ocr=deep_ocr)
                if inner_text:
                    files_read += 1
                    snippet = inner_text[:_ARCHIVE_MAX_FILE_CHARS]
                    if len(inner_text) > _ARCHIVE_MAX_FILE_CHARS:
                        snippet += "\n[entry truncated]"
                    file_blocks.append(f"### {member.name}\n{snippet}")

    if archive_images:
        ocr_texts, _ = ocr_images_batch([raw for _, raw in archive_images], max_frames_per_image=1, deep=deep_ocr)
        for (img_name, _), txt in zip(archive_images, ocr_texts):
            if txt and txt.strip():
                file_blocks.append(f"### {img_name} [Image OCR]\n{txt.strip()}")

    sections = [f"# Archive: {name}", "## Contents\n" + ("\n".join(entries_tree) or "(empty archive)")]
    if file_blocks:
        sections.append("## Extracted Files\n\n" + "\n\n".join(file_blocks))
    return "\n\n".join(sections)


def _extract_archive_member(member_name: str, raw: bytes, *, _depth: int = 0, deep_ocr: bool = False) -> str:
    if _depth > 3:
        return ""
    ext = Path(member_name).suffix.lower()
    base = Path(member_name).name.lower()
    if ext == ".pdf":
        try:
            text, _ = extract_pdf(raw, deep_ocr=deep_ocr)
            return text
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext in (".docx", ".docm"):
        try:
            return extract_docx(raw, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext in (".xlsx", ".xlsm"):
        try:
            return extract_xlsx(raw, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext in (".pptx", ".pptm"):
        try:
            return extract_pptx(raw, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext in (".odt", ".ods", ".odp"):
        try:
            return extract_opendocument(raw, ext, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext == ".rtf" or raw.startswith(b"{\\rtf"):
        try:
            return extract_rtf(raw)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext == ".eml":
        try:
            return extract_eml(raw, _depth=_depth + 1, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext == ".ipynb":
        try:
            return extract_ipynb(raw, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext == ".svg":
        try:
            return extract_svg(raw, deep_ocr=deep_ocr)
        except Exception as exc:
            if _is_security_or_limit_error(exc):
                raise
            return ""
    if ext in TEXT_EXTS or base in TEXT_FILENAMES or is_probably_text(raw):
        return decode_text(raw).strip()
    return ""


def _legacy_office_picture_ocr(data: bytes, *, deep: bool) -> tuple[list[str], list[float], str]:
    """Recognize intact PNG/JPEG payloads in older Office files, within the Office media limits."""
    from PIL import Image

    images = []
    pos = 0
    signature = re.compile(rb"\x89PNG\r\n\x1a\n|\xff\xd8\xff")
    for _ in range(_OCR_MAX_EMBEDDED_IMAGES * 4):
        match = signature.search(data, pos)
        if not match or len(images) >= _OCR_MAX_EMBEDDED_IMAGES:
            break
        pos = match.end()
        marker = b"IEND\xaeB\x60\x82" if match[0].startswith(b"\x89") else b"\xff\xd9"
        end = data.find(marker, pos, match.start() + _OFFICE_MEDIA_MAX_BYTES)
        if end < 0:
            continue
        raw = data[match.start():end + len(marker)]
        try:
            with Image.open(io.BytesIO(raw)) as picture:
                if picture.width * picture.height > _MAX_IMAGE_PIXELS:
                    raise ExtractionSecurityError("Embedded image exceeds the pixel limit.")
                picture.verify()
        except (OSError, SyntaxError):
            continue
        images.append(raw)
        pos = end + len(marker)
    return ocr_images_batch_with_meta(images, max_frames_per_image=1, deep=deep)


def _extract_legacy_ole_text(data: bytes, name: str, ext: str) -> str:
    """Best-effort text extraction from legacy binary Office files (.doc/.xls/.ppt)."""
    # Extract UTF-16LE runs (common in Word/PowerPoint/Excel BIFF) and ASCII runs
    utf16_runs: list[str] = []
    for match in re.finditer(rb"(?:[\x20-\x7e]\x00){6,}", data):
        try:
            s = match.group(0).decode("utf-16le").strip()
            if len(s) >= 6:
                utf16_runs.append(s)
        except Exception:
            pass
    ascii_runs: list[str] = []
    for match in re.finditer(rb"[\x20-\x7e\t]{8,}", data):
        s = match.group(0).decode("ascii", errors="ignore").strip()
        # Filter out common OLE structural noise
        if len(s) >= 8 and not s.startswith(("Root Entry", "Microsoft ", "WordDocument", "SummaryInformation")):
            ascii_runs.append(s)

    seen: set[str] = set()
    cleaned: list[str] = []
    for run in (utf16_runs if len(utf16_runs) >= 3 else utf16_runs + ascii_runs):
        if run not in seen:
            seen.add(run)
            cleaned.append(run)
        if len(cleaned) >= 400:
            break

    header = (
        f"# Legacy Office File: {name} ({ext})\n"
        f"Note: Best-effort text extracted from legacy binary format ({len(data)} bytes).\n\n"
    )
    if cleaned:
        return header + "\n".join(cleaned)
    return extract_binary_summary(data, name)


def extract_binary_summary(data: bytes, name: str) -> str:
    """Fallback inspector for any binary or media file so the model can still read its metadata."""
    ext = Path(name).suffix.lower()
    magic = detect_magic_type(data, name)
    mime, _ = mimetypes.guess_type(name)
    sha256 = hashlib.sha256(data).hexdigest()[:16]

    lines = [
        f"# Binary File Inspection: {name}",
        f"- Detected Type: {magic}",
        f"- Extension: {ext or '(none)'}",
        f"- MIME Type: {mime or 'application/octet-stream'}",
        f"- Size: {len(data):,} bytes",
        f"- SHA-256 (prefix): {sha256}",
    ]

    # WAV audio metadata via stdlib
    if ext == ".wav" or (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                duration = frames / rate if rate else 0.0
                lines.append(
                    f"- Audio: {wf.getnchannels()} ch, {rate} Hz, {wf.getsampwidth() * 8}-bit, {duration:.2f}s"
                )
        except Exception:
            pass

    # First 96 bytes hex header
    head = data[:96]
    hex_str = " ".join(f"{b:02x}" for b in head)
    lines.append(f"\nHeader (first {len(head)} bytes hex):\n`{hex_str}`")

    # Readable ASCII strings sample
    strings: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(rb"[\x20-\x7e]{6,}", data[:512 * 1024]):
        s = match.group(0).decode("ascii", errors="ignore").strip()
        if s and s not in seen:
            seen.add(s)
            strings.append(s[:160])
        if len(strings) >= 60:
            break
    if strings:
        lines.append("\nExtracted readable strings (sample):\n" + "\n".join(strings))

    return "\n".join(lines)


def _is_security_or_limit_error(exc: Exception) -> bool:
    """Return True when an exception represents a security policy or resource limit rejection."""
    if isinstance(exc, ExtractionSecurityError):
        return True
    try:
        from PIL import Image as _PILImage

        if isinstance(exc, (_PILImage.DecompressionBombError, _PILImage.DecompressionBombWarning)):
            return True
    except Exception:
        pass
    if not isinstance(exc, ValueError):
        return False
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "disallowed",
            "security",
            "exceed",
            "too many",
            "safe size",
            "safe limit",
            "password",
            "encrypted",
            "cryptography",
            "protected",
            "uncompressed",
            "decompressed",
            "dtd",
            "entity",
        )
    )


def _corrupt_document_fallback(data: bytes, name: str, fmt: str, exc: Exception) -> dict:
    # Fail closed: never mask security or resource-limit rejections (e.g. DecompressionBombError) as corrupt files.
    if _is_security_or_limit_error(exc):
        raise exc
    note = f"[Warning: Corrupt or malformed {fmt} file. Some contents could not be read.]\n\n"
    return {
        "kind": "document",
        "text": note + extract_binary_summary(data, name),
        "format": fmt,
    }


def _active_ocr_engine_name() -> str:
    """Return the active primary offline OCR engine display name."""
    if _get_rapidocr_engine() is not None:
        return "RapidOCR (PP-OCRv4)"
    if sys.platform == "win32":
        return "Windows OCR"
    return "Offline OCR"


def extract_any_file(name: str, data: bytes, *, deep_ocr: bool = False) -> dict:
    """Extract readable content (including offline OCR for images & scanned docs) from any uploaded file.

    Returns a dict:
      - {"kind": "image", "image_bytes": bytes, "format": str, "text": str, "ocr_text": str, "metadata_text": str, "ocr_engine": str, "ocr_confidence": float, "ocr_used": bool}
      - {"kind": "document", "text": str, "format": str, "ocr_used": bool, "ocr_engine": str, "ocr_confidence": float}
    """
    ext = Path(name).suffix.lower()
    lower_name = Path(name).name.lower()

    # 1. Raster images — extract both image bytes AND offline OCR + hidden metadata text
    if is_raster_image(name, data):
        img_info = extract_image_text(data, name, deep=deep_ocr)
        return {
            "kind": "image",
            "image_bytes": data,
            "format": ext.lstrip(".").upper() or "IMAGE",
            "text": img_info["text"],
            "ocr_text": img_info["ocr_text"],
            "metadata_text": img_info["metadata_text"],
            "ocr_engine": img_info["ocr_engine"],
            "ocr_confidence": img_info.get("ocr_confidence", 0.0),
            "ocr_used": img_info["ocr_used"],
        }

    # 2. PDF (text + rendered scanned/vector page OCR + embedded image OCR)
    if ext == ".pdf" or data.startswith(b"%PDF-"):
        try:
            text, fallback_img, pdf_ocr_meta = extract_pdf_with_meta(data, deep_ocr=deep_ocr)
            ocr_used = bool(pdf_ocr_meta.get("ocr_used")) or bool("[Page " in text and "OCR]" in text)
            engine_name = str(pdf_ocr_meta.get("ocr_engine") or (_active_ocr_engine_name() if ocr_used else ""))
            ocr_conf = float(pdf_ocr_meta.get("ocr_confidence") or 0.0)
            if fallback_img is not None:
                ocr_text = text.strip()
                if not ocr_text:
                    img_info = extract_image_text(fallback_img, name, deep=deep_ocr)
                    ocr_text = img_info["text"]
                    ocr_used = img_info["ocr_used"]
                    engine_name = img_info.get("ocr_engine", "")
                    ocr_conf = float(img_info.get("ocr_confidence", 0.0))
                return {
                    "kind": "image",
                    "image_bytes": fallback_img,
                    "format": "PDF (scanned)",
                    "text": ocr_text,
                    "ocr_text": ocr_text,
                    "metadata_text": "",
                    "ocr_engine": engine_name,
                    "ocr_confidence": round(ocr_conf, 4),
                    "ocr_used": ocr_used,
                }
            return {
                "kind": "document",
                "text": text,
                "format": "PDF",
                "ocr_used": ocr_used,
                "ocr_engine": engine_name,
                "ocr_confidence": round(ocr_conf, 4),
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "PDF", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "PDF", exc)

    # 3. Office & OpenDocument
    if ext in (".docx", ".docm"):
        try:
            text = extract_docx(data, deep_ocr=deep_ocr)
            ocr_used = "[Embedded Image OCR:" in text
            return {
                "kind": "document",
                "text": text or extract_binary_summary(data, name),
                "format": "DOCX",
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "DOCX", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "DOCX", exc)
    if ext in (".xlsx", ".xlsm"):
        try:
            text = extract_xlsx(data, deep_ocr=deep_ocr)
            ocr_used = "[Embedded Image OCR:" in text
            return {
                "kind": "document",
                "text": text or extract_binary_summary(data, name),
                "format": "XLSX",
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "XLSX", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "XLSX", exc)
    if ext in (".pptx", ".pptm"):
        try:
            text = extract_pptx(data, deep_ocr=deep_ocr)
            ocr_used = "[Embedded Image OCR:" in text
            return {
                "kind": "document",
                "text": text or extract_binary_summary(data, name),
                "format": "PPTX",
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "PPTX", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "PPTX", exc)
    if ext in (".odt", ".ods", ".odp"):
        fmt = ext.lstrip(".").upper()
        try:
            text = extract_opendocument(data, ext, deep_ocr=deep_ocr)
            ocr_used = "[Embedded Image OCR:" in text
            return {
                "kind": "document",
                "text": text or extract_binary_summary(data, name),
                "format": fmt,
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, fmt, exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, fmt, exc)
    if ext == ".rtf" or data.startswith(b"{\\rtf"):
        try:
            text = extract_rtf(data)
            return {"kind": "document", "text": text or extract_binary_summary(data, name), "format": "RTF", "ocr_used": False}
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "RTF", exc)
    if ext in (".doc", ".xls", ".ppt") or data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        fmt = ext.lstrip(".").upper() or "OLE"
        try:
            text = _extract_legacy_ole_text(data, name, ext or ".ole")
            if ext in (".doc", ".ppt") and data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
                texts, scores, engine = _legacy_office_picture_ocr(data, deep=deep_ocr)
                hits = [(words, score) for words, score in zip(texts, scores) if words.strip()]
                if hits:
                    blocks = [f"[Embedded Image OCR: picture {i}]\n{words}" for i, (words, _) in enumerate(hits, 1)]
                    return {"kind": "document", "text": "\n\n".join([text, *blocks]), "format": fmt,
                            "ocr_used": True, "ocr_engine": engine,
                            "ocr_confidence": statistics.mean(score for _, score in hits)}
            return {"kind": "document", "text": text, "format": fmt, "ocr_used": False}
        except Exception as exc:
            return _corrupt_document_fallback(data, name, fmt, exc)

    # 4. Ebooks, Email / Web Archives, Notebooks, Property Lists, SVG
    if ext == ".epub":
        try:
            text = extract_epub(data, deep_ocr=deep_ocr)
            ocr_used = "[Embedded Image OCR:" in text
            return {
                "kind": "document",
                "text": text or extract_binary_summary(data, name),
                "format": "EPUB",
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "EPUB", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "EPUB", exc)
    if ext in (".eml", ".mht", ".mhtml"):
        fmt = "MHTML" if ext in (".mht", ".mhtml") else "EML"
        try:
            text = extract_eml(data, deep_ocr=deep_ocr)
            ocr_used = "[Attachment Image OCR:" in text
            return {
                "kind": "document",
                "text": text or decode_text(data),
                "format": fmt,
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, fmt, exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, fmt, exc)
    if ext == ".ipynb":
        try:
            text = extract_ipynb(data, deep_ocr=deep_ocr)
            ocr_used = "Image Output OCR]" in text
            return {
                "kind": "document",
                "text": text,
                "format": "IPYNB",
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "IPYNB", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "IPYNB", exc)
    if ext == ".svg":
        try:
            text = extract_svg(data, deep_ocr=deep_ocr)
            ocr_used = "[Embedded SVG Image OCR" in text
            return {
                "kind": "document",
                "text": text,
                "format": "SVG",
                "ocr_used": ocr_used,
                "ocr_engine": _active_ocr_engine_name() if ocr_used else "",
            }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "SVG", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "SVG", exc)
    if ext == ".plist" or data.startswith(b"bplist00"):
        try:
            return {"kind": "document", "text": extract_plist(data), "format": "PLIST", "ocr_used": False}
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "PLIST", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "PLIST", exc)

    # 5. Databases & Scientific/Columnar Data
    if ext in (".sqlite", ".sqlite3", ".db") or data.startswith(b"SQLite format 3\x00"):
        try:
            return {"kind": "document", "text": extract_sqlite(data, name), "format": "SQLITE", "ocr_used": False}
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "SQLITE", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "SQLITE", exc)
    if ext in (".npy", ".npz") or data.startswith(b"\x93NUMPY"):
        try:
            np_ext = ".npy" if data.startswith(b"\x93NUMPY") else (ext or ".npy")
            return {"kind": "document", "text": extract_numpy(data, np_ext, name), "format": np_ext.lstrip(".").upper(), "ocr_used": False}
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "NUMPY", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "NUMPY", exc)
    if ext == ".parquet" or data.startswith(b"PAR1"):
        try:
            return {"kind": "document", "text": extract_parquet(data, name), "format": "PARQUET", "ocr_used": False}
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, "PARQUET", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, "PARQUET", exc)

    # 6. Archives (.zip, .tar, .tar.gz, .tgz, .tar.bz2, .tar.xz, .gz, .bz2, .xz, .lzma)
    if ext in (".zip", ".tar", ".tgz", ".tbz2", ".tbz", ".txz", ".gz", ".bz2", ".xz", ".lzma") or lower_name.endswith(
        (".tar.gz", ".tar.bz2", ".tar.xz", ".tar.lzma")
    ):
        try:
            if ext == ".zip" or zipfile.is_zipfile(io.BytesIO(data)):
                txt = extract_archive(data, ".zip", name, deep_ocr=deep_ocr)
                return {"kind": "document", "text": txt, "format": "ZIP", "ocr_used": "[Image OCR]" in txt}
            if lower_name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tbz", ".tar.xz", ".txz", ".tar.lzma", ".tar")):
                txt = extract_archive(data, ".tar", name, deep_ocr=deep_ocr)
                return {"kind": "document", "text": txt, "format": "TAR", "ocr_used": "[Image OCR]" in txt}
            if ext == ".gz" or data.startswith(b"\x1f\x8b\x08"):
                return {"kind": "document", "text": extract_archive(data, ".gz", name), "format": "GZIP", "ocr_used": False}
            if ext == ".bz2" or data.startswith(b"BZh"):
                return {"kind": "document", "text": extract_archive(data, ".bz2", name), "format": "BZIP2", "ocr_used": False}
            if ext in (".xz", ".lzma") or data.startswith(b"\xfd7zXZ\x00"):
                return {
                    "kind": "document",
                    "text": extract_archive(data, ext if ext in (".xz", ".lzma") else ".xz", name),
                    "format": "XZ",
                    "ocr_used": False,
                }
        except ValueError as exc:
            if _is_security_or_limit_error(exc):
                raise
            return _corrupt_document_fallback(data, name, ext.lstrip(".").upper() or "ARCHIVE", exc)
        except Exception as exc:
            return _corrupt_document_fallback(data, name, ext.lstrip(".").upper() or "ARCHIVE", exc)

    # 7. Plain text, code, config, markup, or auto-detected UTF-8/text files
    if ext in TEXT_EXTS or lower_name in TEXT_FILENAMES or is_probably_text(data):
        try:
            text = decode_text(data)
            fmt = ext.lstrip(".").upper() if ext else "TEXT"
            return {"kind": "document", "text": text, "format": fmt, "ocr_used": False}
        except Exception:
            pass

    # 8. Universal binary fallback (never reject any file)
    return {
        "kind": "document",
        "text": extract_binary_summary(data, name),
        "format": ext.lstrip(".").upper() or "BINARY",
        "ocr_used": False,
    }
