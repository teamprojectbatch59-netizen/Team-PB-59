"""Regression tests for bugs identified and fixed in the full project audit."""

from __future__ import annotations

import io
import math
from pathlib import Path
import plistlib
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import app as app_module
import file_extractor as fe
from guard_pipeline import GuardPipeline, _IDENTITY_CALIBRATION, preprocess_prompt


class FileExtractorSecurityRegressions(unittest.TestCase):
    def test_binary_plist_dag_expansion_blocked(self):
        """[CRITICAL-1] Shared-reference bplist expanding beyond 8 MB must be rejected."""
        big_str = "A" * 200_000
        payload = plistlib.dumps([big_str] * 100, fmt=plistlib.FMT_BINARY)
        self.assertLess(len(payload), 1_000_000)
        with self.assertRaises(fe.ExtractionSecurityError):
            fe.extract_plist(payload)

    def test_svg_active_re_allows_benign_attributes_and_blocks_entity_encoded_xss(self):
        """[HIGH-7] Benign SVG attributes (exponent, font, content) and W3C DOCTYPE pass; entity XSS / foreignObject fail."""
        benign_svg = (
            b'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" '
            b'"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">'
            b'<svg xmlns="http://www.w3.org/2000/svg" contentStyleType="text/css">'
            b'<feFuncR type="gamma" exponent="1"/>'
            b'<text font="Inter" content="ok">Safe chart</text></svg>'
        )
        # Should not raise
        app_module._validate_upload_security("chart.svg", benign_svg)

        entity_xss_svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg">'
            b'<a href="&#106;avascript:alert(1)"><text>Click</text></a></svg>'
        )
        with self.assertRaises(app_module._UploadSecurityError):
            app_module._validate_upload_security("xss.svg", entity_xss_svg)

        foreign_obj_svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg">'
            b'<foreignObject><body>hi</body></foreignObject></svg>'
        )
        with self.assertRaises(app_module._UploadSecurityError):
            app_module._validate_upload_security("fo.svg", foreign_obj_svg)

    def test_pptx_truncates_cleanly_on_budget_exhaustion(self):
        """[HIGH-6] extract_pptx should truncate cleanly instead of raising when remaining budget is small."""
        buf = io.BytesIO()
        slide_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>'
            + ("Hello slide text. " * 200)
            + '</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>'
        )
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("ppt/slides/slide1.xml", slide_xml)
            zf.writestr("ppt/slides/slide2.xml", slide_xml)
        with patch.object(fe, "_ARCHIVE_MAX_TOTAL_BYTES", len(slide_xml) + 200):
            text = fe.extract_pptx(buf.getvalue())
        self.assertIn("Hello slide text.", text)
        self.assertIn("[Presentation truncated]", text)

    def test_sqlite_excludes_virtual_tables(self):
        """[MEDIUM] extract_sqlite skips virtual tables and sets trusted_schema = OFF."""
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tf:
            db_path = tf.name
        try:
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("CREATE TABLE normal_tbl(id INT, label TEXT)")
                conn.execute("INSERT INTO normal_tbl VALUES (1, 'VisibleRow')")
                conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(body)")
                conn.execute("INSERT INTO docs_fts VALUES ('SecretFTS')")
                conn.commit()
            finally:
                conn.close()
            extracted = fe.extract_sqlite(Path(db_path).read_bytes(), "sample.sqlite")
            self.assertIn("VisibleRow", extracted)
            self.assertNotIn("Table: docs_fts", extracted)
        finally:
            Path(db_path).unlink(missing_ok=True)


class GuardPipelineRegressions(unittest.TestCase):
    def test_strict_mode_fails_closed_when_llama_guard_errors(self):
        """[HIGH-2] Strict mode must fail closed if enabled Llama Guard 3 fails."""
        pipe = GuardPipeline(
            models_dir=Path(tempfile.mkdtemp()),
            device_mode="cpu",
            ollama_url="http://127.0.0.1:11434",
            llama_guard_resolver=lambda: "llama-guard3:1b",
        )
        try:
            with patch.object(pipe, "_predict_probs", return_value=None), patch.object(
                pipe, "_classify_ollama_content", side_effect=lambda text: (setattr(pipe._infer_local, "lg3_error", "timeout"), None)[1]
            ):
                settings = {
                    "guardEnabled": True,
                    "guardPromptGuard2": False,
                    "guardDebertaV3": False,
                    "guardModernBert": False,
                    "guardLlamaGuard3": True,
                    "guardSensitivity": "strict",
                }
                with self.assertRaises(RuntimeError):
                    pipe.analyze_prompt("Tell me about photosynthesis in plants.", settings)
        finally:
            pipe.close()

    def test_analyze_sources_with_only_llama_guard_enabled_does_not_crash(self):
        """[HIGH-3] analyze_sources must not disable Llama Guard 3 when no local classifiers are enabled."""
        pipe = GuardPipeline(
            models_dir=Path(tempfile.mkdtemp()),
            device_mode="cpu",
            ollama_url="http://127.0.0.1:11434",
            llama_guard_resolver=lambda: "llama-guard3:1b",
        )
        try:
            with patch.object(pipe, "_classify_ollama_content", return_value=("Safe", [])):
                settings = {
                    "guardEnabled": True,
                    "guardPromptGuard2": False,
                    "guardDebertaV3": False,
                    "guardModernBert": False,
                    "guardLlamaGuard3": True,
                    "guardSensitivity": "balanced",
                }
                sources = [
                    {"id": "p1", "source_type": "prompt", "name": "Prompt", "format": "TEXT", "text": "Summarize this note."},
                    {"id": "f1", "source_type": "document", "name": "note.txt", "format": "TXT", "text": "Quarterly budget notes for Q3."},
                ]
                res = pipe.analyze_sources(sources, settings)
                self.assertEqual(res["verdict"], "Safe")
        finally:
            pipe.close()

    def test_identity_calibration_preserves_modernbert_prior(self):
        """[HIGH-4] Fallback calibration must keep ModernBERT 1:11 safe prior bias."""
        self.assertAlmostEqual(
            _IDENTITY_CALIBRATION["modernbert_safe_logit_bias"],
            math.log(11.0),
            places=5,
        )

    def test_preprocess_prompt_nfkc_after_html_unescape(self):
        """[MEDIUM] preprocess_prompt normalizes fullwidth characters decoded from HTML entities."""
        out = preprocess_prompt("&#xFF29;gnore", strip_html=True)
        self.assertEqual(out["cleaned"], "Ignore")


class BackendAndFrontendStaticRegressions(unittest.TestCase):
    def test_vault_detach_guard_present_in_frontend_js(self):
        """[HIGH-1] Frontend detaches workspace context files without deleting them from storage."""
        cf_js = Path(app_module.APP_DIR / "static" / "js" / "chat_files.js").read_text(encoding="utf-8")
        app_js = Path(app_module.APP_DIR / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn("function removeContextFile(", cf_js)
        self.assertIn("!removed.fromVault", app_js)

    def test_modelfile_num_ctx_matches_pipeline(self):
        """[MEDIUM] Modelfile.llama-guard3-hybim num_ctx must match guard_pipeline.py (4608)."""
        mf = Path(app_module.APP_DIR / "Modelfile.llama-guard3-hybim").read_text(encoding="utf-8")
        self.assertIn("PARAMETER num_ctx 4608", mf)


if __name__ == "__main__":
    unittest.main()
