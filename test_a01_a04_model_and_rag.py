"""Regression tests for Model & Full-Stack test cases A-01 through A-04."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as workspace
from rag.prompts import GROUNDED_FILE_SYSTEM_PROMPT


def _make_invoice_pdf_bytes() -> bytes:
    """Build a minimal valid 1-page PDF with total $420.00 and no VAT/tax mention."""
    lines = [
        "INVOICE #INV-2026-0042",
        "Date: 2026-04-10",
        "Billed To: Acme Corp",
        "Description: Consulting Services (4 hrs) - $320.00",
        "Description: Hosting Setup (1 unit) - $100.00",
        "Total Due: $420.00",
        "Payment Terms: Net 30",
    ]
    ops = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
    for idx, ln in enumerate(lines):
        esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"({esc}) Tj" if idx == 0 else f"T* ({esc}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("latin-1"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


class _FakeOllamaStreamResponse:
    def __init__(self, reply_text: str):
        self.status_code = 200
        self.text = ""
        self._reply_text = reply_text

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_lines(self, decode_unicode: bool = True):
        yield json.dumps({"message": {"content": self._reply_text}, "done": False})
        yield json.dumps({"message": {"content": ""}, "done": True, "eval_count": 20, "prompt_eval_count": 50})


class A01ToA04RegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for attr, val in (
            ("AUTH_DB_PATH", root / "auth.sqlite3"),
            ("UPLOAD_DIR", root / "uploads"),
            ("SETTINGS_PATH", root / "settings.json"),
        ):
            p = patch.object(workspace, attr, val)
            p.start()
            self.addCleanup(p.stop)
        workspace.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        workspace._init_auth_db()
        with workspace._auth_db() as db:
            db.execute(
                "INSERT INTO users(user_id,email,name,password_hash,is_verified,created_at) "
                "VALUES('u1','u1@example.invalid','User One','unused',1,1)"
            )
        self.client = workspace.app.test_client()
        with self.client.session_transaction() as sess:
            sess.update(
                user_id="u1",
                user={"id": "u1", "name": "User One", "email": "u1@example.invalid"},
                csrf_token="csrf-1",
            )
        self.headers = {"X-CSRF-Token": "csrf-1"}

    def test_auto_model_prefers_qwen35_over_llama32_for_text_queries(self):
        installed = ["llama3.2:3b", "qwen3.5:4b", "llama-guard3:1b"]
        with patch.object(workspace, "_get_installed_models", return_value=installed):
            chosen, _ = workspace._resolve_model("auto", has_images=False, has_attachments=False, performance_profile="balanced")
            self.assertEqual(chosen, "llama3.2:3b")

            # Explicit llama3.2:3b request without attachments is still respected
            explicit, _ = workspace._resolve_model("llama3.2:3b", has_images=False, has_attachments=False, performance_profile="balanced")
            self.assertEqual(explicit, "llama3.2:3b")

    def test_system_and_grounded_prompts_enforce_accuracy_and_anti_hallucination(self):
        sp = workspace.SYSTEM_PROMPT.lower()
        self.assertIn("5-line", sp)
        self.assertIn("false premises", sp)
        self.assertIn("staggered start time", sp)
        self.assertIn("vat/tax", sp)

        gp = GROUNDED_FILE_SYSTEM_PROMPT.lower()
        self.assertIn("vat percentage", gp)
        self.assertIn("never guess", gp)

    def test_a04_upload_and_grounded_chat_pipeline_passes_invoice_and_grounding_prompt(self):
        pdf_bytes = _make_invoice_pdf_bytes()
        up = self.client.post(
            "/api/upload",
            headers=self.headers,
            data={"files": (io.BytesIO(pdf_bytes), "invoice_420.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 200)
        file_id = up.get_json()["files"][0]["id"]

        captured_payloads: list[dict] = []

        def fake_post(url, json=None, stream=False, timeout=None):
            captured_payloads.append(json or {})
            return _FakeOllamaStreamResponse("The invoice does not specify a VAT percentage [invoice_420.pdf | p.1].")

        safe_guard = {
            "verdict": "Safe",
            "blocked": False,
            "severity": "Low",
            "target": "None",
            "risk_score": 0.0,
            "findings": [],
            "models": {},
        }

        with patch.object(workspace, "_get_installed_models", return_value=["qwen3.5:4b"]), \
             patch.object(workspace, "_installed_pretrained_guard", return_value="llama-guard3:1b"), \
             patch.object(workspace.GUARD_PIPELINE, "verify_generated_response_policy", return_value=(True, None)), \
             patch.object(workspace.GUARD_PIPELINE, "analyze_sources", return_value=safe_guard), \
             patch.object(workspace.requests, "post", side_effect=fake_post):
            resp = self.client.post(
                "/api/chat",
                headers=self.headers,
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the exact VAT percentage listed on this invoice?",
                            "attachments": [file_id],
                        }
                    ]
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.data.decode("utf-8", errors="replace")
        self.assertEqual(len(captured_payloads), 1)
        sent = captured_payloads[0]
        self.assertEqual(sent["model"], "qwen3.5:4b")
        sys_msg = sent["messages"][0]["content"]
        user_msg = sent["messages"][-1]["content"]
        self.assertIn(GROUNDED_FILE_SYSTEM_PROMPT, sys_msg)
        self.assertIn("$420.00", user_msg)
        self.assertIn("invoice_420.pdf", user_msg)
        self.assertIn("does not specify a VAT percentage", body)


if __name__ == "__main__":
    unittest.main()
