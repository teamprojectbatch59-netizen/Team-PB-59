"""Regression tests for the 13 bugs identified in Team59_Project_Bug_Audit.pdf."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import openpyxl

import app as app_module
from ingest import extract_bytes, get_extractor_for_filename, query_tabular_file
from ingest.extractors.tabular import TabularExtractor, _DF_LOCK, _DF_STORE
from ingest.models import Document, ExtractedPage
from rag.chunker import chunk_document
from rag.config import RAGConfig, estimate_tokens
from rag.retriever import hybrid_rank_chunks


class TestPdfBugAuditFixes(unittest.TestCase):
    def test_01_deleted_file_not_reindexed_into_kb_chunks(self):
        fid = "a" * 32
        uid = "user_bug01"
        doc = Document(
            file_id=fid,
            filename="deleted.txt",
            file_type="txt",
            pages=[ExtractedPage(index=1, kind="section", label="p.1", text="Secret deleted content.")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "auth.sqlite3"
            with patch.object(app_module, "UPLOAD_DIR", tmp_dir), patch.object(app_module, "AUTH_DB_PATH", db_path):
                app_module._init_auth_db()
                # No {fid}.json exists (simulates file deleted before background indexing finished)
                inserted = app_module._index_structured_document(uid, {"id": fid, "name": "deleted.txt"}, doc)
                self.assertEqual(inserted, 0)
                with app_module._auth_db() as conn:
                    cnt = conn.execute("SELECT COUNT(*) FROM kb_chunks WHERE user_id=? AND file_id=?", (uid, fid)).fetchone()[0]
                self.assertEqual(cnt, 0)

    def test_02_and_03_tabular_filters_grouping_and_word_boundary_columns(self):
        csv_bytes = (
            b"id,region,status,paid,amount\n"
            b"101,North,paid,10,100\n"
            b"102,North,pending,0,200\n"
            b"103,South,paid,20,300\n"
            b"104,South,paid,30,500\n"
        )
        extract_bytes(csv_bytes, "orders.csv", file_id="bug02_03", use_cache=False)

        # Bug 03: 'paid' must NOT match 'id'
        paid_sum = query_tabular_file("bug02_03", "sum of paid")
        self.assertIsNotNone(paid_sum)
        self.assertEqual(paid_sum["column"], "paid")
        self.assertAlmostEqual(paid_sum["result"], 60.0)

        # Bug 02: filtered count
        filtered_cnt = query_tabular_file("bug02_03", "count rows where status = paid")
        self.assertIsNotNone(filtered_cnt)
        self.assertEqual(filtered_cnt["result"], 3)

        # Bug 02: grouped average
        grouped_avg = query_tabular_file("bug02_03", "average amount by region")
        self.assertIsNotNone(grouped_avg)
        self.assertEqual(grouped_avg["group_by"], "region")
        self.assertAlmostEqual(grouped_avg["result"]["North"], 150.0)
        self.assertAlmostEqual(grouped_avg["result"]["South"], 400.0)

    def test_04_xlsm_uses_tabular_extractor(self):
        self.assertIsInstance(get_extractor_for_filename("workbook.xlsm"), TabularExtractor)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Metrics"
        ws.append(["Region", "Sales"])
        ws.append(["West", 420])
        buf = io.BytesIO()
        wb.save(buf)
        doc = extract_bytes(buf.getvalue(), "workbook.xlsm", file_id="xlsm1", use_cache=False)
        self.assertEqual(doc.metadata.get("extractor"), "tabular")
        self.assertEqual(len(doc.tables), 1)
        self.assertIn("420", doc.full_text)

    def test_05_extraction_cache_separates_by_extension(self):
        raw = b"col_a,col_b\n1,2\n3,4\n"
        txt_doc = extract_bytes(raw, "same_bytes.txt", file_id="f_txt", use_cache=True)
        csv_doc = extract_bytes(raw, "same_bytes.csv", file_id="f_csv", use_cache=True)
        self.assertEqual(len(txt_doc.tables), 0)
        self.assertEqual(len(csv_doc.tables), 1)
        self.assertEqual(csv_doc.metadata.get("extractor"), "tabular")

    def test_06_load_file_chunks_rewarms_evicted_dataframe(self):
        fid = "b" * 32
        uid = "user_bug06"
        csv_bytes = b"item,price\nApple,10\nBanana,20\n"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "auth.sqlite3"
            raw_path = tmp_dir / f"{fid}.csv"
            raw_path.write_bytes(csv_bytes)
            meta = {"id": fid, "name": "prices.csv", "format": "CSV", "raw_file": raw_path.name, "owner_id": uid}
            (tmp_dir / f"{fid}.json").write_text(json.dumps(meta), encoding="utf-8")

            with patch.object(app_module, "UPLOAD_DIR", tmp_dir), patch.object(app_module, "AUTH_DB_PATH", db_path):
                app_module._init_auth_db()
                with app_module._auth_db() as conn:
                    conn.execute(
                        "INSERT INTO users(user_id, email, name, password_hash, is_verified, created_at) VALUES (?, ?, ?, ?, 1, 0.0)",
                        (uid, f"{uid}@example.com", "Test User", "hash"),
                    )
                doc = app_module._get_or_extract_structured_doc(meta)
                app_module._index_structured_document(uid, meta, doc)

                # Simulate restart / LRU eviction of in-memory DataFrame store
                with _DF_LOCK:
                    _DF_STORE.pop(fid, None)
                self.assertIsNone(query_tabular_file(fid, "sum of price"))

                # Loading chunks for RAG must re-warm the DataFrame handle
                chunks, _ = app_module._load_file_chunks_for_rag(uid, meta)
                self.assertGreater(len(chunks), 0)
                res = query_tabular_file(fid, "sum of price")
                self.assertIsNotNone(res)
                self.assertAlmostEqual(res["result"], 30.0)

    def test_07_xlrd_available_and_declared(self):
        import xlrd  # noqa: F401
        req_text = (Path(__file__).resolve().parent / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("xlrd", req_text.lower())

    def test_08_rag_config_handles_null_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_null = Path(tmp) / "null.json"
            p_null.write_text("null", encoding="utf-8")
            cfg_null = RAGConfig.load(p_null)
            self.assertEqual(cfg_null.chunk_target_tokens, 700)

            p_bad = Path(tmp) / "bad.json"
            p_bad.write_text(json.dumps({"chunk_target_tokens": "not-an-int", "chunk_max_tokens": -5, "top_k": True}), encoding="utf-8")
            cfg_bad = RAGConfig.load(p_bad)
            self.assertEqual(cfg_bad.chunk_target_tokens, 700)
            self.assertEqual(cfg_bad.chunk_max_tokens, 850)
            self.assertEqual(cfg_bad.top_k, 8)

    def test_09_wide_table_respects_chunk_max_tokens(self):
        wide_headers = " | ".join(f"LongColumnHeaderName_{i}" for i in range(25))
        wide_sep = " | ".join("---" for _ in range(25))
        wide_row = " | ".join(f"Value_{i}_data_cell" for i in range(25))
        md = f"| {wide_headers} |\n| {wide_sep} |\n" + "\n".join(f"| {wide_row} |" for _ in range(12))
        doc = Document(
            file_id="wide1",
            filename="wide.md",
            file_type="md",
            pages=[ExtractedPage(index=1, kind="section", label="p.1", text=md)],
        )
        cfg = RAGConfig(chunk_target_tokens=150, chunk_max_tokens=200, chunk_overlap_tokens=20)
        chunks = chunk_document(doc, cfg)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(estimate_tokens(ch.content), 200)

    def test_10_citation_offsets_preserve_leading_whitespace(self):
        text = "    \n\nTarget citation phrase appears right here."
        doc = Document(
            file_id="ws1",
            filename="ws.txt",
            file_type="txt",
            pages=[ExtractedPage(index=1, kind="section", label="p.1", text=text)],
        )
        chunks = chunk_document(doc, RAGConfig())
        self.assertEqual(len(chunks), 1)
        prov = chunks[0].provenance
        sliced = doc.full_text[prov.char_start : prov.char_end]
        self.assertTrue(sliced.startswith("Target citation phrase"))

    def test_11_retriever_ranks_exact_match_above_unrelated_when_sem_tied(self):
        chunks = [
            {"chunk_id": "c0", "file_id": "f1", "file_name": "a.txt", "content": "Completely unrelated alpha beta gamma."},
            {"chunk_id": "c1", "file_id": "f1", "file_name": "a.txt", "content": "Another unrelated delta epsilon zeta."},
            {"chunk_id": "c2", "file_id": "f1", "file_name": "a.txt", "content": "Exact match for xylophone_quantum_token here."},
        ]
        with patch("rag.retriever._semantic_scores", return_value=([0.0, 0.0, 0.0], "bm25_only")):
            ranked = hybrid_rank_chunks("xylophone_quantum_token", chunks, top_k=3)
        self.assertEqual(ranked[0]["chunk_id"], "c2")

    def test_12_upload_recovery_and_status_do_not_report_ready_prematurely(self):
        fid = "c" * 32
        uid = "user_bug12"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "auth.sqlite3"
            meta = {"id": fid, "name": "report.pdf", "kind": "document", "format": "PDF", "bytes": 10, "chars": 0, "owner_id": uid}
            (tmp_dir / f"{fid}.json").write_text(json.dumps(meta), encoding="utf-8")

            with patch.object(app_module, "UPLOAD_DIR", tmp_dir), patch.object(app_module, "AUTH_DB_PATH", db_path):
                app_module._init_auth_db()
                with app_module._auth_db() as conn:
                    conn.execute(
                        "INSERT INTO users(user_id, email, name, password_hash, is_verified, created_at) VALUES (?, ?, ?, ?, 1, 0.0)",
                        (uid, f"{uid}@example.com", "Test User", "hash"),
                    )
                app_module.app.config["TESTING"] = True
                client = app_module.app.test_client()
                with client.session_transaction() as sess:
                    sess["user_id"] = uid
                    sess["user"] = {"id": uid, "email": f"{uid}@example.com", "name": "Test User"}
                    sess["csrf_token"] = "test-csrf"

                # No job record and no kb_chunks -> must NOT report ready
                res_status = client.get(f"/api/uploads/{fid}/status")
                self.assertEqual(res_status.status_code, 200)
                self.assertNotEqual(res_status.get_json()["status"], "ready")

                res_pending = client.get(f"/api/uploads/pending?ids={fid}")
                self.assertEqual(res_pending.status_code, 200)
                self.assertNotEqual(res_pending.get_json()["files"][0]["status"], "ready")

                # Active job in extracting stage -> must report extracting
                with patch.object(app_module.get_ingestion_queue(), "get_job", return_value={"stage": "extracting", "progress": 45, "detail": "Extracting", "warnings": []}):
                    res_status2 = client.get(f"/api/uploads/{fid}/status")
                    self.assertEqual(res_status2.get_json()["status"], "extracting")
                    res_pending2 = client.get(f"/api/uploads/pending?ids={fid}")
                    self.assertEqual(res_pending2.get_json()["files"][0]["status"], "extracting")

    def test_13_readme_model_report_link_exists(self):
        root = Path(__file__).resolve().parent
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn("(outputs/visualizations/index.html)", readme)
        self.assertTrue((root / "outputs" / "visualizations" / "index.html").is_file())


if __name__ == "__main__":
    unittest.main()
