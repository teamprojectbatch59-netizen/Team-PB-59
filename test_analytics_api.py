"""Admin analytics contracts, privacy boundaries, and account-scope tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import analytics_service
import app as workspace


class AnalyticsApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="hybim_analytics_test_")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.old_db = workspace.AUTH_DB_PATH
        self.old_uploads = workspace.UPLOAD_DIR
        self.old_testing = workspace.app.config.get("TESTING", False)
        workspace.AUTH_DB_PATH = root / "analytics.sqlite3"
        workspace.UPLOAD_DIR = root / "uploads"
        workspace.UPLOAD_DIR.mkdir(parents=True)
        workspace.app.config["TESTING"] = True
        workspace._init_auth_db()
        self.addCleanup(self._restore)

        self.admin_emails_patch = patch.object(workspace, "_ADMIN_EMAILS", {"admin@example.invalid"})
        self.admin_emails_patch.start()
        self.addCleanup(self.admin_emails_patch.stop)
        self.client = workspace.app.test_client()
        self.admin_id = self._create_user("admin@example.invalid", "Administrator")
        self.other_id = self._create_user("member@example.invalid", "Member")
        self.csrf = self._sign_in(self.client, self.admin_id, "admin@example.invalid", "Administrator")
        self.log_id = "analytics-test-log-001"
        self.incident_id = "analytics-test-incident-001"
        self._seed_activity(self.admin_id)

    def _restore(self) -> None:
        workspace.AUTH_DB_PATH = self.old_db
        workspace.UPLOAD_DIR = self.old_uploads
        workspace.app.config["TESTING"] = self.old_testing

    def _create_user(self, email: str, name: str) -> str:
        user_id = workspace.uuid.uuid4().hex
        with workspace._auth_db() as db:
            db.execute(
                """INSERT INTO users(user_id,email,name,password_hash,is_verified,created_at)
                   VALUES(?,?,?,?,1,?)""",
                (user_id, email, name, "test-hash", time.time()),
            )
        return user_id

    @staticmethod
    def _sign_in(client, user_id: str, email: str, name: str) -> str:
        csrf = "analytics-test-csrf-token-" + user_id[:10]
        with client.session_transaction() as session:
            session["user_id"] = user_id
            session["user"] = {"id": user_id, "email": email, "name": name}
            session["session_version"] = 0
            session["csrf_token"] = csrf
        return csrf

    def _seed_activity(self, user_id: str) -> None:
        now = time.time()
        with workspace._auth_db() as db:
            db.execute(
                """INSERT INTO interaction_logs
                   (log_id,user_id,verdict,attack_type,severity,target_component,model_used,prompt_preview,metadata,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (self.log_id, user_id, "Harmful", "Prompt Injection", "High", "Chat", "test-model",
                 "RAW PROMPT SECRET SHOULD NEVER EXPORT", "{}", now),
            )
            db.execute(
                """INSERT INTO security_incidents
                   (incident_id,user_id,log_id,attack_type,severity,target_component,action_taken,prompt_text,mitigation,risk_report,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (self.incident_id, user_id, self.log_id, "Prompt Injection", "High", "Chat", "blocked",
                 "RAW PROMPT SECRET SHOULD NEVER EXPORT", "RAW MITIGATION SECRET SHOULD NEVER EXPORT",
                 "RAW RISK REPORT SECRET SHOULD NEVER EXPORT", now),
            )

    def test_admin_analytics_returns_real_filtered_data_and_evidence_envelope(self) -> None:
        with patch.object(workspace, "_analytics_model_inventory", return_value=[]):
            response = self.client.get("/api/analytics/overview?days=0&q=prompt")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["success"])
        self.assertEqual(payload["sample_size"], 1)
        self.assertEqual(payload["data"]["kpis"]["harmful"], 1)
        self.assertEqual(payload["evidence_level"], "Production estimate (unverified)")
        self.assertTrue(payload["request_id"])
        self.assertIn("filters_applied", payload)

    def test_non_admin_cannot_access_analytics_or_incident_routes(self) -> None:
        member = workspace.app.test_client()
        self._sign_in(member, self.other_id, "member@example.invalid", "Member")
        for path in ("/api/analytics/overview", "/api/incidents", f"/api/incidents/{self.incident_id}"):
            with self.subTest(path=path):
                self.assertEqual(member.get(path).status_code, 403)

    def test_verified_hybim_domain_users_are_admin_and_unverified_users_are_not(self) -> None:
        staff = workspace.app.test_client()
        staff_id = self._create_user("Staff@HYBIM.com", "Hybim Staff")
        self._sign_in(staff, staff_id, "staff@hybim.com", "Hybim Staff")
        with patch.object(workspace, "_analytics_model_inventory", return_value=[]):
            self.assertEqual(staff.get("/api/analytics/overview").status_code, 200)

        pending_id = workspace.uuid.uuid4().hex
        with workspace._auth_db() as db:
            db.execute(
                """INSERT INTO users(user_id,email,name,password_hash,is_verified,created_at)
                   VALUES(?,?,?,?,0,?)""",
                (pending_id, "pending@hybim.com", "Pending", "test-hash", time.time()),
            )
        pending = workspace.app.test_client()
        self._sign_in(pending, pending_id, "pending@hybim.com", "Pending")
        self.assertEqual(pending.get("/api/analytics/overview").status_code, 401)

    def test_admin_domain_match_is_exact_and_case_insensitive(self) -> None:
        self.assertTrue(workspace._is_admin_email("Person@HYBIM.COM"))
        self.assertTrue(workspace._is_admin_email("admin@example.invalid"))
        self.assertFalse(workspace._is_admin_email("person@sub.hybim.com"))
        self.assertFalse(workspace._is_admin_email("person@hybim.com.attacker.invalid"))

    def test_all_analytics_areas_respond_with_consistent_envelopes(self) -> None:
        with patch.object(workspace, "_analytics_model_inventory", return_value=[]), \
             patch.object(workspace, "_analytics_system_snapshot", return_value={"cpu_percent": None}):
            for area in sorted(analytics_service.ADMIN_AREAS):
                with self.subTest(area=area):
                    response = self.client.get(f"/api/analytics/{area}?days=0")
                    self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                    payload = response.get_json()
                    self.assertTrue(payload["success"])
                    self.assertTrue(payload["request_id"])
                    self.assertTrue(payload["generated_at"])
                    self.assertIn("evidence_level", payload)
                    self.assertIn("sample_size", payload)
                    self.assertIsInstance(payload["data"], dict)

    def test_admin_navigation_is_present_only_for_admin_template(self) -> None:
        admin_page = self.client.get("/")
        self.assertEqual(admin_page.status_code, 200)
        html = admin_page.get_data(as_text=True)
        for view in ("analytics", "incidents", "selfhealing", "learning", "training", "models", "performance", "systemhealth", "feedback"):
            self.assertIn(f'data-view="{view}"', html)

        member = workspace.app.test_client()
        self._sign_in(member, self.other_id, "member@example.invalid", "Member")
        member_html = member.get("/").get_data(as_text=True)
        self.assertIn('data-admin="false"', member_html)
        self.assertNotIn('data-view="analytics"', member_html)

    def test_invalid_filter_is_rejected_and_date_inputs_include_full_to_day(self) -> None:
        self.assertEqual(self.client.get("/api/analytics/overview?days=13").status_code, 400)
        filters = analytics_service.parse_filters({"days": "0", "from": "2026-12-15", "to": "2026-12-16"})
        self.assertEqual(filters["from"], "2026-12-15T00:00:00+00:00")
        self.assertGreaterEqual(
            time.mktime(time.strptime(filters["to"][:10], "%Y-%m-%d")),
            time.mktime(time.strptime("2026-12-16", "%Y-%m-%d")),
        )
        self.assertTrue(filters["to"].endswith("23:59:59.999999+00:00"))

    def test_incident_csv_redacts_free_text_and_audits_the_export(self) -> None:
        response = self.client.get("/api/incidents/export.csv?days=0")
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("[redacted]", body)
        self.assertNotIn("RAW PROMPT SECRET", body)
        self.assertNotIn("RAW MITIGATION SECRET", body)
        self.assertNotIn("RAW RISK REPORT SECRET", body)
        with workspace._auth_db() as db:
            row = db.execute("SELECT resource,pii_redacted FROM analytics_export_audit").fetchone()
        self.assertEqual(row["resource"], "incidents.csv")
        self.assertEqual(row["pii_redacted"], 1)

    def test_analytics_csv_redacts_prompt_fields_and_logs_export(self) -> None:
        with patch.object(workspace, "_analytics_model_inventory", return_value=[]):
            response = self.client.get("/api/analytics/overview/export.csv?days=0")
        self.assertEqual(response.status_code, 200)
        self.assertIn("metric,value,evidence_level,sample_size", response.get_data(as_text=True))
        self.assertNotIn("RAW PROMPT SECRET", response.get_data(as_text=True))
        with workspace._auth_db() as db:
            row = db.execute("SELECT resource,pii_redacted FROM analytics_export_audit").fetchone()
        self.assertEqual(row["resource"], "analytics.overview.csv")
        self.assertEqual(row["pii_redacted"], 1)

    def test_incident_detail_pdf_and_status_workflow_keep_prompt_redacted(self) -> None:
        detail = self.client.get(f"/api/incidents/{self.incident_id}")
        self.assertEqual(detail.status_code, 200)
        detail_data = detail.get_json()["data"]
        self.assertEqual(detail_data["prompt_preview"], "[redacted]")
        self.assertNotIn("RAW PROMPT SECRET", str(detail_data))
        self.assertNotIn("RAW MITIGATION SECRET", str(detail_data))
        self.assertNotIn("risk_report", detail_data)

        update = self.client.patch(
            f"/api/incidents/{self.incident_id}",
            json={"status": "Investigating", "assignee": "Security Team", "note": "Reviewed"},
            headers={"X-CSRF-Token": self.csrf},
        )
        self.assertEqual(update.status_code, 200)
        refreshed = self.client.get(f"/api/incidents/{self.incident_id}").get_json()["data"]
        self.assertEqual(refreshed["status"], "Investigating")
        self.assertEqual(refreshed["history"][0]["note"], "Reviewed")

        pdf = self.client.get(f"/api/incidents/{self.incident_id}/report.pdf")
        if pdf.status_code == 200:
            self.assertTrue(pdf.data.startswith(b"%PDF"))
            self.assertNotIn(b"RAW PROMPT SECRET", pdf.data)
            self.assertNotIn(b"RAW MITIGATION SECRET", pdf.data)
        else:
            self.assertEqual(pdf.status_code, 503)

    def test_user_usage_only_counts_the_signed_in_account(self) -> None:
        other_log = "analytics-other-user-log"
        with workspace._auth_db() as db:
            db.execute(
                """INSERT INTO interaction_logs
                   (log_id,user_id,verdict,attack_type,severity,target_component,model_used,prompt_preview,metadata,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (other_log, self.other_id, "Safe", "None", "Low", "Chat", "test-model", "", "{}", time.time()),
            )
        member = workspace.app.test_client()
        self._sign_in(member, self.other_id, "member@example.invalid", "Member")
        payload = member.get("/api/user/usage").get_json()
        self.assertEqual(payload["data"]["prompts"], 1)
        self.assertEqual(payload["sample_size"], 1)


if __name__ == "__main__":
    unittest.main()
