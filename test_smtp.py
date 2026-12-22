import os
from pathlib import Path
import smtplib
import tempfile
import unittest
from unittest.mock import patch

import app as workspace
import setup_smtp


@patch.dict(os.environ, {
    "SMTP_HOST": "smtp.example.org", "SMTP_USERNAME": "sender@example.org",
    "SMTP_FROM_EMAIL": "sender@example.org", "SMTP_PASSWORD": "test-only",
    "SMTP_PORT": "587", "SMTP_USE_SSL": "false", "SMTP_USE_TLS": "true",
})
class SMTPTests(unittest.TestCase):
    @patch("smtplib.SMTP")
    def test_verification_message(self, smtp):
        relay = smtp.return_value.__enter__.return_value
        relay.send_message.return_value = {}
        with workspace.app.test_request_context():
            workspace._send_verification_email("user@example.org", "Tester", "012345")
        self.assertEqual([call[0] for call in relay.method_calls],
                         ["ehlo", "starttls", "ehlo", "login", "send_message"])
        message = relay.send_message.call_args.args[0]
        self.assertEqual(message["To"], "user@example.org")
        for part in ("plain", "html"):
            self.assertIn("012345", message.get_body((part,)).get_content())

    @patch("smtplib.SMTP_SSL")
    def test_implicit_tls(self, smtp):
        os.environ["SMTP_PORT"] = "465"
        with workspace._smtp_connection(workspace._smtp_settings()) as relay:
            relay.login.assert_called_once_with("sender@example.org", "test-only")
            relay.starttls.assert_not_called()
            relay.send_message.assert_not_called()

    @patch("smtplib.SMTP")
    def test_tls_failure_stops_login(self, smtp):
        relay = smtp.return_value.__enter__.return_value
        relay.starttls.side_effect = smtplib.SMTPNotSupportedError()
        with self.assertRaises(smtplib.SMTPNotSupportedError):
            with workspace._smtp_connection(workspace._smtp_settings()):
                self.fail("TLS failed")
        relay.login.assert_not_called()

    @patch("local_secrets.protect_value", return_value="dpapi:encrypted")
    def test_save_preserves_other_settings(self, protect):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_bytes(b"SMTP_PASSWORD=\r\nOTHER=keep\r\n")
            setup_smtp.save_password(path, "test-only")
            self.assertEqual(path.read_bytes(), b"SMTP_PASSWORD=dpapi:encrypted\r\nOTHER=keep\r\n")

