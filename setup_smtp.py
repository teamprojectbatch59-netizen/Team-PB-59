"""Check SMTP access or provision an encrypted password for the Windows app."""
import argparse
import getpass
import os
from pathlib import Path
import re
import smtplib
import ssl
import sys
import tempfile

import app as workspace


def save_password(path: Path, password: str) -> None:
    from local_secrets import protect_value

    original = path.read_bytes()
    key = rb"(?m)^[ \t]*SMTP_PASSWORD[ \t]*=[^\r\n]*"
    entry = b"SMTP_PASSWORD=" + protect_value(password).encode("ascii")
    updated, count = re.subn(key, entry, original)
    if count > 1:
        raise ValueError("Remove duplicate SMTP_PASSWORD entries in .env.")
    if not count:
        updated = original.rstrip(b"\r\n") + b"\n" + entry + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(updated)
    try:
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Test existing credentials without changing files")
    args = parser.parse_args()
    path = workspace.APP_DIR / ".env"
    if not args.check:
        if os.name != "nt" or not sys.stdin.isatty() or not path.is_file():
            sys.exit("Run setup in a Windows terminal with an existing .env file.")
        host = os.environ.get("SMTP_HOST", "").strip()
        print(f"SMTP server: {host!r}. Check this destination before entering your password.")
        password = getpass.getpass("SMTP app password (hidden): ")
        if host.lower() == "smtp.gmail.com":
            password = password.replace(" ", "")
        if not password:
            sys.exit("No password entered. Nothing changed.")
        os.environ["SMTP_PASSWORD"] = password

    settings = workspace._smtp_settings()
    if not settings:
        sys.exit("Incomplete SMTP configuration. Check the credentials, sender, port and TLS settings in .env.")
    try:
        with workspace._smtp_connection(settings):
            pass
    except smtplib.SMTPAuthenticationError:
        sys.exit("SMTP authentication failed. Check the username and app password.")
    except (ssl.SSLError, smtplib.SMTPNotSupportedError):
        sys.exit("Check the SMTP server's certificate, TLS mode and authentication support.")
    except OSError:
        sys.exit("SMTP connection failed. Check server availability, port and network access.")

    print("SMTP authentication succeeded. No email was sent.")
    if not args.check:
        try:
            save_password(path, password)
        except (OSError, ValueError):
            sys.exit("Could not save the encrypted password. Check .env permissions and duplicate entries.")
        print("Saved the encrypted password. Restart HYBIM AI under this Windows account.")


if __name__ == "__main__":
    main()
