# Hybim AI

A local-first, privacy-focused AI workspace running on your own machine. Chats, files,
and preferences stay local; new accounts use an authenticated SMTP relay to send an email
verification code.

## Highlights

- **Private on-device intelligence**:
  - Fast local text and multimodal assistance with zero external AI calls
  - Configurable Fast, Balanced, and Extended response profiles
- **Built-in prompt and file screening**:
  - Prompt Guard 2 and DeBERTa screen prompts for risk, and ModernBERT classifies attack types
  - Pretrained Llama Guard 3 adds a content safety check through Ollama
  - Generated answers are checked for credential and protected instruction disclosure before delivery. Reasoning stays private.
  - Actionable safe-alternative recommendations and security risk reports
- **Workspace dashboard**:
  - Usage analytics, threat distribution, Block & Safe History Store (with CSV/JSON export), and a live dry-run Prompt Safety Sandbox
- **Account-isolated workspace**:
  - Email-verified accounts (5-minute OTP, whitespace-tolerant paste) with account-scoped profiles, settings, and uploads
  - Light, Dark and Liquid Glass desktop themes, selected in Settings → Appearance, with a compact sidebar, reduced motion, and chat search

## Quick start (Windows)

1. Configure `.env` from `.env.example` with your SMTP credentials and a stable `SECRET_KEY`.
2. Start Ollama and use `.\pull_models.ps1` to install the chat models and the pretrained guard.
   To install the guard by itself, run `ollama pull llama-guard3:1b`. Hybim AI uses the downloaded
   weights directly. Set `LLAMA_GUARD_MODEL` to an empty value to disable this additional check.
   Place the guard checkpoints under `models/guard_balanced/` or set `GUARD_MODELS_DIR` to
   their location. The workspace uses those checkpoints when the Ollama guard is unavailable.
   See [Guard model training](GUARD_TRAINING.md) for checkpoint setup and evaluation.
3. Launch the server:

   ```powershell
   .\run.bat
   ```

4. Open <http://127.0.0.1:5000>.

## SMTP setup for signup and verification code resends

On Windows, set the SMTP host, port, username and sender in the project’s
gitignored `.env` using `.env.example` as a reference. Use STARTTLS on port
587 or implicit TLS on port 465. Leave the password blank for initial setup.
For Gmail, use a [Google app password](https://support.google.com/accounts/answer/185833)
with 2-Step Verification enabled.

From the project folder, run the following command in PowerShell.

```powershell
.\.venv\Scripts\python.exe setup_smtp.py
```

Check the displayed server before entering the password at the hidden prompt.
The tool authenticates without sending email and saves the password encrypted
for your Windows account only after successful authentication. Restart HYBIM AI
under that account. Environment variables override the values in `.env`.

Use `setup_smtp.py --check` with the same Python interpreter to test the
configured credentials without changing files. This also works on macOS with
credentials supplied through the environment. Successful authentication does
not confirm inbox delivery.

## Quick start (macOS)

1. Install Python 3.10 or newer and start Ollama. Use the same SMTP configuration and guard checkpoints described above.
2. In Terminal, open the project directory and download the configured models:

   ```sh
   ollama pull llama3.2:3b
   ollama pull llama-guard3:1b
   ollama pull qwen3-vl:4b
   ```

3. Run `sh run.command` and open <http://127.0.0.1:5000>. On first launch, the script installs the Python dependencies in `.venv-macos`.

## Model report

Open the [model report](outputs/visualizations/index.html) to follow a chat request, inspect the local classifier architectures, and compare the saved evaluation results. Regenerate the charts and report from the project root with `.\.venv\Scripts\python.exe visualize_guard_results.py --output-dir outputs\visualizations`.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Main chat & workspace UI |
| `GET` | `/login`, `/signup` | Authentication & verification pages |
| `POST` | `/api/auth/signup`, `/verify`, `/resend`, `/login`, `/logout` | Account lifecycle |
| `GET` | `/api/health` | Engine reachability |
| `GET` | `/api/models` | Engine status & response profile capabilities |
| `POST` | `/api/models/unload` | Release active Ollama models from GPU memory |
| `POST` | `/api/upload` | Upload images & documents |
| `GET`, `PATCH`, `DELETE` | `/api/files`, `/api/files/<id>`, `/api/files/search`, `/api/files/bulk` | Account file vault listing, metadata, search, and bulk actions |
| `GET`, `POST` | `/api/files/<id>/raw`, `/download`, `/text`, `/reocr` | File preview, download, extracted text, and Deep/Vision re-OCR |
| `GET`, `POST`, `DELETE` | `/api/kb/status`, `/api/kb/index/<id>`, `/api/kb/remove/<id>`, `/api/kb/search` | Local hybrid TF-IDF + keyword RAG Knowledge Base |
| `GET`, `PUT`, `DELETE`, `POST` | `/api/chats`, `/api/chats/<id>`, `/api/chats/import` | Server-persisted conversation CRUD & JSON backup import |
| `GET`, `POST`, `DELETE` | `/api/prompts`, `/api/personas` | Account-scoped saved prompt templates & custom personas |
| `POST` | `/api/chat` | Stream chat responses (SSE) with real-time safety screening |
| `GET` | `/api/stats` | Workspace usage counters (chats, files, interactions, uptime) |
| `GET` | `/api/guard/status` | Workspace safety readiness and screening counts |
| `DELETE` | `/api/guard/logs` | Clear account screening history |
| `POST` | `/api/guard/test` | Dry-run prompt & file safety sandbox |
| `GET`, `DELETE` | `/api/dashboard/metrics`, `/api/dashboard/history/export`, `/api/dashboard/history/<id>` | Workspace analytics, CSV/JSON history export, and record deletion |
| `GET`, `POST` | `/api/settings`, `/api/profile` | Account-scoped workspace settings & profile |
## Security evaluation update

Open Dashboard and expand **Model performance** to inspect historical labeled tests. Select a model to inspect its confusion matrix. Export downloads the report as JSON. Missing reports are shown with dashes. These tests use different label spaces. Their accuracy cannot be compared directly. The live dashboard counts operational decisions and does not establish correctness.

### Architecture

```mermaid
flowchart TD
  A[Session and CSRF checks] --> B[Text normalization and source isolation]
  B --> C{Structural rule match}
  C -->|Yes| H[Block and assign severity and target]
  C -->|No| D[Prompt Guard 2 and DeBERTa v3 small]
  D --> E{Calibrated binary risk and disagreement}
  E -->|Context required| F[ModernBERT attack classification]
  E -->|Low risk| J[Decision policy]
  F --> G[Llama Guard 3 policy check when enabled]
  G --> J
  J -->|Harmful| H
  J -->|Allowed| K[Generate and validate answer]
  H --> L[Incident history]
  K --> L
```

### Local setup and reproduction

Keep the existing checkpoints under models/guard_balanced and existing Ollama installation. The source archive omits credentials, accounts, uploads, model weights and datasets. Use the existing local configuration or provision a fresh environment from .env.example. In Windows PowerShell run the following from the project root.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe -m unittest discover -v
.venv\Scripts\python.exe scripts/audit_a11y.py --out outputs/layout.json
.venv\Scripts\python.exe scripts/check_guard_sample.py after
.venv\Scripts\python.exe app.py
```

For the paired diagnostic place the original guard_pipeline.py at __pycache__/before.py before running the sample script with the before argument. Both runs require the existing isolated dataset. Output contains hashes, timings and decisions only. Never tune thresholds against test labels. Preserve split provenance and review overlap before publication.

### Desktop security review

See [the implementation and verification report](External/platform-review/PLATFORM_AUDIT.md), the [three-theme desktop screenshots](External/ui-review/), and the [verified source backup](External/platform-review/before.zip). The backup contains source and tests. It excludes account databases, uploads, credentials, model weights and datasets.

## CI/CD Pipeline

Hybim AI uses GitHub Actions for continuous integration and deployment:

### Automated Checks (on every PR)
- **Linting**: Ruff (replaces Black, isort, flake8)
- **Type Checking**: MyPy
- **Security Scan**: Bandit, Safety, pip-audit
- **Unit Tests**: Guard pipeline, auth, analytics APIs
- **UI Verification**: `verify_appearance.py`, `glass_check.py`
- **Accessibility Audit**: WCAG 2.1 AA compliance (`audit_a11y.py`)

### Automated Dependency Updates
- **Dependabot**: Weekly updates for pip, Docker, GitHub Actions
- **Security PRs**: Auto-created for vulnerable dependencies
- **Grouped Updates**: Minor/patch grouped, security separate

### Release Process
1. **Tag Release**: `git tag v1.2.3 && git push origin v1.2.3`
2. **GitHub Actions**:
   - Full test suite
   - Build & test Docker image
   - Create GitHub Release with auto-generated notes
   - Publish to PyPI (stable releases)
   - Push Docker images to GHCR/Docker Hub
3. **Deploy**: Manual approval for staging → production

### Local CI Simulation
```bash
# Run all checks locally
ruff check . --fix
ruff format .
mypy app.py guard_pipeline.py analytics_service.py --ignore-missing-imports
python -m pytest test_guard_inference.py test_auth_and_security.py test_analytics_api.py -v
python tests/verify_appearance.py
python tests/glass_check.py
python scripts/audit_a11y.py --label local
```

### Code Quality Standards
- **Formatter**: Ruff (100 char line length)
- **Type Checking**: MyPy (gradual, strict optional)
- **Security**: Bandit + Safety + pip-audit
- **Commit Messages**: Conventional Commits (`feat:`, `fix:`, `docs:`, etc.)

### Branch Protection
- **main**: Requires PR, 1+ approvals, all checks pass
- **develop**: Requires PR, all checks pass
- **No force push** to protected branches

### Security
- **Secrets**: Never commit (use GitHub Secrets)
- **Dependencies**: Weekly scans via Dependabot
- **Static Analysis**: Bandit on every PR
- **Vulnerability Scans**: Safety + pip-audit weekly

### Release Workflow
1. Create PR → all checks pass → merge to main
2. Create tag: `git tag v1.2.3 && git push origin v1.2.3`
3. GitHub Actions auto-creates release with:
   - Changelog from commits
   - Docker images (GHCR + Docker Hub)
   - PyPI package (stable releases only)
   - SBOM generation

---

### Desktop security review

See [the implementation and verification report](External/platform-review/PLATFORM_AUDIT.md), the [three-theme desktop screenshots](External/ui-review/), and the [verified source backup](External/platform-review/before.zip). The backup contains source and tests. It excludes account databases, uploads, credentials, model weights and datasets.
