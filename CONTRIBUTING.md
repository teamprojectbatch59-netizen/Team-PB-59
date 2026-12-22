# Contributing to Hybim AI

Thank you for your interest in contributing! This guide will help you get started.

## Quick Start

1. **Fork** the repository
2. **Clone** your fork: `git clone https://github.com/your-username/hybim-ai.git`
3. **Create a branch**: `git checkout -b feature/your-feature-name`
4. **Make changes** following our guidelines
5. **Test** your changes thoroughly
6. **Submit a PR** using our [PR template](.github/PULL_REQUEST_TEMPLATE.md)

## Development Setup

### Prerequisites
- Python 3.11+
- Ollama (for local model serving)
- Git

### Installation
```bash
# Clone repo
git clone https://github.com/your-org/hybim-ai.git
cd hybim-ai

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Dev tools

# Install Ollama models
ollama pull llama3.2:3b
ollama pull qwen3-vl:4b
ollama pull llama-guard3:1b

# Run tests
python tests/verify_appearance.py
python tests/glass_check.py
python scripts/audit_a11y.py
```

### Running the App
```bash
# Development mode
python app.py

# Or with auto-reload (install watchdog first)
watchdog auto-reload app.py
```

## Code Style

### Python
- **Formatter**: Ruff (replaces Black, isort, flake8)
- **Type checking**: MyPy (gradual adoption)
- **Line length**: 100 characters
- **Quotes**: Double quotes for strings

```bash
# Format code
ruff format .

# Lint
ruff check .

# Type check
mypy app.py guard_pipeline.py analytics_service.py
```

### JavaScript/CSS
- **Formatter**: Prettier (if configured)
- **No minification** in source files
- **Vanilla JS/ES6+** preferred

### CSS
- **Custom properties** for theming
- **Mobile-first** responsive design
- **WCAG 2.1 AA** contrast ratios

## Testing

### Run All Tests
```bash
# Unit tests
python -m pytest test_*.py -v

# UI verification
python tests/verify_appearance.py
python tests/glass_check.py

# Accessibility
python scripts/audit_a11y.py --label local

# Coverage
python -m pytest --cov=. --cov-report=html
```

### Test Categories
| Test File | Purpose |
|-----------|---------|
| `test_guard_inference.py` | Guard pipeline, models, calibration |
| `test_auth_and_security.py` | Auth, OTP, CSRF, rate limits |
| `test_analytics_api.py` | Dashboard APIs, exports |
| `test_workspace_regressions.py` | Chat, files, sessions |
| `verify_appearance.py` | Theme rendering, contrast, IDs |
| `glass_check.py` | Glass theme UI regression |
| `audit_a11y.py` | WCAG 2.1 AA accessibility |

## Pull Request Process

1. **Create PR** from your fork
2. **Fill out PR template** completely
3. **Ensure all checks pass**:
   - [ ] Linting (ruff)
   - [ ] Type checking (mypy)
   - [ ] Unit tests pass
   - [ ] UI verification passes
   - [ ] Accessibility audit passes
   - [ ] No console errors
2. **Request review** from code owners
3. **Address feedback** promptly
3. **Squash commits** before merge (maintainers will do this)

## Commit Message Convention

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting, no logic change
- `refactor`: Code restructuring
- `perf`: Performance improvement
- `test`: Adding/modifying tests
- `chore`: Maintenance, deps, config
- `security`: Security fix

Examples:
```
feat(auth): add passkey authentication support
fix(guard): prevent Llama Guard 3 unconditional execution
docs(api): add OpenAPI spec for /api/v1/analytics
security(auth): fix CSRF token validation bypass
```

## Architecture Guidelines

### Backend (Flask)
- **Blueprints** for modularity (`/blueprints`)
- **Service layer** for business logic
- **Repository pattern** for data access
- **Dependency injection** via Flask app context

### Frontend (Vanilla JS)
- **Module pattern** with IIFE
- **Event delegation** for dynamic content
- **CSS custom properties** for theming
- **IntersectionObserver** for lazy loading

### Guard Pipeline
- **Stage-based** processing
- **Fail-closed** on errors
- **Calibrated probabilities** for decisions
- **Audit trail** for all decisions

## Security Guidelines

- **Never** commit secrets (use `.env` or GitHub secrets)
- **Validate** all inputs server-side
- **Sanitize** outputs for XSS prevention
- **Parameterize** all SQL queries
- **Rate limit** sensitive endpoints
- **Log** security events (no PII in logs)

## Documentation

- Update `README.md` for user-facing changes
- Update `CHANGES_SUMMARY.md` for significant changes
- Update `AUDIT_REPORT.md` for security/audit changes
- Add docstrings for new functions/classes
- Update OpenAPI spec for API changes

## Release Process

1. **Version bump** in `pyproject.toml` / `setup.py`
2. **Update CHANGES_SUMMARY.md**
3. **Create PR** with version bump
3. **Tag release**: `git tag v1.2.3 && git push origin v1.2.3`
3. **GitHub Actions** handles:
   - Build & test
   - Docker image build
   - GitHub Release creation
   - PyPI publish (if stable)
   - Docker Hub publish

## Getting Help

- **Discord**: [Hybim AI Community](https://discord.gg/hybim-ai)
- **GitHub Discussions**: For questions and ideas
- **Security issues**: See [SECURITY.md](SECURITY.md)
- **Documentation**: [docs.hybim.ai](https://docs.hybim.ai)

## Code of Conduct

We follow the [Contributor Covenant](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). By participating, you agree to uphold this code.

## License

By contributing, you agree that your contributions will be licensed under the project's [LICENSE](LICENSE).