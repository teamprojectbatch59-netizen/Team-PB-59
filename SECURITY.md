# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.x.x   | ✅ Yes             |
| < 1.0   | ❌ No              |

## Reporting a Vulnerability

We take security vulnerabilities seriously. If you discover a security issue, please report it responsibly.

### How to Report

**Do NOT create a public GitHub issue for security vulnerabilities.**

Instead, please email us at: **security@hybim.ai**

Or use GitHub's private vulnerability reporting:
1. Go to the [Security tab](https://github.com/your-org/hybim-ai/security)
2. Click "Report a vulnerability"
3. Fill out the form with details

### What to Include

Please provide as much detail as possible:

- **Description**: Clear description of the vulnerability
- **Impact**: What could an attacker achieve?
- **Reproduction**: Steps to reproduce (or PoC code)
- **Affected components**: Which files/modules are affected?
- **Suggested fix**: If you have ideas for mitigation

### Response Timeline

| Severity | Initial Response | Fix Target |
|----------|------------------|------------|
| Critical | 24 hours         | 72 hours   |
| High     | 48 hours         | 1 week     |
| Medium   | 1 week           | 2 weeks    |
| Low      | 2 weeks          | Next release |

### What to Expect

1. **Acknowledgment**: We'll confirm receipt within the response timeline
2. **Investigation**: We'll investigate and validate the issue
3. **Fix Development**: We'll develop and test a fix
4. **Disclosure Coordination**: We'll coordinate public disclosure with you
5. **Credit**: We'll credit you in the security advisory (unless you prefer anonymity)

## Security Best Practices

### For Users
- Keep your installation updated
- Use strong, unique passwords
- Enable 2FA when available
- Regularly review audit logs
- Report suspicious activity immediately

### For Developers
- Never commit secrets (API keys, passwords, tokens)
- Use environment variables for configuration
- Run security scans before committing
- Keep dependencies updated
- Follow OWASP guidelines

## Security Features

Hybim AI includes several built-in security features:

- **Prompt Guard 2**: First-line defense against prompt injection
- **Multi-model screening**: DeBERTa, ModernBERT, Llama Guard 3, Qwen3-VL-4B
- **Output validation**: Llama Guard 3 reviews generated responses
- **Rate limiting**: Per-user and per-IP limits
- **CSRF protection**: All state-changing operations
- **Secure sessions**: HttpOnly, SameSite, Secure cookies
- **Content Security Policy**: Strict CSP headers
- **Audit logging**: All security events logged
- **Self-healing**: Automated false-positive correction with validation

## Compliance

Hybim AI is designed with these standards in mind:

- **OWASP Top 10** mitigations
- **WCAG 2.1 AA** accessibility
- **GDPR** data protection principles
- **SOC 2** security principles (audit logging, access control)

## Contact

For security questions or concerns:
- Email: security@hybim.ai
- PGP Key: Available on request
- Bug Bounty: See our [HackerOne program](https://hackerone.com/hybim-ai) (coming soon)