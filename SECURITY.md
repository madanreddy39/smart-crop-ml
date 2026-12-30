# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **KrishiAI (`smart-crop-ml`)**, please do **not** open a public GitHub issue with exploit details. Instead:

1. Use GitHub's **Private Vulnerability Reporting** ("Security" tab → "Report a vulnerability") if enabled, or contact the maintainer directly.
2. Include a clear description of the issue, steps to reproduce, and potential impact.

We aim to acknowledge reports within 48 hours and release a fix as soon as verified.

## Security Design & Hardening

- **Secrets Management**: Optional third-party API keys (such as `DATA_GOV_API_KEY`) are loaded strictly from environment variables and are never committed to source control.
- **Database Access**: The SQLite FTS5 village lookup index (`data/processed/india_villages.db`) is opened in read-only URI mode (`?mode=ro`), and search queries extract sanitized word tokens before building FTS5 expressions to prevent query syntax injection.
- **Input Validation**: All API request parameters are strictly bounded via Pydantic (`Field` constraints on coordinates, pH, acreage, budget, duration, and string lengths) and FastAPI `Query` constraints.
- **Frontend XSS Mitigation**: All dynamic API responses and error messages rendered in `static/index.html` are HTML-escaped, and dynamic image URLs are restricted to `https://` non-SVG sources.
- **HTTP Security Headers**: FastAPI middleware attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `Content-Security-Policy` headers on responses.
- **Model Artifact Trust**: `models/yield_lgbm.joblib` uses `joblib` serialization; only load model artifacts produced from trusted training runs inside this repository.
