# INSIGHT AI - Deployment Guide

## 1. Deployment Architecture

Deploy the React frontend and FastAPI backend as separate services.

- Frontend: static hosting; publish the frontend/dist directory.
- Backend: Python hosting running the FastAPI application.
- Database: SQLite stored on persistent writable storage.

## 2. Backend Setup

Install dependencies from the repository root:

    python -m pip install -r requirements.txt

Start the application:

    uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

Configure the hosting platform to use its assigned port when required.

Health check endpoint: /health

## 3. Persistent Storage

Set INSIGHT_AI_DATA_DIR to an absolute path on persistent storage.

The directory stores:
- insight.db
- uploads/
- models/
- model_signing.key (when using the local signing-key fallback)

Keep this storage across application restarts and deployments.

SQLite is intended for a single backend instance with persistent local storage.
Do not run multiple backend replicas against an ordinary shared network filesystem.
If INSIGHT_AI_DB_PATH is configured, its parent directory must also be persistent.

## 4. Backend Environment Variables

Configure these variables in the hosting platform's environment settings:

- INSIGHT_AI_DATA_DIR: persistent writable data directory.
- INSIGHT_AI_DB_PATH: optional explicit database path.
- INSIGHT_AI_CORS_ORIGINS: exact frontend origin or comma-separated origins.
- INSIGHT_AI_ALLOWED_HOSTS: exact backend hostname(s), comma-separated; configure the public backend domain in production.
- INSIGHT_AI_COOKIE_SECURE: true in HTTPS production.
- INSIGHT_AI_COOKIE_SAMESITE: none for cross-site frontend/backend deployments.
- INSIGHT_AI_MODEL_SIGNING_KEY: private signing secret of at least 32 bytes.

- INSIGHT_AI_AUTH_LOGIN_LIMIT: maximum login attempts per client IP (default 10).
- INSIGHT_AI_AUTH_LOGIN_WINDOW_SECONDS: login rate-limit window in seconds (default 900).
- INSIGHT_AI_AUTH_REGISTER_LIMIT: maximum registration attempts per client IP (default 5).
- INSIGHT_AI_AUTH_REGISTER_WINDOW_SECONDS: registration rate-limit window in seconds (default 3600).

Authentication rate limits are stored in SQLite and use fixed time windows.
They are suitable for a single backend instance. The application does not
currently trust X-Forwarded-For. Behind a reverse proxy, configure trusted
client-IP handling before relying on per-client rate limits; otherwise,
visitors may share the proxy's IP-based limit. Do not trust arbitrary forwarded
headers from untrusted clients.

Do not commit real secrets or production environment files.
The .env.example file is a template; environment variables are not automatically loaded from it.

## 5. Frontend Configuration

Set VITE_API_URL to the public backend URL before building the frontend.

From the frontend directory:

    npm ci
    npm run lint
    npm run build

Publish the generated frontend/dist directory.
VITE_API_URL is embedded into the frontend build. Rebuild after changing it.

## 6. CORS and Authentication Cookies

Set INSIGHT_AI_CORS_ORIGINS to the exact frontend origin.
Set INSIGHT_AI_ALLOWED_HOSTS to the exact public backend hostname(s). Do not use wildcards or include schemes and ports.
Do not use a wildcard origin with credentialed requests.

For separate cross-site frontend and backend domains, use HTTPS and configure:

    INSIGHT_AI_COOKIE_SECURE=true
    INSIGHT_AI_COOKIE_SAMESITE=none

SameSite=None requires Secure cookies.
For same-site subdomains, SameSite=Lax may be appropriate.
Restart the backend after changing environment variables.

### HTTPS and Reverse Proxy

In production, terminate TLS at the hosting platform or its trusted
reverse proxy. Configure that layer to redirect HTTP requests to HTTPS
and renew TLS certificates.

The backend should receive traffic through the hosting platform's
intended private or proxied connection. Do not expose an unprotected
backend endpoint publicly when the deployment architecture provides
a private connection.

The application does not currently enable HTTPS redirect middleware
or trust forwarded proxy headers. This is intentional: proxy behaviour
and trusted proxy addresses differ between hosting providers. Do not
enable proxy-header trust for arbitrary clients.

Authentication rate limiting currently uses the direct connection
address (`request.client.host`). Behind a reverse proxy, multiple
visitors may therefore share the proxy's rate-limit identity. Before
enabling proxy-aware client IP handling, configure the actual trusted
proxy addresses and ensure the proxy overwrites forwarded headers
rather than accepting client-supplied values.

Verify that the public frontend and backend are both accessible only
through HTTPS, and that Secure cookies are enabled in production.

## 7. Model Signing Key

Provide INSIGHT_AI_MODEL_SIGNING_KEY as a private random secret of at least 32 bytes.
One way to generate a key is:

    openssl rand -hex 32

Keep the key stable and protected across restarts and deployments.
Changing the key can prevent verification of packages signed with the previous key.
Only import model packages from trusted sources.

## 8. Production Checklist

- [ ] Frontend and backend use HTTPS.
- [ ] Production CORS origins are exact and trusted.
- [ ] Secure cookie settings are configured.
- [ ] Signing key is private and persistent.
- [ ] Database and uploaded files use persistent storage.
- [ ] Production secrets are not committed to Git.
- [ ] Backend health endpoint responds successfully.
- [ ] Backend tests pass.
- [ ] Frontend lint and build pass.

## 9. Troubleshooting

- CORS errors: verify the exact frontend origin and backend CORS configuration.
- Login/session problems: check HTTPS, Secure, and SameSite cookie settings.
- Missing datasets or models after restart: verify persistent storage configuration.
- Model import signature errors: verify that the same trusted signing key is configured.
- Frontend API errors: verify VITE_API_URL and rebuild the frontend.

## 10. Important Notes

Hosting providers use different port and environment-variable conventions.
Adapt the start command to the selected provider.
Choose a hosting platform only after confirming persistent disk support and deployment requirements.
