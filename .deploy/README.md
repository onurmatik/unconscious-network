
cd .deploy/
fab deploy

# Deploy will upload ../.env-prod (preferred) or ../.env to /srv/apps/{PROJECT_NAME}/.env

# Files
- `.credentials.env`: GitHub App credentials used by `scripts/get_github_app_token.py`
- `deploy.env`: per-project deploy config (PROJECT_NAME, GITHUB_APP_REPO, DEPLOY_HOST, DOMAIN, etc.)

# Tip
Copy `.deploy` between projects and only edit `deploy.env` to point at the new repo/host/domain.

# Passwordless authentication

Local development defaults to Django's console email backend. For production,
add the following values to `.env-prod` before deploying:

```dotenv
DJANGO_EMAIL_BACKEND=django_ses.SESBackend
AWS_SES_ACCESS_KEY_ID=
AWS_SES_SECRET_ACCESS_KEY=
AWS_SES_REGION_NAME=
USE_SES_V2=true
# Optional; defaults to email.<region>.amazonaws.com.
AWS_SES_REGION_ENDPOINT=
# Optional SES delivery/bounce monitoring configuration set.
AWS_SES_CONFIGURATION_SET=
DEFAULT_FROM_EMAIL=Unconscious Network <hello@unconscious.network>
# Optional; defaults to 10 years.
DJANGO_SESSION_COOKIE_AGE=315360000
```

SES-specific credentials take precedence over the existing `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION` values, which remain supported
as fallbacks. The SES region must contain the verified `unconscious.network`
domain identity, and the IAM principal needs permission to send through SES.
Confirm that the SES account has production sending access before launch.

# MCP and OAuth process

The MCP endpoint requires ASGI lifespan support and must run with Uvicorn, not
the WSGI application. See `../docs/mcp-oauth.md` for migrations, environment
settings, reverse-proxy paths, and the production command. A systemd unit should
use the equivalent of:

```shell
/srv/apps/unconsciousnetwork/venv/bin/uvicorn unconscious.asgi:application \
  --host 127.0.0.1 --port 8000 --proxy-headers \
  --forwarded-allow-ips 127.0.0.1 --no-access-log
```
