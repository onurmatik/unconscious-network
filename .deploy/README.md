
cd .deploy/
fab deploy

# Deploy will upload ../.env-prod (preferred) or ../.env to /srv/apps/{PROJECT_NAME}/.env

For an existing socket-activated production checkout, use `fab deploy --app-only`
when the runtime, dependencies, static assets and server environment are unchanged.
It checks that the local revision matches the fetched main branch, stages the
code separately and permits only pending migrations that create tables. It
switches the checkout after migration, starts the socket and checks login over
HTTPS. A failed activation restores the previous revision, leaving additive
tables in place. Both deploy modes use the same server lock.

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
TURNSTILE_SITEKEY=
TURNSTILE_SECRETKEY=
```

SES-specific credentials take precedence over the existing `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION` values, which remain supported
as fallbacks. The SES region must contain the verified `unconscious.network`
domain identity, and the IAM principal needs permission to send through SES.
Confirm that the SES account has production sending access before launch.

Register the production hostname in Cloudflare Turnstile. Both forms require
server verification in production. Local development with DEBUG enabled skips
the challenge only when both keys are absent. The proxy must overwrite
`X-Real-IP` with `$remote_addr` and connect via a Unix socket or loopback.

The login and signup endpoints share limits of 10 attempts per IP in 10
minutes and 3 per address per hour, with a 60-second cooldown per address.
Only the latest link is valid. Its fragment is removed from browser history
and submitted in a CSRF-protected POST after confirmation. A pending link
expires after 10 minutes. Expired link and throttle rows are pruned on later
requests. Existing user accounts are unaffected.

## HTTPS and HSTS

With `DEBUG=False`, Django sends `Strict-Transport-Security: max-age=31536000; includeSubDomains; preload`
on HTTPS responses. Keep every subdomain on HTTPS, including new and internal
hosts. Browsers can retain the policy for a year after their last HTTPS visit.
The header does not submit the domain to the [browser preload list](https://hstspreload.org/).

Set `DJANGO_SECURE_HSTS_PRELOAD=false` to omit the preload directive.
`DJANGO_SECURE_HSTS_INCLUDE_SUBDOMAINS=false` omits both directives.
With `DJANGO_SECURE_HSTS_SECONDS` below 31536000, Django omits preload.
A value of zero disables the header but does not clear cached policies.

## Nginx

Install `nginx/unconsciousnetwork-logging.conf` in `/etc/nginx/conf.d/` and
`nginx/unconsciousnetwork-auth.conf` in `/etc/nginx/snippets/`. Include the
latter in both server blocks for unconscious.network. Test with `nginx -t`
before reloading. The site logs request paths without query strings and strips
query strings from referrers. Old magic links with query parameters redirect
to a fresh sign-in request. Keep request bodies out of all logs.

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
