from __future__ import annotations

import base64
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values, load_dotenv
from fabric import Connection, task
from invoke import Collection


DEPLOY_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEPLOY_DIR.parent

load_dotenv(DEPLOY_DIR / ".credentials.env")
load_dotenv(DEPLOY_DIR / "deploy.env")


def get_env(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(name)
        if value is None:
            continue
        value = value.strip()
        if value:
            return value
    return None


def env_value(
    *names: str,
    default: Optional[str] = None,
    required: bool = False,
    hint: Optional[str] = None,
) -> Optional[str]:
    value = get_env(*names)
    if value:
        return value
    if required:
        if hint:
            raise RuntimeError(f"Missing required environment variable: {hint}")
        raise RuntimeError(f"Missing required environment variable: {' or '.join(names)}")
    return default


def require_env(*names: str, hint: Optional[str] = None) -> str:
    value = env_value(*names, required=True, hint=hint)
    assert value is not None
    return value


ENV_GITHUB_APP_REPO = ("GITHUB_APP_REPO",)
ENV_DOMAIN = ("DOMAIN_NAME", "DOMAIN")
ENV_HOST = ("DEPLOY_HOST", "HOST")
ENV_DEPLOY_USER = ("DEPLOY_USER",)
ENV_APP_USER = ("APP_USER",)
ENV_KEY_FILENAME = ("KEY_FILENAME",)
ENV_PROJECT_NAME = ("PROJECT_NAME",)
ENV_VITE_API_BASE = ("VITE_API_BASE",)
ENV_VITE_SITE_URL = ("VITE_SITE_URL",)
ENV_VITE_OG_IMAGE = ("VITE_OG_IMAGE",)


USER = env_value(*ENV_DEPLOY_USER, default="ubuntu")
APP_USER = env_value(*ENV_APP_USER, default=USER)


PROJECT_NAME = env_value(*ENV_PROJECT_NAME, default=PROJECT_ROOT.name)


def debug(msg: str) -> None:
    print(f"[fab] {msg}")


def get_github_token() -> Optional[str]:
    debug("Refreshing GitHub token via helper script")
    script_path = Path(__file__).resolve().parent / "scripts" / "get_github_app_token.py"
    if not script_path.is_file():
        debug(f"Token helper {script_path} missing")
        return None
    debug(f"Running token helper {script_path}")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        if stderr:
            debug(f"Token helper failed: {stderr}")
        elif stdout:
            debug(f"Token helper failed: {stdout}")
        else:
            debug(f"Token helper failed with exit code {result.returncode}")
        return None
    token = result.stdout.strip()
    if token:
        debug("Fetched GitHub App installation token via helper")
    else:
        debug("Helper returned empty token")
    return token or None


GITHUB_TOKEN = get_github_token()


def get_repo_url() -> str:
    github_repo = require_env(*ENV_GITHUB_APP_REPO)
    return f"https://github.com/{github_repo}.git"


def load_project_env_values() -> dict[str, str]:
    candidates = [
        PROJECT_ROOT / ".env-prod",
        PROJECT_ROOT / ".env",
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if not source:
        return {}

    raw_values = dotenv_values(source)
    values: dict[str, str] = {}
    for key, value in raw_values.items():
        if value is None:
            continue
        normalized = str(value).strip()
        if normalized:
            values[key] = normalized
    debug(f"Loaded project env values from {source}")
    return values


def resolve_frontend_build_env(domain_name: str, project_env: dict[str, str]) -> dict[str, str]:
    def pick(*names: str, default: Optional[str] = None) -> Optional[str]:
        for name in names:
            value = project_env.get(name)
            if value is None:
                value = os.environ.get(name)
            if value is None:
                continue
            normalized = str(value).strip()
            if normalized:
                return normalized
        return default

    api_base = pick("API_BASE_URL", "NEXT_PUBLIC_API_BASE_URL", *ENV_VITE_API_BASE, default=f"https://{domain_name}/api/v1")
    django_base_url = pick("DJANGO_BASE_URL", default=f"https://{domain_name}")
    site_url = pick("NEXT_PUBLIC_SITE_URL", "SITE_URL", *ENV_VITE_SITE_URL, default=f"https://{domain_name}")
    og_image = pick(*ENV_VITE_OG_IMAGE, default=f"{site_url}/og.png")
    turnstile_site_key = pick("NEXT_PUBLIC_TURNSTILE_SITEKEY", "TURNSTILE_SITEKEY")

    build_env = {
        "API_BASE_URL": api_base or "",
        "NEXT_PUBLIC_API_BASE_URL": api_base or "",
        "DJANGO_BASE_URL": django_base_url or "",
        "SITE_URL": site_url or "",
        "NEXT_PUBLIC_SITE_URL": site_url or "",
        "VITE_API_BASE": api_base or "",
        "VITE_SITE_URL": site_url or "",
        "VITE_OG_IMAGE": og_image or "",
    }
    if turnstile_site_key:
        build_env["NEXT_PUBLIC_TURNSTILE_SITEKEY"] = turnstile_site_key
    else:
        debug("WARN: NEXT_PUBLIC_TURNSTILE_SITEKEY is empty; sign-in CAPTCHA may fail in production.")

    return build_env

PROJECT_DIR = f"/srv/apps/{PROJECT_NAME}"
VENV_DIR = f"{PROJECT_DIR}/venv"
PYTHON_BIN = f"{VENV_DIR}/bin/python"
ENV_FILE = f"{PROJECT_DIR}/.env"
FRONTEND_DIR = f"{PROJECT_DIR}/frontend"
PERSISTED_PATHS = [
    ".env",
    "db.sqlite3",
    "media",
    "venv",
    "staticfiles",
    "frontend/node_modules",
]


def quote(value: str) -> str:
    return shlex.quote(value)


def run_as_app_user(
    c,
    command: str,
    *,
    cwd: Optional[str] = None,
    warn: bool = False,
):
    if USER == APP_USER:
        if cwd:
            with c.cd(cwd):
                return c.run(command, warn=warn)
        return c.run(command, warn=warn)

    snippet = command
    if cwd:
        snippet = f"cd {quote(cwd)} && {command}"
    return c.sudo(f"bash -lc {quote(snippet)}", user=APP_USER, warn=warn)


def remote_exists(c, path: str) -> bool:
    return c.run(f"test -e {quote(path)}", warn=True, hide=True).ok


def remote_dir_is_empty(c, path: str) -> bool:
    return c.run(
        f"test -z \"$(find {quote(path)} -mindepth 1 -maxdepth 1 -print -quit)\"",
        warn=True,
        hide=True,
    ).ok


def ensure_project_dir(c) -> None:
    c.run(f"mkdir -p {quote(PROJECT_DIR)}")
    if USER != APP_USER:
        c.sudo(f"chown {quote(APP_USER)}:{quote(APP_USER)} {quote(PROJECT_DIR)}")


def upload_env_file(c) -> None:
    candidates = [
        PROJECT_ROOT / ".env-prod",
        PROJECT_ROOT / ".env",
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if not source:
        debug("No .env file found; skipping environment upload")
        return

    remote_tmp = f"/tmp/{source.name}"
    debug(f"Uploading env file {source} to {ENV_FILE}")
    c.put(str(source), remote_tmp)
    c.sudo(f"mv {remote_tmp} {ENV_FILE}")
    c.sudo(f"chown {quote(APP_USER)}:{quote(APP_USER)} {quote(ENV_FILE)}")
    c.sudo(f"chmod 600 {quote(ENV_FILE)}")


def git_with_header(c, git_command: str, token: str, cwd: Optional[str] = None) -> bool:
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    cmd = (
        f'GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c http.extraHeader="Authorization: Basic {auth}" {git_command}'
    )
    location = cwd or "current directory"
    debug(f"Running git command in {location}: git {git_command}")
    result = run_as_app_user(c, cmd, cwd=cwd, warn=True)

    if result.failed:
        debug(f"git command failed with exit code {result.return_code}")
        return False
    return True


def run_plain_git(c, git_command: str, cwd: Optional[str] = None) -> None:
    debug(f"Running git command without token: git {git_command}")
    run_as_app_user(c, f"git {git_command}", cwd=cwd)


def run_git_command(c, git_command: str, cwd: Optional[str] = None, use_token: bool = False) -> None:
    global GITHUB_TOKEN
    if use_token and GITHUB_TOKEN:
        debug("Executing git command")
        if git_with_header(c, git_command, GITHUB_TOKEN, cwd=cwd):
            return
        raise RuntimeError("Git command failed")
    else:
        run_plain_git(c, git_command, cwd=cwd)


def clone_repo(c, repo_url: str, target_dir: str) -> None:
    clone_command = f"clone {quote(repo_url)} {quote(target_dir)}"
    if GITHUB_TOKEN and repo_url.startswith("https://"):
        debug("Cloning repository over HTTPS with token")
        run_git_command(c, clone_command, use_token=True)
        run_as_app_user(c, f"git -C {quote(target_dir)} remote set-url origin {quote(repo_url)}")
    else:
        debug(f"Cloning repository using {repo_url}")
        run_git_command(c, clone_command)


def bootstrap_existing_non_git_dir(c, repo_url: str) -> None:
    timestamp = c.run("date +%Y%m%d%H%M%S", hide=True).stdout.strip()
    backup_dir = f"{PROJECT_DIR}.pre-git-{timestamp}"

    debug(
        f"{PROJECT_DIR} exists but is not a git checkout; "
        f"moving it to {backup_dir} before cloning."
    )
    c.sudo(f"mv {quote(PROJECT_DIR)} {quote(backup_dir)}")
    c.sudo(f"mkdir -p {quote(PROJECT_DIR)}")
    c.sudo(f"chown {quote(APP_USER)}:{quote(APP_USER)} {quote(PROJECT_DIR)}")

    clone_repo(c, repo_url, PROJECT_DIR)

    for item in PERSISTED_PATHS:
        source = f"{backup_dir}/{item}"
        target = f"{PROJECT_DIR}/{item}"
        if not remote_exists(c, source):
            continue
        debug(f"Restoring persisted path: {item}")
        c.sudo(f"rm -rf {quote(target)}", warn=True)
        c.sudo(f"mkdir -p {quote(str(Path(target).parent))}")
        c.sudo(f"mv {quote(source)} {quote(target)}")
        c.sudo(f"chown -R {quote(APP_USER)}:{quote(APP_USER)} {quote(target)}")

    debug(f"Left one-time bootstrap backup at {backup_dir}")


def deploy_app_only(c, domain):
    """Activate a fast-forward app release with unchanged runtime and additive tables."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()

    def app(command):
        return run_as_app_user(c, command, cwd=PROJECT_DIR)

    run_git_command(c, "fetch origin main --prune", cwd=PROJECT_DIR, use_token=bool(GITHUB_TOKEN))
    previous = app("git rev-parse HEAD").stdout.strip()
    app(
        f"test \"$(git branch --show-current)\" = main && "
        f"test \"$(git rev-parse origin/main)\" = {quote(revision)} && "
        f"git merge-base --is-ancestor HEAD {quote(revision)} && "
        f"git diff --quiet HEAD && git diff --quiet HEAD {quote(revision)} -- "
        "requirements.txt static frontend && "
        f"{quote(PYTHON_BIN)} manage.py migrate --check"
    )
    # Use a disposable snapshot for the checks and migration. Running workers
    # continue using the old checkout, which is compatible with new tables.
    stage = app("mktemp -d").stdout.strip()
    try:
        app(
            f"set -o pipefail && git archive {quote(revision)} -- manage.py maps users "
            f"unconscious templates static .deploy/scripts/check_additive.py | tar -x -C {quote(stage)} && "
            f"ln -s {quote(ENV_FILE)} {quote(stage)}/.env && cd {quote(stage)} && "
            f"{quote(PYTHON_BIN)} manage.py check && "
            f"{quote(PYTHON_BIN)} manage.py shell < .deploy/scripts/check_additive.py && "
            f"{quote(PYTHON_BIN)} manage.py migrate --noinput && "
            f"{quote(PYTHON_BIN)} manage.py migrate --check"
        )
    finally:
        if stage.startswith("/tmp/tmp.") and "/" not in stage[5:]:
            app(f"rm -rf -- {quote(stage)}")

    socket = quote(f"app@{PROJECT_NAME}.socket")
    service = quote(f"app@{PROJECT_NAME}.service")

    def activate(target, *, rollback=False):
        c.sudo(f"systemctl stop {socket} {service}")
        command = "reset --keep" if rollback else "merge --ff-only"
        app(f"git {command} {quote(target)} && test \"$(git rev-parse HEAD)\" = {quote(target)}")
        c.sudo(f"systemctl start {socket}")
        # A request activates this socket-managed service (RefuseManualStart=yes).
        c.run(
            f"curl -fsS --max-time 30 --resolve {quote(domain + ':443:127.0.0.1')} "
            f"{quote('https://' + domain + '/accounts/login/')} -o /dev/null"
        )
        c.sudo(f"systemctl is-active --quiet {socket} && systemctl is-active --quiet {service}")
        app(f"{quote(PYTHON_BIN)} manage.py migrate --check")

    try:
        activate(revision)
    except Exception:
        debug(f"Activation failed. Restoring {previous} with the compatible additive schema.")
        activate(previous, rollback=True)
        raise


@task
def deploy(c, app_only=False):
    """Deploy the project to the server."""
    key_filename = require_env(*ENV_KEY_FILENAME)
    host = require_env(*ENV_HOST)
    repo_url = get_repo_url()
    domain_name = require_env(*ENV_DOMAIN)
    project_env_values = load_project_env_values()
    frontend_build_env = resolve_frontend_build_env(domain_name, project_env_values)

    debug(f"Using repo URL: {repo_url}")
    debug(f"Connecting to {USER}@{host} with key {key_filename}")
    c = Connection(
        host=host,
        user=USER,
        connect_kwargs={
            "key_filename": str(Path(f"~/.ssh/{key_filename}").expanduser())
        },
    )

    ensure_project_dir(c)
    lock = quote(f"/run/lock/{PROJECT_NAME}.deploy")
    c.sudo(f"mkdir {lock}")
    try:
        if app_only:
            deploy_app_only(c, domain_name)
        else:
            deploy_full(c, repo_url, frontend_build_env)
    finally:
        c.sudo(f"rmdir {lock}")


def deploy_full(c, repo_url, frontend_build_env):

    repo_has_git = c.run(f"test -d {PROJECT_DIR}/.git", warn=True).ok
    debug(f"Repo exists on server: {repo_has_git}")

    if not repo_has_git:
        if remote_dir_is_empty(c, PROJECT_DIR):
            clone_repo(c, repo_url, PROJECT_DIR)
        else:
            bootstrap_existing_non_git_dir(c, repo_url)
    else:
        debug("Updating existing repo with hard reset + pull on main")
        use_token = bool(GITHUB_TOKEN and repo_url.startswith("https://"))
        if use_token:
            run_git_command(c, "fetch origin main --prune", cwd=PROJECT_DIR, use_token=True)
        else:
            run_git_command(c, "fetch origin main --prune", cwd=PROJECT_DIR)
        run_git_command(c, "checkout main", cwd=PROJECT_DIR, use_token=False)
        run_git_command(c, "reset --hard origin/main", cwd=PROJECT_DIR, use_token=False)
        if use_token:
            run_git_command(c, "pull --ff-only origin main", cwd=PROJECT_DIR, use_token=True)
        else:
            run_git_command(c, "pull --ff-only origin main", cwd=PROJECT_DIR)

    upload_env_file(c)

    if c.run(f"test -d {VENV_DIR}", warn=True).failed:
        debug("Creating virtualenv")
        run_as_app_user(c, f"python3 -m venv {quote(VENV_DIR)}")

    debug(f"Installing Python requirements")
    run_as_app_user(c, f"{quote(f'{VENV_DIR}/bin/pip')} install --upgrade pip", cwd=PROJECT_DIR)
    run_as_app_user(c, f"{quote(f'{VENV_DIR}/bin/pip')} install -r requirements.txt", cwd=PROJECT_DIR)
    debug("Running collectstatic & migrate")
    run_as_app_user(c, f"{quote(PYTHON_BIN)} manage.py collectstatic --noinput", cwd=PROJECT_DIR)
    run_as_app_user(c, f"{quote(PYTHON_BIN)} manage.py migrate", cwd=PROJECT_DIR)

    if remote_exists(c, f"{FRONTEND_DIR}/package.json"):
        debug("Installing frontend dependencies")
        run_as_app_user(c, "npm ci", cwd=FRONTEND_DIR)
        debug("Building frontend")
        build_env_prefix = " ".join(
            f"{name}={shlex.quote(value)}"
            for name, value in frontend_build_env.items()
            if value
        )
        run_as_app_user(c, f"{build_env_prefix} npm run build".strip(), cwd=FRONTEND_DIR)
    else:
        debug("No frontend/package.json found; skipping frontend install and build")

    debug("Restarting services (best effort)")
    c.sudo(
        f"systemctl reset-failed app@{PROJECT_NAME}.service app@{PROJECT_NAME}.socket",
        warn=True,
    )
    c.sudo(f"systemctl restart app@{PROJECT_NAME}.socket", warn=True)
    app_refuse_manual = c.sudo(
        f"systemctl show app@{PROJECT_NAME}.service -p RefuseManualStart --value",
        hide=True,
        warn=True,
    )
    if not app_refuse_manual.failed and app_refuse_manual.stdout.strip().lower() == "yes":
        debug(
            f"Stopping app@{PROJECT_NAME}.service so socket activation "
            "reloads the deployed code"
        )
        c.sudo(f"systemctl stop app@{PROJECT_NAME}.service", warn=True)
    else:
        c.sudo(f"systemctl try-restart app@{PROJECT_NAME}.service", warn=True)
    c.sudo(f"systemctl try-restart node@{PROJECT_NAME}.service", warn=True)
    c.sudo(f"systemctl try-restart celery@{PROJECT_NAME}.service", warn=True)

ns = Collection(deploy)
