import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.parse import unquote

import requests
from django.conf import settings
from django.utils import timezone


logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sitehits-bot")
_EXCLUDED_PATH_PREFIXES = (
    "/api/",
    "/static/",
    "/media/",
    "/__debug__/",
)
_STATIC_ASSET_SUFFIXES = {
    ".7z",
    ".avi",
    ".avif",
    ".bmp",
    ".br",
    ".bz2",
    ".css",
    ".csv",
    ".eot",
    ".flac",
    ".gif",
    ".gz",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".json",
    ".map",
    ".mjs",
    ".mov",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".ogg",
    ".otf",
    ".pdf",
    ".png",
    ".rar",
    ".svg",
    ".tar",
    ".tgz",
    ".tif",
    ".tiff",
    ".ttf",
    ".wav",
    ".webm",
    ".webp",
    ".woff",
    ".woff2",
    ".zip",
}
_DOCUMENT_CONTENT_TYPES = {
    "application/markdown",
    "application/xhtml+xml",
    "application/xml",
    "text/html",
    "text/markdown",
    "text/plain",
    "text/xml",
}
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
_PRIVATE_QUERY = re.compile(r"(?:^|[?&])(?:sesame|token|access_token|id_token|code)=", re.I)


class SiteHitsBotMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        # Apply the same exclusion to the browser script and the server-side event.
        path = "/" + request.path_info.casefold().lstrip("/")
        request.sitehits_excluded = (
            path.startswith(("/accounts/", "/o/", f"/{settings.ADMIN_URL.casefold()}"))
            or bool(_PRIVATE_QUERY.search(unquote(request.META.get("QUERY_STRING", ""))))
        )
        response = self.get_response(request)

        try:
            if _should_track(request, response):
                event = {
                    "url": request.build_absolute_uri(),
                    "user_agent": request.META.get("HTTP_USER_AGENT", ""),
                    "status_code": response.status_code,
                    "timestamp": timezone.now().isoformat(),
                }
                _schedule_bot_event(event, request.path)
        except Exception as exc:
            _log_failure("schedule_error", request.path, exc.__class__.__name__)

        return response


def _should_track(request, response):
    if request.sitehits_excluded or not settings.SITEHITS_BOT_TRACKING_ENABLED:
        return False
    if request.method not in {"GET", "HEAD"}:
        return False

    path = request.path_info.casefold()
    normalized_path = path if path.startswith("/") else f"/{path}"
    excluded_path_prefixes = (
        f"/{settings.ADMIN_URL.casefold()}",
        *_EXCLUDED_PATH_PREFIXES,
    )
    if any(
        normalized_path == prefix.removesuffix("/") or normalized_path.startswith(prefix)
        for prefix in excluded_path_prefixes
    ):
        return False

    filename = PurePosixPath(normalized_path).name
    suffix = PurePosixPath(filename).suffix
    if suffix in _STATIC_ASSET_SUFFIXES:
        return False
    if _is_crawler_document(filename):
        return True

    content_type = response.get("Content-Type", "").partition(";")[0].strip().casefold()
    return content_type in _DOCUMENT_CONTENT_TYPES or content_type.endswith("+xml")


def _is_crawler_document(filename):
    if filename in {"robots.txt", "llms.txt", "llms-full.txt"}:
        return True
    if filename.endswith((".md", ".markdown")):
        return True
    return filename.endswith(".xml") and "sitemap" in filename


def _schedule_bot_event(event, request_path):
    try:
        _executor.submit(_send_bot_event, event, request_path)
    except Exception as exc:
        _log_failure("schedule_error", request_path, exc.__class__.__name__)


def _send_bot_event(event, request_path):
    try:
        response = requests.post(
            settings.SITEHITS_BOT_EVENTS_URL,
            headers={
                "Authorization": f"Bearer {settings.SITEHITS_BOT_KEY}",
                "Content-Type": "application/json",
            },
            json=event,
            timeout=(2, 4),
        )
    except Exception as exc:
        _log_failure("network_error", request_path, exc.__class__.__name__)
        return

    if 200 <= response.status_code < 300:
        return

    try:
        error_message = _returned_error_message(response, event)
    except Exception as exc:
        error_message = f"unreadable error response ({exc.__class__.__name__})"
    _log_failure(response.status_code, request_path, error_message)


def _returned_error_message(response, event):
    message = ""
    try:
        payload = response.json()
    except (TypeError, ValueError):
        payload = None

    if isinstance(payload, dict):
        message = payload.get("error") or payload.get("message") or ""
        if isinstance(message, dict):
            message = message.get("message") or message.get("detail") or ""
    if not message:
        message = response.text or "no error message returned"

    return _safe_log_value(
        message,
        event.get("url", ""),
        event.get("user_agent", ""),
        settings.SITEHITS_BOT_KEY,
    )


def _safe_log_value(message, *sensitive_values):
    value = " ".join(str(message).split())
    for sensitive_value in sensitive_values:
        if sensitive_value:
            value = value.replace(str(sensitive_value), "[redacted]")
    value = _URL_PATTERN.sub("[redacted-url]", value)
    return value[:500]


def _log_failure(status, request_path, error_message):
    try:
        logger.warning(
            "SiteHits bot event failed status=%s path=%s error=%s",
            status,
            request_path,
            error_message,
        )
    except Exception:
        pass
