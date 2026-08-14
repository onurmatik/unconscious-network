from __future__ import annotations

import logging
import re
from collections.abc import Mapping


SENSITIVE_KEYS = frozenset(
    {
        'authorization',
        'token',
        'access_token',
        'refresh_token',
        'registration_access_token',
        'code',
        'code_verifier',
        'client_secret',
    }
)

TOKEN_PATTERN = re.compile(
    r'(?i)(authorization\s*[:=]\s*bearer\s+|'
    r'(?:registration_access_token|access_token|refresh_token|code_verifier|'
    r'client_secret|code|token)["\']?\s*[:=]\s*["\']?)'
    r'([^\s,"&;}\']+)'
)


def _redact(value):
    if isinstance(value, Mapping):
        return {
            key: ('[REDACTED]' if str(key).lower() in SENSITIVE_KEYS else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(_redact(item) for item in value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return TOKEN_PATTERN.sub(r'\1[REDACTED]', value)
    return value


class OAuthCredentialRedactionFilter(logging.Filter):
    def filter(self, record):
        record.msg = _redact(record.msg)
        record.args = _redact(record.args)
        return True
