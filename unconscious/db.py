from django.db import close_old_connections, connection


def run_db_task(func, /, *args, **kwargs):
    """Manage connections on the worker thread outside Django's request cycle."""
    # Thread-sensitive async calls can run on the caller's transaction thread.
    if connection.in_atomic_block:
        return func(*args, **kwargs)

    close_old_connections()
    try:
        return func(*args, **kwargs)
    finally:
        close_old_connections()
