"""Concurrency limits that keep one client from occupying the API."""

import logging
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from flask import g, request
from flask_jwt_extended import get_jwt_identity, verify_jwt_in_request

from indra_db_service import config
from indra_db_service.errors import TooManyConcurrentQueries
from indralab_auth_tools.src.database import db_session
from indralab_auth_tools.src.models import Role, BadIdentity, User


logger = logging.getLogger("db rest api")

_UI_FORMATS = {"json-js", "html"}
_FROM_AGENTS_PATH = "/statements/from_agents"

_SLOT_ATTR = "concurrency_slot_id"
_RETRY_AFTER_SECONDS = "2"


def _normalized_path(path):
    # Chek if there is a deployment prefix and remove it before check
    deployment = config.DEPLOYMENT
    if not deployment:
        return path
    prefix = f"/{deployment}"
    if path == prefix:
        return "/"
    if path.startswith(prefix + "/"):
        return path[len(prefix):]
    return path


def is_limited_request(path, query_args=None) -> bool:
    """Return whether a request counts against the concurrency caps.

    Parameters
    ----------
    path :
        The raw request path, including any deployment prefix.
    query_args :
        Query parameters for the request. Defaults to the current Flask
        request args when omitted.

    Returns
    -------
    :
        True if the request is a counted heavy JSON query.
    """
    path = _normalized_path(path)
    if query_args is None:
        query_args = request.args
    if path.startswith("/query/"):
        return True
    if path != _FROM_AGENTS_PATH:
        return False
    fmt = str(query_args.get("format", "json")).lower()
    return fmt not in _UI_FORMATS


def lookup_role_id_for_api_key(api_key):
    """Return the role id for an API key without mutating access counts.

    Parameters
    ----------
    api_key :
        The API key from the query string.

    Returns
    -------
    :
        The matching role id, or None if the key is missing or invalid.
    """
    if not api_key:
        return None
    try:

        if db_session is None:
            return None
        with db_session() as session:
            role = session.query(Role).filter(Role.api_key == api_key).first()
            if role is None:
                return None
            return role.id
    except Exception:
        logger.exception("Failed to look up API key role for concurrency limiting.")
        return None


def lookup_user_for_jwt():
    """Return the current JWT user, if the request is logged in.

    Returns
    -------
    :
        The authenticated user, or None.
    """
    try:
        verify_jwt_in_request(optional=True)
        identity = get_jwt_identity()
        if not identity:
            return None
        return User.get_by_identity(identity)
    except BadIdentity:
        return None
    except Exception:
        logger.exception("Failed to look up JWT user for concurrency limiting.")
        return None


def caller_bucket():
    """Return the concurrency bucket and cap for the current request.

    Returns
    -------
    :
        A ``(bucket_key, max_inflight)`` pair. ``max_inflight`` is None when
        the caller is unlimited.
    """
    api_key = request.args.get("api_key")
    if api_key:
        role_id = lookup_role_id_for_api_key(api_key)
        if role_id is not None:
            if role_id in config.UNLIMITED_ROLE_IDS:
                return f"role:{role_id}", None
            return f"role:{role_id}", config.AUTH_MAX_INFLIGHT

    user = lookup_user_for_jwt()
    if user is not None:
        role_ids = {role.id for role in getattr(user, "roles", [])}
        if role_ids & config.UNLIMITED_ROLE_IDS:
            return f"user:{user.id}", None
        return f"user:{user.id}", config.AUTH_MAX_INFLIGHT

    remote_addr = request.remote_addr or "unknown"
    return f"ip:{remote_addr}", config.ANON_MAX_INFLIGHT


def acquire_slot(bucket_key, limit):
    """Reserve one in-flight slot if the client and global caps allow it.

    Parameters
    ----------
    bucket_key :
        The caller bucket identifier.
    limit :
        The maximum number of in-flight slots allowed for the bucket.
        ``None`` means the caller has no per-client cap, but the request
        still counts against the global cap.

    Returns
    -------
    :
        The new slot id, or None if the client or global cap is already
        reached.
    """
    _ensure_store()
    slot_id = uuid4().hex
    now = time.time()
    expires_at = now + config.SLOT_TTL_SECONDS
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "DELETE FROM api_inflight_slot WHERE expires_at < ?",
            (now,),
        )
        global_count = conn.execute(
            "SELECT COUNT(*) FROM api_inflight_slot"
        ).fetchone()[0]
        if global_count >= config.GLOBAL_MAX_INFLIGHT:
            conn.execute("COMMIT")
            return None
        if limit is not None:
            client_count = conn.execute(
                "SELECT COUNT(*) FROM api_inflight_slot WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()[0]
            if client_count >= limit:
                conn.execute("COMMIT")
                return None
        conn.execute(
            """
            INSERT INTO api_inflight_slot (slot_id, bucket_key, expires_at)
            VALUES (?, ?, ?)
            """,
            (slot_id, bucket_key, expires_at),
        )
        conn.execute("COMMIT")
        return slot_id
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def release_slot(slot_id):
    """Release a previously acquired in-flight slot.

    Parameters
    ----------
    slot_id :
        The slot identifier returned by ``acquire_slot``.
    """
    if not slot_id:
        return
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "DELETE FROM api_inflight_slot WHERE slot_id = ?",
            (slot_id,),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def maybe_acquire_request_slot():
    """Acquire a slot for the current request when limiting applies.

    Returns
    -------
    :
        None if the request may proceed, otherwise a 429 response.
    """
    limiting_active = bool(config.CONCURRENCY_ENABLED) and not config.TESTING["status"]
    if not limiting_active or not is_limited_request(request.path):
        return None

    try:
        bucket_key, limit = caller_bucket()
        slot_id = acquire_slot(bucket_key, limit)
    except Exception:
        logger.exception("Concurrency limiter failed; allowing the request.")
        return None

    if slot_id is None:
        resp, status = TooManyConcurrentQueries().response()
        resp.headers["Retry-After"] = _RETRY_AFTER_SECONDS
        return resp, status

    setattr(g, _SLOT_ATTR, slot_id)
    return None


def release_request_slot():
    """Release the concurrency slot held by the current request, if any."""
    slot_id = getattr(g, _SLOT_ATTR, None)
    if slot_id is None:
        return
    try:
        release_slot(slot_id)
    except Exception:
        logger.exception("Failed to release concurrency slot %s.", slot_id)
    finally:
        setattr(g, _SLOT_ATTR, None)


def _connect():
    db_path = Path(config.CONCURRENCY_SQLITE_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        timeout=5,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _ensure_store():
    conn = _connect()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_inflight_slot (
                slot_id TEXT PRIMARY KEY,
                bucket_key TEXT NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS api_inflight_slot_bucket
            ON api_inflight_slot (bucket_key, expires_at)
            """
        )
    finally:
        conn.close()
