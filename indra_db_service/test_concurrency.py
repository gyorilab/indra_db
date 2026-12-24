"""Tests for availability-oriented SQLite concurrency limits.

NOTE: The tests in this file should be run in isolation as they modify the
environment variables and reload the config, concurrency, and api modules.
"""

import importlib
import os
import sqlite3
from pathlib import Path
from uuid import uuid4

from flask import request

HERE = Path(__file__).resolve().parent


def _reload_app(
    enabled=True,
    deployment=None,
    sqlite_path=None,
    unlimited_roles="",
    global_max="10",
):
    os.environ["TESTING_DB_APP"] = "1"
    os.environ["INDRA_DB_API_VUE_ROOT"] = str(HERE)
    os.environ.pop("INDRA_DB_API_DEPLOYMENT", None)
    if deployment is not None:
        os.environ["INDRA_DB_API_DEPLOYMENT"] = deployment
    if enabled:
        os.environ["INDRA_DB_API_CONCURRENCY_LIMITING_ENABLED"] = "1"
    else:
        os.environ.pop("INDRA_DB_API_CONCURRENCY_LIMITING_ENABLED", None)
    if sqlite_path is None:
        sqlite_path = str(HERE / "_test_concurrency.sqlite")
    os.environ["INDRA_DB_API_CONCURRENCY_SQLITE"] = sqlite_path
    os.environ["INDRA_DB_API_UNLIMITED_ROLE_IDS"] = unlimited_roles
    os.environ["INDRA_DB_API_ANON_MAX_INFLIGHT"] = "2"
    os.environ["INDRA_DB_API_AUTH_MAX_INFLIGHT"] = "4"
    os.environ["INDRA_DB_API_GLOBAL_MAX_INFLIGHT"] = str(global_max)

    import indra_db_service.config as config
    import indra_db_service.concurrency as concurrency
    import indra_db_service.api as api

    importlib.reload(config)
    importlib.reload(concurrency)
    importlib.reload(api)

    # Import under TESTING so the app can start without the users DB, then
    # enable the limiter for these isolated tests.
    config.TESTING["status"] = False
    api.TESTING["status"] = False
    concurrency.config.TESTING["status"] = False
    concurrency.lookup_role_id_for_api_key = lambda api_key: None
    concurrency.lookup_user_for_jwt = lambda: None
    api.app.view_functions["get_statements"] = (
        lambda result_type, method: ("ok", 200)
    )
    api.app.view_functions["get_statements_by_query_json"] = (
        lambda result_type: ("ok", 200)
    )

    db_path = Path(sqlite_path)
    if db_path.exists():
        db_path.unlink()
    wal = Path(str(db_path) + "-wal")
    shm = Path(str(db_path) + "-shm")
    for extra in (wal, shm):
        if extra.exists():
            extra.unlink()
    return api, concurrency, db_path


def _insert_slots(concurrency, db_path, bucket_key, count):
    concurrency._ensure_store()
    conn = sqlite3.connect(str(db_path))
    try:
        for _ in range(count):
            conn.execute(
                """
                INSERT INTO api_inflight_slot (slot_id, bucket_key, expires_at)
                VALUES (?, ?, ?)
                """,
                (uuid4().hex, bucket_key, 10**12),
            )
        conn.commit()
    finally:
        conn.close()


def _slot_count(db_path, bucket_key=None):
    if not db_path.exists():
        return 0
    conn = sqlite3.connect(str(db_path))
    try:
        if bucket_key is None:
            row = conn.execute("SELECT COUNT(*) FROM api_inflight_slot").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) FROM api_inflight_slot WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()
        return row[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


def _from_agents(client, query="", deployment=None):
    prefix = f"/{deployment}" if deployment else ""
    if query and not query.startswith("?"):
        query = "?" + query
    return client.get(
        f"{prefix}/statements/from_agents{query or '?subject=MEK&object=ERK'}"
    )


def test_limiting_off_by_default(tmp_path):
    api, _, db_path = _reload_app(enabled=False, sqlite_path=str(tmp_path / "off.sqlite"))
    client = api.app.test_client()
    for _ in range(3):
        resp = _from_agents(client)
        assert resp.status_code != 429
    assert _slot_count(db_path) == 0


def test_anonymous_cap_rejects_third_inflight_query(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "anon.sqlite")
    )
    _insert_slots(concurrency, db_path, "ip:127.0.0.1", 2)
    resp = _from_agents(api.app.test_client())
    assert resp.status_code == 429
    assert resp.get_json()["reason"] == "Too many concurrent queries."
    assert resp.headers["Retry-After"] == "2"


def test_authenticated_cap_is_higher_than_ip(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "auth.sqlite")
    )
    concurrency.lookup_role_id_for_api_key = lambda api_key: 7
    _insert_slots(concurrency, db_path, "role:7", 2)
    resp = _from_agents(api.app.test_client(), query="api_key=registered")
    assert resp.status_code != 429

    _insert_slots(concurrency, db_path, "role:7", 4)
    resp = _from_agents(api.app.test_client(), query="api_key=registered")
    assert resp.status_code == 429


def test_unlimited_role_skips_per_client_cap(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "lab.sqlite"),
        unlimited_roles="99",
        global_max="10",
    )
    concurrency.lookup_role_id_for_api_key = lambda api_key: 99
    _insert_slots(concurrency, db_path, "role:99", 4)
    resp = _from_agents(api.app.test_client(), query="api_key=lab")
    assert resp.status_code != 429


def test_global_cap_rejects_even_when_client_is_under_limit(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "global.sqlite"),
        global_max="3",
    )
    _insert_slots(concurrency, db_path, "ip:10.0.0.1", 2)
    _insert_slots(concurrency, db_path, "ip:10.0.0.2", 1)
    resp = _from_agents(api.app.test_client())
    assert resp.status_code == 429


def test_invalid_api_key_falls_back_to_ip_bucket(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "invalid.sqlite")
    )
    concurrency.lookup_role_id_for_api_key = lambda api_key: None
    _insert_slots(concurrency, db_path, "ip:127.0.0.1", 2)
    resp = _from_agents(api.app.test_client(), query="api_key=not-a-real-key")
    assert resp.status_code == 429


def test_healthcheck_is_exempt(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "health.sqlite")
    )
    _insert_slots(concurrency, db_path, "ip:127.0.0.1", 2)
    resp = api.app.test_client().get("/healthcheck")
    assert resp.status_code == 200


def test_search_ui_routes_are_exempt(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "ui.sqlite")
    )
    _insert_slots(concurrency, db_path, "ip:127.0.0.1", 2)
    client = api.app.test_client()
    assert _from_agents(client, query="format=json-js").status_code != 429
    assert _from_agents(client, query="format=html").status_code != 429
    assert client.get("/ground?agent=MEK").status_code != 429
    assert client.post("/expand", json={"agent_json": []}).status_code != 429


def test_query_route_is_counted(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "query.sqlite")
    )
    _insert_slots(concurrency, db_path, "ip:127.0.0.1", 2)
    resp = api.app.test_client().post("/query/statements", json={"query": {}})
    assert resp.status_code == 429


def test_api_key_remains_available_after_limiter(tmp_path):
    api, concurrency, _ = _reload_app(
        sqlite_path=str(tmp_path / "apikey.sqlite")
    )
    concurrency.lookup_role_id_for_api_key = lambda api_key: 7
    seen = {}

    @api.app.before_request
    def _capture_api_key():
        seen["api_key"] = request.args.get("api_key")

    resp = _from_agents(api.app.test_client(), query="api_key=keep-me")
    assert resp.status_code != 429
    assert seen["api_key"] == "keep-me"


def test_slot_released_after_view_error(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "error.sqlite")
    )

    def _boom(result_type, method):
        raise RuntimeError("forced failure")

    api.app.view_functions["get_statements"] = _boom
    api.app.config["PROPAGATE_EXCEPTIONS"] = False
    resp = _from_agents(api.app.test_client())
    assert resp.status_code == 500
    assert _slot_count(db_path, "ip:127.0.0.1") == 0


def test_deployment_prefix_is_counted(tmp_path):
    api, concurrency, db_path = _reload_app(
        sqlite_path=str(tmp_path / "deploy.sqlite"),
        deployment="dev",
    )
    _insert_slots(concurrency, db_path, "ip:127.0.0.1", 2)
    resp = _from_agents(api.app.test_client(), deployment="dev")
    assert resp.status_code == 429
    health = api.app.test_client().get("/dev/healthcheck")
    assert health.status_code == 200
