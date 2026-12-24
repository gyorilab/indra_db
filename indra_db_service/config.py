__all__ = [
    "BEHIND_PROXY",
    "TITLE",
    "DEPLOYMENT",
    "BASE_URL",
    "VUE_ROOT",
    "MAX_STMTS",
    "MAX_LIST_LEN",
    "REDACT_MESSAGE",
    "TESTING",
    "jwt_nontest_optional",
    "CURATOR_SALT",
    "CONCURRENCY_LIMITING_ENABLED",
    "ANON_MAX_INFLIGHT",
    "AUTH_MAX_INFLIGHT",
    "GLOBAL_MAX_INFLIGHT",
    "SLOT_TTL_SECONDS",
    "CONCURRENCY_SQLITE_PATH",
    "UNLIMITED_ROLE_IDS",
]

from os import environ
from pathlib import Path
from flask_jwt_extended import jwt_required


def _parse_role_ids(raw):
    role_ids = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            role_ids.add(int(part))
    return role_ids


# Concurrency limit defaults set for a 8-threaded deployment.
BEHIND_PROXY = environ.get("INDRA_DB_API_BEHIND_PROXY", "0") == "1"
CONCURRENCY_LIMITING_ENABLED = environ.get("INDRA_DB_API_CONCURRENCY_LIMITING_ENABLED", "0") == "1"
ANON_MAX_INFLIGHT = int(environ.get("INDRA_DB_API_ANON_MAX_INFLIGHT", "2"))
AUTH_MAX_INFLIGHT = int(environ.get("INDRA_DB_API_AUTH_MAX_INFLIGHT", "6"))
# Leave at least one worker free for health checks and the search UI.
# This is the total number of requests that can be in flight across all workers.
GLOBAL_MAX_INFLIGHT = int(environ.get("INDRA_DB_API_GLOBAL_MAX_INFLIGHT", "6"))
SLOT_TTL_SECONDS = int(environ.get("INDRA_DB_API_SLOT_TTL", "360"))
CONCURRENCY_SQLITE_PATH = environ.get(
    "INDRA_DB_API_CONCURRENCY_SQLITE",
    "/tmp/indra_db_api_concurrency.sqlite",
)
UNLIMITED_ROLE_IDS = _parse_role_ids(
    environ.get("INDRA_DB_API_UNLIMITED_ROLE_IDS", "")
)
TITLE = "The INDRA Database"
DEPLOYMENT = environ.get("INDRA_DB_API_DEPLOYMENT")
BASE_URL = environ.get("INDRA_DB_API_BASE_URL")
CURATOR_SALT = environ.get("INDRA_DB_API_CURATOR_SALT")
VUE_ROOT = environ.get("INDRA_DB_API_VUE_ROOT")
if VUE_ROOT is not None and not VUE_ROOT.startswith("http"):
    VUE_ROOT = Path(VUE_ROOT).expanduser()
    if not VUE_ROOT.is_absolute():
        VUE_ROOT = Path(__file__).parent.absolute() / VUE_ROOT
MAX_STMTS = 500
MAX_LIST_LEN = 2000
REDACT_MESSAGE = "[MISSING/INVALID CREDENTIALS: limited to 200 char for Elsevier]"

TESTING = {}
if environ.get("TESTING_DB_APP") == "1":
    TESTING["status"] = True
else:
    TESTING["status"] = False
TESTING["deployment"] = ""
TESTING["vue-root"] = ""


def jwt_nontest_optional(func):
    if TESTING["status"]:
        return func
    else:
        return jwt_required(optional=True)(func)
