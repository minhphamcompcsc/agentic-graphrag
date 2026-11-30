import os
import sys
import xmlrpc.client
from importlib.metadata import version, PackageNotFoundError

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"

# Secrets come from .env only (no default value in the code). ODOO_PASSWORD is optional: without it the
# Odoo check only reads the server version (no login).
PG = dict(host="localhost", port=5432, dbname="kg_demo",
          user=os.getenv("PG_USER", "odoo"), password=os.getenv("PG_PASSWORD"))
ODOO_URL, ODOO_DB = "http://localhost:8069", "kg_demo"
ODOO_USER, ODOO_PWD = os.getenv("ODOO_USER", "admin"), os.getenv("ODOO_PASSWORD")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
EMBED_MODEL, EMBED_DIM = "bge-m3", 1024

SEEN = ["stock_no_negative", "stock_picking_invoice_link", "stock_picking_auto_create_lot",
        "stock_move_location", "stock_picking_back2draft"]
UNSEEN = ["stock_request"]
BASELINE = {"models": 439, "rel_fields": 2512}
PINNED = {"itext2kg": "1.1.0", "lightrag-hku": "1.5.7", "langchain-core": "0.3.86",
          "langchain-google-genai": "2.1.12", "langchain-ollama": "0.3.10", "neo4j": "5.28.8"}


def check_python():
    in_venv = sys.prefix != sys.base_prefix
    ver = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info[:2] != (3, 12):
        return FAIL, f"Python {ver}, 3.12 required"
    if not in_venv:
        return WARN, f"Python {ver} but the venv is NOT activated"
    return OK, f"Python {ver}, venv: {sys.prefix}"


def check_packages():
    wrong = []
    for pkg, want in PINNED.items():
        try:
            got = version(pkg)
            if got != want:
                wrong.append(f"{pkg} {got} ({want} required)")
        except PackageNotFoundError:
            wrong.append(f"{pkg} not installed")
    return (FAIL, "; ".join(wrong)) if wrong else (OK, "6 libraries at the pinned versions")


def check_postgres():
    import psycopg2
    if PG["password"] is None:
        return FAIL, "PG_PASSWORD is not set in .env"
    with psycopg2.connect(**PG) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM ir_model")
        models = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM ir_model_fields WHERE relation IS NOT NULL")
        rel = cur.fetchone()[0]
        cur.execute("""SELECT 1 FROM ir_module_module_dependency d
                       JOIN ir_module_module m ON m.id = d.module_id
                       WHERE m.name = 'stock_picking_invoice_link' AND d.name = 'stock_account'""")
        dep = cur.fetchone() is not None
    msg = f"{models} models, {rel} relational fields, dependency stock_account: {'yes' if dep else 'NO'}"
    if models != BASELINE["models"] or rel != BASELINE["rel_fields"] or not dep:
        return WARN, msg + f" (baseline {BASELINE['models']}/{BASELINE['rel_fields']})"
    return OK, msg


def check_odoo():
    common = xmlrpc.client.ServerProxy(f"{ODOO_URL}/xmlrpc/2/common")
    ver = common.version()["server_version"]
    if not ODOO_PWD:
        return WARN, f"Odoo {ver} is running; set ODOO_PASSWORD in .env to also check the installed modules"
    uid = common.authenticate(ODOO_DB, ODOO_USER, ODOO_PWD, {})
    if not uid:
        return FAIL, f"Odoo {ver} is running but login of {ODOO_USER} to {ODOO_DB} failed"
    obj = xmlrpc.client.ServerProxy(f"{ODOO_URL}/xmlrpc/2/object")
    rows = obj.execute_kw(ODOO_DB, uid, ODOO_PWD, "ir.module.module", "search_read",
                          [[["name", "in", SEEN + UNSEEN]]], {"fields": ["name", "state"]})
    state = {r["name"]: r["state"] for r in rows}
    missing = [m for m in SEEN if state.get(m) != "installed"]
    leaked = [m for m in UNSEEN if state.get(m) == "installed"]
    if not ver.startswith("18"):
        return FAIL, f"Odoo {ver}, 18.0 required"
    if missing:
        return FAIL, f"Seen modules not installed: {', '.join(missing)}"
    if leaked:
        return FAIL, f"Unseen module already installed: {', '.join(leaked)}"
    return OK, f"Odoo {ver}, 5/5 seen modules installed, stock_request not installed"


def check_neo4j():
    from neo4j import GraphDatabase
    if not all(NEO4J_AUTH):
        return FAIL, "NEO4J_USERNAME and NEO4J_PASSWORD must be set in .env"
    with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as drv:
        drv.verify_connectivity()
        apoc = drv.execute_query("RETURN apoc.version() AS v").records[0]["v"]
        nodes = drv.execute_query("MATCH (n) RETURN count(n) AS c").records[0]["c"]
    return OK, f"Connected, APOC {apoc}, {nodes} nodes"


def check_ollama():
    from langchain_ollama import OllamaEmbeddings
    # Vietnamese test sentence on purpose: checks that bge-m3 supports Vietnamese
    # ("Automatically deduct stock when a delivery is confirmed")
    vec = OllamaEmbeddings(model=EMBED_MODEL).embed_query("Tự động trừ kho khi xác nhận giao hàng")
    if len(vec) != EMBED_DIM:
        return FAIL, f"{EMBED_MODEL} returned {len(vec)} dimensions, {EMBED_DIM} required"
    return OK, f"{EMBED_MODEL} embedded a Vietnamese sentence: {len(vec)} dimensions"


def check_gemini():
    if not os.getenv("GOOGLE_API_KEY"):
        return FAIL, "GOOGLE_API_KEY not found in .env"
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
    out = llm.invoke("Answer with exactly one word: OK").content
    return OK, f"{GEMINI_MODEL} replied: {str(out).strip()[:40]!r}"


CHECKS = [("1. Python + venv", check_python), ("2. Pinned libraries", check_packages),
          ("3. PostgreSQL", check_postgres), ("4. Odoo + module OCA", check_odoo),
          ("5. Neo4j + APOC", check_neo4j), ("6. Ollama bge-m3", check_ollama),
          ("7. Gemini API", check_gemini)]

if __name__ == "__main__":
    has_fail = False
    for name, fn in CHECKS:
        try:
            status, msg = fn()
        except Exception as e:
            status, msg = FAIL, f"{type(e).__name__}: {e}"
        has_fail |= status == FAIL
        print(f"[{status}] {name:<22} {msg}")
    print("\nResult:", "ERRORS, see the FAIL lines" if has_fail else "Environment ready")
    sys.exit(1 if has_fail else 0)
