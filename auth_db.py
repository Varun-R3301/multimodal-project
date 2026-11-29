import sqlite3, hashlib, secrets, os
os.makedirs("data/history", exist_ok=True)

def db():
    c = sqlite3.connect("data/app.db"); c.row_factory = sqlite3.Row; return c

with db() as c:
    c.execute("create table if not exists users(username text primary key, name text, salt text, hash text)")
    c.execute("""create table if not exists scans(id integer primary key autoincrement, doctor text, patient_ref text,
                 filename text, model text, created text, status text, result text)""")

def _h(pw, salt): return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()

def add_user(username, name, pw):
    salt = secrets.token_hex(16)
    with db() as c:
        c.execute("insert or replace into users values(?,?,?,?)", (username, name, salt, _h(pw, salt)))

def check(username, pw):
    with db() as c:
        r = c.execute("select * from users where username=?", (username,)).fetchone()
    return r if r and secrets.compare_digest(_h(pw, r["salt"]), r["hash"]) else None