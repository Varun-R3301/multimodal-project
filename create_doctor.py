import getpass
from auth_db import add_user
u = input("Username: ").strip(); n = input("Full name (shown on reports): ").strip()
p = getpass.getpass("Password (min 8 chars): ")
if len(p) < 8: raise SystemExit("Password too short.")
add_user(u, n, p); print("Doctor account saved:", u)