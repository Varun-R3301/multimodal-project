import json, os, getpass, secrets, hashlib
p = "outputs/users.json"; u = json.load(open(p)) if os.path.exists(p) else {}
name = input("Username: "); full = input("Display name (e.g. Dr. Rao): "); pw = getpass.getpass("Password: ")
salt = secrets.token_hex(16)
u[name] = {"name": full, "salt": salt,
           "hash": hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()}
json.dump(u, open(p, "w"), indent=1); print("saved")