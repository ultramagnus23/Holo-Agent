"""Operator CLI:  python -m holoagent.auth <command>

  create-user EMAIL     create a user; prints their API token ONCE
  list-users            list users (never shows tokens -- they aren't stored)
  deactivate EMAIL      stop this user's token working (their runs are kept)
  rotate-token EMAIL    issue a fresh token; the old one stops working

Database: --db, else $HOLOAGENT_DB, else ./holoagent_runs.sqlite3.
"""

import argparse
import os
import sys

from holoagent.auth.users import UserStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m holoagent.auth")
    parser.add_argument("--db", default=os.environ.get("HOLOAGENT_DB", "holoagent_runs.sqlite3"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("create-user", "deactivate", "rotate-token"):
        sub.add_parser(name).add_argument("email")
    sub.add_parser("list-users")
    args = parser.parse_args(argv)

    users = UserStore(args.db)
    try:
        if args.command == "create-user":
            try:
                user, token = users.create_user(args.email)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            print(f"created {user.email} (user_id {user.user_id})", file=sys.stderr)
            print("API token (shown once, not stored, cannot be recovered):", file=sys.stderr)
            print(token)
        elif args.command == "list-users":
            for u in users.list_users():
                print(f"{u.email}\t{u.user_id}\t{'active' if u.active else 'DEACTIVATED'}\t{u.created_at}")
        elif args.command == "deactivate":
            if not users.deactivate(args.email):
                print("error: no such user", file=sys.stderr)
                return 1
            print(f"deactivated {args.email}", file=sys.stderr)
        elif args.command == "rotate-token":
            token = users.rotate_token(args.email)
            if token is None:
                print("error: no such user", file=sys.stderr)
                return 1
            print("new API token (shown once; the old one no longer works):", file=sys.stderr)
            print(token)
    finally:
        users.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
