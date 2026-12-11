-- A disposable database for tests/test_provenance_backends.py's Postgres contract
-- test, which empties the `runs` table. Kept separate so it can never wipe dev data.
CREATE DATABASE holoagent_test;
