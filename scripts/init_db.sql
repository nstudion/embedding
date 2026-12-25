-- Initialize PostgreSQL database, least-privilege role, and required extensions
-- for embedding-gemma-2 (pgvector backend).
--
-- Usage (run as a PostgreSQL superuser):
--   sudo -u postgres psql -v egm_password='CHANGE_ME_STRONG_PASSWORD' < scripts/init_db.sql
--   # Or over TCP / when your OS user is a PostgreSQL superuser:
--   psql -h 127.0.0.1 -U postgres -v egm_password='CHANGE_ME_STRONG_PASSWORD' -f scripts/init_db.sql
--
-- Optional overrides:
--   -v egm_db=egm -v egm_user=egm_app
--
-- Note: Password is passed via psql variable and never hardcoded in this script.
-- Security: Passing -v egm_password=... on the CLI may be recorded in shell history or
-- visible in `ps`. For production hosts, prefix the command with a space (with
-- HISTCONTROL=ignorespace) or rotate the password interactively via `\password egm_app`.

\set ON_ERROR_STOP on

\if :{?egm_db}
\else
  \set egm_db 'egm'
\endif

\if :{?egm_user}
\else
  \set egm_user 'egm_app'
\endif

\if :{?egm_password}
\else
  \echo ERROR: missing required variable egm_password.
  \echo Usage: sudo -u postgres psql -v egm_password=YOUR_PASSWORD < scripts/init_db.sql
  DO $$ BEGIN RAISE EXCEPTION 'missing required variable egm_password'; END $$;
\endif

-- An empty password would make ALTER ROLE below clear the existing one (e.g. an unset shell variable).
SELECT :'egm_password' = '' AS egm_password_empty
\gset
\if :egm_password_empty
  \echo ERROR: egm_password must not be empty.
  DO $$ BEGIN RAISE EXCEPTION 'egm_password must not be empty'; END $$;
\endif

-- 1. Create least-privilege login role (idempotent) and sync password on re-run
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'egm_user', :'egm_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'egm_user')
\gexec

SELECT format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :'egm_user', :'egm_password')
\gexec

-- 2. Create UTF8 database owned by the role (idempotent)
SELECT format('CREATE DATABASE %I OWNER %I ENCODING ''UTF8''', :'egm_db', :'egm_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'egm_db')
\gexec

-- 3. Switch to target database and enable required extensions
\connect :egm_db

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 4. Grant schema privileges (required on PostgreSQL 15+)
SELECT format('GRANT USAGE, CREATE ON SCHEMA public TO %I', :'egm_user')
\gexec

-- 5. Verify installed extensions
\dx
