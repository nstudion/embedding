//! Password lookup for PostgreSQL connection URLs, following libpq's rules, so a URL
//! like `postgres://localhost/egm` works without a password in it.
//!
//! Order (first hit wins), used only when the URL has no password:
//! 1. `PGPASSWORD` environment variable
//! 2. the password file: `PGPASSFILE`, else `~/.pgpass`
//!
//! Password file lines are `hostname:port:database:username:password`. Any of the first
//! four fields may be `*`; `\:` and `\\` escape a colon or backslash; lines starting
//! with `#` are comments. As in libpq, on Unix the file is ignored when group or others
//! can read it (it must be `chmod 600`), and a Unix-socket connection matches `localhost`.

use anyhow::{Context, Result};
use postgres::config::Host;
use postgres::Config;
use std::path::{Path, PathBuf};

const DEFAULT_PORT: u16 = 5432;

/// Who we are connecting as, in the form the password file is matched against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnTarget {
    pub host: String,
    pub port: u16,
    pub database: String,
    pub user: String,
}

/// Parse a connection URL and fill in its password from `PGPASSWORD` or the password file
/// if it has none.
pub fn config_with_password(url: &str) -> Result<Config> {
    let mut config: Config = url.parse().context("Invalid PostgreSQL connection URL")?;
    if config.get_password().is_some() {
        return Ok(config);
    }
    if let Some(pw) = std::env::var_os("PGPASSWORD").filter(|p| !p.is_empty()) {
        config.password(pw.to_string_lossy().as_bytes());
        return Ok(config);
    }
    if let Some(file) = password_file_path() {
        let target = conn_target(&config);
        if let Some(pw) = read_password_file(&file, &target)? {
            config.password(pw.as_bytes());
        }
    }
    Ok(config)
}

/// The values libpq would match against the password file for this config.
pub fn conn_target(config: &Config) -> ConnTarget {
    let host = match config.get_hosts().first() {
        Some(Host::Tcp(h)) => h.clone(),
        // libpq matches socket connections (and no host at all) as "localhost".
        Some(Host::Unix(_)) | None => "localhost".to_string(),
    };
    let port = config.get_ports().first().copied().unwrap_or(DEFAULT_PORT);
    let user = config
        .get_user()
        .map(str::to_string)
        .or_else(|| std::env::var("USER").ok())
        .or_else(|| std::env::var("USERNAME").ok())
        .unwrap_or_default();
    // The server defaults the database to the user name.
    let database = config.get_dbname().map(str::to_string).unwrap_or_else(|| user.clone());
    ConnTarget { host, port, database, user }
}

fn password_file_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PGPASSFILE").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    std::env::var_os("HOME").map(|home| Path::new(&home).join(".pgpass"))
}

/// Look `target` up in the password file at `path`. A missing file, or one with loose
/// permissions (warned on stderr), yields `None`.
pub fn read_password_file(path: &Path, target: &ConnTarget) -> Result<Option<String>> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("Cannot read {}", path.display())),
    };
    if !meta.is_file() {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            eprintln!(
                "warning: password file {} has group or world access; ignoring it (run: chmod 600 {})",
                path.display(),
                path.display()
            );
            return Ok(None);
        }
    }
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Cannot read {}", path.display()))?;
    Ok(lookup(&content, target))
}

/// Find the password for `target` in password-file `content` (first matching line wins).
pub fn lookup(content: &str, target: &ConnTarget) -> Option<String> {
    let port = target.port.to_string();
    content
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(split_line)
        .find(|f| {
            matches(&f[0], &target.host)
                && matches(&f[1], &port)
                && matches(&f[2], &target.database)
                && matches(&f[3], &target.user)
        })
        .map(|mut f| f.swap_remove(4))
}

fn matches(pattern: &str, value: &str) -> bool {
    pattern == "*" || pattern == value
}

/// Split one line into its five fields, unescaping `\:` and `\\`. Lines with fewer than
/// five fields are skipped; colons inside the password field are kept, as in libpq.
fn split_line(line: &str) -> Option<Vec<String>> {
    let mut fields = Vec::with_capacity(5);
    let mut current = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            ':' if fields.len() < 4 => fields.push(std::mem::take(&mut current)),
            _ => current.push(c),
        }
    }
    if fields.len() < 4 {
        return None;
    }
    fields.push(current);
    Some(fields)
}
