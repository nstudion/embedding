//! PostgreSQL 連線密碼解析器（完全遵循 PostgreSQL `libpq` 規範）。
//!
//! 讓連線字串只需寫 `postgres://localhost/egm`，不必把明文密碼寫進 CLI 參數或設定檔。
//!
//! ## 解析優先序（只在 URL 本身不含密碼時啟用）
//! 1. `PGPASSWORD` 環境變數
//! 2. 密碼檔：`PGPASSFILE` 指定路徑，否則 `~/.pgpass`
//!
//! ## `~/.pgpass` 格式與安全規則
//! - 每行格式為 `hostname:port:database:username:password`（前四欄支援 `*` 萬用字元）。
//! - `\:` 與 `\\` 分別跳脫冒號與反斜線；`#` 開頭為註解行。
//! - Unix 權限必須是 `chmod 600`（若群組或其他人可讀則直接忽略並印警告）。
//! - Unix socket 連線（或未指定主機）會比對 `localhost`。

use anyhow::{Context, Result};
use postgres::Config;
use postgres::config::Host;
use std::path::{Path, PathBuf};

const DEFAULT_PORT: u16 = 5432;

/// 用於比對 `.pgpass` 前四欄的連線目標四元組。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnTarget {
    pub host: String,
    pub port: u16,
    pub database: String,
    pub user: String,
}

/// 解析連線 URL，若不含密碼則依 `PGPASSWORD` → `PGPASSFILE` → `~/.pgpass` 補上密碼。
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

/// 抽出 `libpq` 用於比對密碼檔的主機、埠號、資料庫與使用者名稱。
pub fn conn_target(config: &Config) -> ConnTarget {
    let host = match config.get_hosts().first() {
        Some(Host::Tcp(h)) => h.clone(),
        // libpq 規定 Unix socket 連線（或未指定 host）一律視為 "localhost"。
        Some(Host::Unix(_)) | None => "localhost".to_string(),
    };
    let port = config.get_ports().first().copied().unwrap_or(DEFAULT_PORT);
    let user = config
        .get_user()
        .map(str::to_string)
        .or_else(|| std::env::var("USER").ok())
        .or_else(|| std::env::var("USERNAME").ok())
        .unwrap_or_default();
    // PostgreSQL 預設資料庫名稱與使用者名稱相同。
    let database = config
        .get_dbname()
        .map(str::to_string)
        .unwrap_or_else(|| user.clone());
    ConnTarget {
        host,
        port,
        database,
        user,
    }
}

fn password_file_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PGPASSFILE").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    std::env::var_os("HOME").map(|home| Path::new(&home).join(".pgpass"))
}

/// 讀取密碼檔並尋找符合 `target` 的密碼（檔案不存在或權限過於寬鬆時回傳 `None`）。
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
    let content =
        std::fs::read_to_string(path).with_context(|| format!("Cannot read {}", path.display()))?;
    Ok(lookup(&content, target))
}

/// 在密碼檔文字內容中由上往下尋找第一筆符合 `target` 的密碼（first-match wins）。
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

/// 拆解單行密碼紀錄為 5 個欄位並反跳脫 `\:` 與 `\\`（密碼欄內的未跳脫冒號會原樣保留）。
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
