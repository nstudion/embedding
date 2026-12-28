//! `.pgpass` parsing and matching (libpq rules).
#![cfg(feature = "pgvector")]

use embedding_gemma_2::pgpass::{ConnTarget, conn_target, lookup, read_password_file};
use std::fs;

fn target(host: &str, port: u16, db: &str, user: &str) -> ConnTarget {
    ConnTarget {
        host: host.into(),
        port,
        database: db.into(),
        user: user.into(),
    }
}

#[test]
fn test_lookup_first_match_and_wildcards() {
    let content = "\
# comment line
otherhost:5432:*:me:wrong
localhost:5432:egm:me:exact
*:*:*:me:fallback
";
    assert_eq!(
        lookup(content, &target("localhost", 5432, "egm", "me")).as_deref(),
        Some("exact")
    );
    assert_eq!(
        lookup(content, &target("localhost", 5432, "other", "me")).as_deref(),
        Some("fallback")
    );
    assert_eq!(
        lookup(content, &target("localhost", 5433, "egm", "me")).as_deref(),
        Some("fallback")
    );
    assert_eq!(
        lookup(content, &target("localhost", 5432, "egm", "you")),
        None
    );
}

#[test]
fn test_lookup_escapes_and_colons_in_password() {
    // \: and \\ are escapes in any field; unescaped colons in the password are kept.
    let content = "local\\:host:5432:*:me:pa\\:ss\\\\word\nh2:5432:*:me:a:b:c\n";
    assert_eq!(
        lookup(content, &target("local:host", 5432, "x", "me")).as_deref(),
        Some("pa:ss\\word")
    );
    assert_eq!(
        lookup(content, &target("h2", 5432, "x", "me")).as_deref(),
        Some("a:b:c")
    );
}

#[test]
fn test_lookup_skips_malformed_and_crlf() {
    let content = "too:few:fields\r\nlocalhost:5432:*:me:pw\r\n";
    assert_eq!(
        lookup(content, &target("localhost", 5432, "x", "me")).as_deref(),
        Some("pw")
    );
}

#[test]
fn test_conn_target_defaults() {
    let cfg: postgres::Config = "postgres://localhost/egm".parse().unwrap();
    let t = conn_target(&cfg);
    assert_eq!(
        (t.host.as_str(), t.port, t.database.as_str()),
        ("localhost", 5432, "egm")
    );
    // No user in the URL: falls back to the OS user, which containers may not set.
    let os_user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_default();
    assert_eq!(t.user, os_user);

    let cfg: postgres::Config = "postgres://bob@db.example:6000/notes".parse().unwrap();
    assert_eq!(
        conn_target(&cfg),
        target("db.example", 6000, "notes", "bob")
    );

    // Unix socket directory matches as localhost; database defaults to the user.
    let cfg: postgres::Config = "host=/tmp user=bob".parse().unwrap();
    assert_eq!(conn_target(&cfg), target("localhost", 5432, "bob", "bob"));
}

#[cfg(unix)]
#[test]
fn test_read_password_file_requires_private_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("pgpass");
    fs::write(&path, "*:*:*:me:secret\n").unwrap();
    let t = target("localhost", 5432, "egm", "me");

    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(read_password_file(&path, &t).unwrap(), None);

    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(
        read_password_file(&path, &t).unwrap().as_deref(),
        Some("secret")
    );

    assert_eq!(
        read_password_file(&tmp.path().join("missing"), &t).unwrap(),
        None
    );
}
