//! The keys of the server's clients: the file that keeps them, and the command that makes them.
mod common;
use common::*;
use phoenix::key::Keys;
use std::fs;

/// An empty directory for a user's own, removed when dropped.
fn home(name: &str) -> Edited {
    let dir = std::env::temp_dir().join(format!("phoenix-{}-{name}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    Edited(dir)
}

#[test]
fn a_key_is_known_until_it_is_revoked() {
    let home = home("key-life");
    let file = home.0.join(".phoenix").join("keys");
    let keys = Keys::at(file.clone());
    assert!(keys.list().unwrap().is_none());

    let (phone, tablet) = (keys.make("teléfono").unwrap(), keys.make("tablet").unwrap());
    let random = phone.strip_prefix("sk-phoenix-").unwrap();
    assert!(random.len() == 64 && random.bytes().all(|b| b.is_ascii_hexdigit()) && phone != tablet);
    let whose = |key: &str| keys.list().unwrap().unwrap().into_iter().filter(|k| k.is(key)).map(|k| k.name).collect::<Vec<_>>();
    assert_eq!((whose(&phone), whose(&tablet)), (vec!["teléfono".into()], vec!["tablet".into()]));
    for other in ["", "sk-phoenix-", &phone[..74], &phone.to_uppercase(), &format!("{phone}0"), "teléfono"] {
        assert!(whose(other).is_empty(), "{other}");
    }
    // who reads the file cannot use what it keeps
    let kept = fs::read_to_string(&file).unwrap();
    assert!(!kept.contains(random) && kept.split([' ', '\n']).all(|word| whose(word).is_empty()));

    assert_eq!(keys.revoke("teléfono").unwrap(), 1);
    assert!(whose(&phone).is_empty() && whose(&tablet) == ["tablet"]);
    // none left is not the same as none ever made
    assert_eq!(keys.revoke("tablet").unwrap(), 0);
    assert!(keys.list().unwrap().unwrap().is_empty());
}

#[test]
fn what_is_refused_changes_nothing() {
    let home = home("key-refused");
    let file = home.0.join("keys");
    let keys = Keys::at(file.clone());
    keys.make("phone").unwrap();
    let good = fs::read_to_string(&file).unwrap();
    for name in ["", "two words", "a\ttab", "a\nline", &"x".repeat(65), "phone"] {
        assert!(keys.make(name).is_err(), "{name:?}");
    }
    assert!(keys.revoke("tablet").is_err());
    assert_eq!(fs::read_to_string(&file).unwrap(), good);

    let hash = "0".repeat(64);
    for line in ["tablet", "tablet 17", "tablet 17 abc", &format!("tablet x {hash}"), &format!("tablet 17 {hash} more"), "", "\0"] {
        let damaged = format!("{good}{line}\n");
        fs::write(&file, &damaged).unwrap();
        let why = keys.list().err().unwrap().to_string();
        assert!(why.contains("line 2") && why.contains(file.to_str().unwrap()), "{line:?}: {why}");
        assert!(keys.make("other").is_err() && keys.revoke("phone").is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), damaged);
    }
}

#[cfg(unix)]
#[test]
fn only_the_user_reads_the_file() {
    use std::os::unix::fs::PermissionsExt;
    let home = home("key-mode");
    let dir = home.0.join(".phoenix");
    let keys = Keys::at(dir.join("keys"));
    let mode = |path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    keys.make("phone").unwrap();
    assert_eq!((mode(dir.clone()), mode(dir.join("keys"))), (0o700, 0o600));
    keys.revoke("phone").unwrap();
    assert_eq!(mode(dir.join("keys")), 0o600);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
}
