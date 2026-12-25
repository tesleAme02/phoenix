//! The keys of the server's clients: the file that keeps them, and the command that makes them.
mod common;
use common::*;
use phoenix::key::Keys;
use std::fs;
use std::io::{BufRead, BufReader, Lines, Read, Write};
use std::net::TcpStream;
use std::process::{Child, ChildStderr, Command, Stdio};

#[test]
fn a_key_is_known_until_it_is_revoked() {
    let home = empty("key-life");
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
    let home = empty("key-refused");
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
    let home = empty("key-mode");
    let dir = home.0.join(".phoenix");
    let keys = Keys::at(dir.join("keys"));
    let mode = |path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    keys.make("phone").unwrap();
    assert_eq!((mode(dir.clone()), mode(dir.join("keys"))), (0o700, 0o600));
    keys.revoke("phone").unwrap();
    assert_eq!(mode(dir.join("keys")), 0o600);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
}

/// The program, for a user whose home is `home`.
fn phoenix(home: &Edited, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_phoenix"));
    c.args(args).env("HOME", &home.0).env("USERPROFILE", &home.0).env_remove("PHOENIX_API_KEY");
    c
}

#[test]
fn the_command_makes_lists_and_revokes() {
    let home = empty("key-command");
    let run = |args: &[&str]| {
        let o = phoenix(&home, args).output().unwrap();
        (o.status.success(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
    };
    let (good, out, said) = run(&["key", "list"]);
    assert!(good && out.is_empty() && said.contains("phoenix key new"), "{said}");

    let (good, key, said) = run(&["key", "new", "phone"]);
    assert!(good && said.contains("not shown again"), "{said}");
    // alone in the output, to be piped somewhere
    assert!(key.starts_with("sk-phoenix-") && key.ends_with('\n') && key.lines().count() == 1, "{key}");
    let (good, out, said) = run(&["key", "new", "phone"]);
    assert!(!good && out.is_empty() && said.contains("already"), "{said}");
    run(&["key", "new", "tablet"]);
    let (_, list, _) = run(&["key", "list"]);
    assert_eq!(list, "phone   less than a day ago\ntablet  less than a day ago\n");

    let (good, _, said) = run(&["key", "revoke", "phone"]);
    assert!(good && !said.contains("nobody"), "{said}");
    assert!(!run(&["key", "revoke", "phone"]).0);
    let (good, _, said) = run(&["key", "revoke", "tablet"]);
    assert!(good && said.contains("nobody"), "{said}");

    for wrong in [&["key"][..], &["key", "new"], &["key", "new", "a", "b"], &["key", "burn", "phone"], &["key", "list", "phone"]] {
        let (good, out, said) = run(wrong);
        assert!(!good && out.is_empty() && said.contains("phoenix key new"), "{wrong:?}: {said}");
    }
}

/// `phoenix serve` on the fixture, ended when dropped.
struct Server {
    child: Child,
    at: String,
    /// What it said until it served.
    said: String,
    /// Open while it runs: it cannot go on without its stderr.
    _more: Lines<BufReader<ChildStderr>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn serve(home: &Edited) -> Command {
    phoenix(home, &["serve", fixture().to_str().unwrap(), "--port", "0", "--ram", "1"])
}

impl Server {
    fn start(home: &Edited) -> Server {
        let mut child = serve(home).stderr(Stdio::piped()).spawn().unwrap();
        let mut more = BufReader::new(child.stderr.take().unwrap()).lines();
        let mut said = String::new();
        let at = loop {
            let line = more.next().expect("it ended").unwrap();
            if let Some((_, at)) = line.split_once("served at http://") {
                break at.strip_suffix("/v1").unwrap().to_string();
            }
            said += &(line + "\n");
        };
        Server { child, at, said, _more: more }
    }
    fn models(&self, headers: &str) -> String {
        let mut s = TcpStream::connect(&self.at).unwrap();
        s.write_all(format!("GET /v1/models HTTP/1.1\r\nHost: {}\r\n{headers}\r\n", self.at).as_bytes()).unwrap();
        let mut answer = String::new();
        s.read_to_string(&mut answer).unwrap();
        answer[9..12].to_string()
    }
}

#[test]
fn from_the_command_to_the_server() {
    let home = empty("key-serve");
    let run = |args: &[&str]| String::from_utf8(phoenix(&home, args).output().unwrap().stdout).unwrap().trim_end().to_string();
    let tunnel = "X-Forwarded-For: 203.0.113.9\r\n";

    let server = Server::start(&home);
    assert_eq!([server.models(""), server.models(tunnel)], ["200", "403"]);
    let key = run(&["key", "new", "phone"]);
    let with = format!("Authorization: Bearer {key}\r\n{tunnel}");
    assert_eq!([server.models(""), server.models(&with)], ["401", "200"]);
    run(&["key", "revoke", "phone"]);
    assert_eq!([server.models(""), server.models(&with)], ["401", "401"]);
    drop(server);

    // who starts it sees whether it asks for keys
    assert!(Server::start(&home).said.contains("nobody can use the server"));
    run(&["key", "new", "tablet"]);
    let said = Server::start(&home).said.clone();
    assert!(said.contains("asks for a key: 1 "), "{said}");

    // and that they cannot be read
    fs::write(home.0.join(".phoenix").join("keys"), "phone\n").unwrap();
    let o = serve(&home).output().unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("line 1 is damaged"));
}
