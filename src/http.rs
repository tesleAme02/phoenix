//! As much of HTTP/1.1 as a local server needs: a request and its answer a connection.

use serde_json::Value as Json;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

const MAX_HEAD: usize = 64 << 10;
const MAX_BODY: usize = 16 << 20;
/// To send the whole request, and to take each piece of the answer.
const PATIENCE: Duration = Duration::from_secs(30);

/// What the client is told of a request that fails.
#[derive(Debug)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub param: Option<String>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>) -> ApiError {
        ApiError { status, message: message.into(), param: None, code: None }
    }
    pub fn param(mut self, param: impl Into<String>) -> ApiError {
        self.param = Some(param.into());
        self
    }
    pub fn code(mut self, code: &'static str) -> ApiError {
        self.code = Some(code);
        self
    }
}

pub struct Http {
    stream: TcpStream,
    pub method: String,
    pub path: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Sent with every answer, after its own.
    pub extra: String,
    /// The status line is out: an error can no longer be one.
    pub started: bool,
    pub last_write: Instant,
}

/// What went wrong before there was a request to answer.
pub enum Refused {
    /// Nobody to tell.
    Gone,
    Because(Box<Http>, ApiError),
}

impl From<io::Error> for Refused {
    fn from(_: io::Error) -> Self {
        Refused::Gone
    }
}

fn read_some(stream: &mut TcpStream, into: &mut Vec<u8>, most: usize, deadline: Instant) -> io::Result<()> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(ErrorKind::TimedOut.into());
    }
    stream.set_read_timeout(Some(left))?;
    let mut buf = [0; 16 << 10];
    let n = loop {
        match stream.read(&mut buf[..most.min(16 << 10)]) {
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            r => break r?,
        }
    };
    if n == 0 {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    into.extend(&buf[..n]);
    Ok(())
}

impl Http {
    /// `admit` judges it by its headers. Of what it refuses nothing more is read: the rest would be
    /// memory that anybody can make the server use.
    pub fn read(mut stream: TcpStream, admit: impl FnOnce(&mut Http) -> Result<(), ApiError>) -> Result<Http, Refused> {
        let deadline = Instant::now() + PATIENCE;
        stream.set_write_timeout(Some(PATIENCE))?;
        let _ = stream.set_nodelay(true);
        let mut head = Vec::new();
        let end = loop {
            if let Some(i) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                break i + 4;
            }
            if head.len() > MAX_HEAD {
                return Err(Refused::Because(Box::new(Http::blank(stream)), ApiError::new(431, "The request's headers are too long.")));
            }
            read_some(&mut stream, &mut head, usize::MAX, deadline)?;
        };
        let mut body = head.split_off(end);
        let mut http = Http::blank(stream);
        macro_rules! refuse {
            ($status:expr, $message:expr) => {
                return Err(Refused::Because(Box::new(http), ApiError::new($status, $message)))
            };
        }
        let mut fields = [httparse::EMPTY_HEADER; 100];
        let mut parsed = httparse::Request::new(&mut fields);
        if !matches!(parsed.parse(&head), Ok(httparse::Status::Complete(_))) {
            refuse!(400, "The request is not HTTP/1.1.");
        }
        http.method = parsed.method.unwrap_or_default().into();
        http.path = parsed.path.unwrap_or_default().split('?').next().unwrap_or_default().into();
        http.headers =
            parsed.headers.iter().map(|h| (h.name.to_ascii_lowercase(), String::from_utf8_lossy(h.value).trim().to_string())).collect();
        if let Err(e) = admit(&mut http) {
            return Err(Refused::Because(Box::new(http), e));
        }
        // two readings of where a request ends are how one is hidden in another
        if http.header("transfer-encoding").is_some() {
            refuse!(400, "Transfer-Encoding is not supported: send a Content-Length.");
        }
        let mut lengths = http.headers.iter().filter(|h| h.0 == "content-length").map(|h| h.1.clone());
        let length = match (lengths.next(), lengths.next()) {
            (None, _) => 0,
            (Some(l), None) if l.bytes().all(|b| b.is_ascii_digit()) && !l.is_empty() => l.parse().unwrap_or(usize::MAX),
            _ => refuse!(400, "Invalid Content-Length."),
        };
        drop(lengths);
        if length > MAX_BODY {
            refuse!(413, format!("The request's body is over {} MiB.", MAX_BODY >> 20));
        }
        if http.method != "POST" {
            return Ok(http);
        }
        if http.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) && body.len() < length {
            http.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        while body.len() < length {
            let left = length - body.len();
            read_some(&mut http.stream, &mut body, left, deadline)?;
        }
        body.truncate(length);
        http.body = body;
        Ok(http)
    }

    fn blank(stream: TcpStream) -> Http {
        let (method, path, extra) = Default::default();
        Http { stream, method, path, headers: Vec::new(), body: Vec::new(), extra, started: false, last_write: Instant::now() }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|h| h.0 == name).map(|h| h.1.as_str())
    }

    pub fn json(&mut self, status: u16, body: &Json) -> io::Result<()> {
        self.head(status, "application/json", Some(body.to_string().as_bytes()))
    }

    /// The status and the headers, and the body if it is all there is.
    pub fn head(&mut self, status: u16, kind: &str, body: Option<&[u8]>) -> io::Result<()> {
        let reason = match status {
            200 => "OK",
            204 => "No Content",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            413 => "Content Too Large",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            503 => "Service Unavailable",
            _ => "Internal Server Error",
        };
        let length =
            body.map_or("Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n".into(), |b| format!("Content-Length: {}\r\n", b.len()));
        let mut out =
            format!("HTTP/1.1 {status} {reason}\r\nContent-Type: {kind}\r\n{length}Connection: close\r\n{}\r\n", self.extra).into_bytes();
        out.extend(body.unwrap_or_default());
        self.started = true;
        self.send(&out)
    }

    pub fn send(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.last_write = Instant::now();
        self.stream.write_all(bytes)
    }

    /// Whether the client has hung up.
    pub fn gone(&self) -> bool {
        if self.stream.set_nonblocking(true).is_err() {
            return true;
        }
        let r = self.stream.peek(&mut [0]);
        let _ = self.stream.set_nonblocking(false);
        match r {
            Ok(n) => n == 0,
            Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
        }
    }

    /// Closes. What the client was still sending is read first, for a moment: closed over it, the
    /// connection is reset and the answer lost.
    pub fn close(mut self) {
        let deadline = Instant::now() + Duration::from_secs(2);
        if self.stream.shutdown(Shutdown::Write).is_ok() {
            let (mut sink, mut left) = (Vec::new(), MAX_BODY);
            while left > 0 && read_some(&mut self.stream, &mut sink, left, deadline).is_ok() {
                left -= sink.len();
                sink.clear();
            }
        }
    }
}
