//! Minimal Rust client for `aiva-memoryd` IPC v1.
//!
//! This is an interoperability example only. All memory semantics live in the
//! Python service; this program frames JSON-RPC requests, presents a
//! broker-issued capability token, and reads typed responses.
//!
//! Usage: AIVA_MEMORY_TOKEN=... aiva-memory-client-example /run/aiva-memory/memory.sock

use std::collections::BTreeMap;
use std::env;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_FRAME: u32 = 1 << 20;

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(map) => map.get(key),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(value) => Some(value),
            _ => None,
        }
    }
    fn as_array(&self) -> &[Json] {
        match self {
            Json::Array(items) => items,
            _ => &[],
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn parse(text: &'a str) -> Result<Json, String> {
        let mut parser = Parser { bytes: text.as_bytes(), pos: 0 };
        let value = parser.value()?;
        parser.ws();
        if parser.pos != parser.bytes.len() {
            return Err("trailing characters".into());
        }
        Ok(value)
    }
    fn ws(&mut self) {
        while self.pos < self.bytes.len() && (self.bytes[self.pos] as char).is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.ws();
        if self.bytes.get(self.pos) == Some(&byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at {}", byte as char, self.pos))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.bytes.get(self.pos) {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(_) => self.number(),
            None => Err("unexpected end".into()),
        }
    }
    fn literal(&mut self, word: &str, value: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(value)
        } else {
            Err("invalid literal".into())
        }
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() && b"+-0123456789.eE".contains(&self.bytes[self.pos]) {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        text.parse::<f64>().map(Json::Number).map_err(|e| e.to_string())
    }
    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let byte = *self.bytes.get(self.pos).ok_or("unterminated string")?;
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escape = *self.bytes.get(self.pos).ok_or("bad escape")?;
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|e| e.to_string())?;
                            let mut code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                            self.pos += 4;
                            if (0xD800..0xDC00).contains(&code) && self.bytes[self.pos..].starts_with(b"\\u") {
                                let low = std::str::from_utf8(&self.bytes[self.pos + 2..self.pos + 6]).map_err(|e| e.to_string())?;
                                let low = u32::from_str_radix(low, 16).map_err(|e| e.to_string())?;
                                self.pos += 6;
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            }
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        _ => return Err("unknown escape".into()),
                    }
                }
                _ => {
                    // Re-decode multi-byte UTF-8 sequences.
                    let start = self.pos - 1;
                    let width = if byte < 0x80 { 1 } else if byte >= 0xF0 { 4 } else if byte >= 0xE0 { 3 } else { 2 };
                    let chunk = std::str::from_utf8(&self.bytes[start..start + width]).map_err(|e| e.to_string())?;
                    out.push_str(chunk);
                    self.pos = start + width;
                }
            }
        }
    }
    fn array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err("bad array".into()),
            }
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.expect(b':')?;
            let value = self.value()?;
            map.insert(key, value);
            self.ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Object(map));
                }
                _ => return Err("bad object".into()),
            }
        }
    }
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Client {
    stream: UnixStream,
    next_id: u64,
}

impl Client {
    fn call(&mut self, method: &str, params_json: &str) -> Result<Json, String> {
        self.next_id += 1;
        let request = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":{},\"params\":{}}}",
            self.next_id,
            quote(method),
            params_json
        );
        let body = request.as_bytes();
        self.stream.write_all(&(body.len() as u32).to_be_bytes()).map_err(|e| e.to_string())?;
        self.stream.write_all(body).map_err(|e| e.to_string())?;
        let mut header = [0u8; 4];
        self.stream.read_exact(&mut header).map_err(|e| e.to_string())?;
        let length = u32::from_be_bytes(header);
        if length > MAX_FRAME {
            return Err("response frame too large".into());
        }
        let mut buffer = vec![0u8; length as usize];
        self.stream.read_exact(&mut buffer).map_err(|e| e.to_string())?;
        let text = String::from_utf8(buffer).map_err(|e| e.to_string())?;
        let response = Parser::parse(&text)?;
        if let Some(error) = response.get("error") {
            let code = error.get("data").and_then(|d| d.get("error_code")).and_then(Json::as_str).unwrap_or("error");
            return Err(format!("{}: {}", code, error.get("message").and_then(Json::as_str).unwrap_or("")));
        }
        response.get("result").cloned().ok_or_else(|| "missing result".to_string())
    }
}

fn now_rfc3339() -> String {
    // Seconds precision is enough for the example; the service requires an offset.
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let days = seconds.div_euclid(86_400);
    let secs = seconds.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, secs / 3600, (secs % 3600) / 60, secs % 60)
}

fn run() -> Result<(), String> {
    let socket = env::args().nth(1).ok_or("usage: aiva-memory-client-example <socket>")?;
    let token = env::var("AIVA_MEMORY_TOKEN").map_err(|_| "AIVA_MEMORY_TOKEN is not set")?;
    let stream = UnixStream::connect(&socket).map_err(|e| format!("connect {}: {}", socket, e))?;
    let mut client = Client { stream, next_id: 0 };

    let hello = client.call("session.hello", &format!("{{\"api_version\":1,\"capability\":{}}}", quote(&token)))?;
    println!("session owner={}", hello.get("owner").and_then(Json::as_str).unwrap_or("?"));

    let capture = client.call(
        "capture",
        &format!(
            "{{\"events\":[{{\"source_event_id\":{},\"source_class\":\"owner_message\",\"content\":{},\"occurred_at\":{}}}],\"await_materialized_ms\":5000}}",
            quote("rust-example-1"),
            quote("I prefer concise commit messages. Never force-push to main."),
            quote(&now_rfc3339())
        ),
    )?;
    let data = capture.get("data").ok_or("capture returned no data")?;
    println!(
        "capture outcome={} memory_state={}",
        capture.get("outcome").and_then(Json::as_str).unwrap_or("?"),
        data.get("memory_state").and_then(Json::as_str).unwrap_or("?")
    );

    let recall = client.call("recall", "{\"query\":\"commit message style\"}")?;
    let items = recall.get("data").and_then(|d| d.get("items")).map(Json::as_array).unwrap_or(&[]);
    println!("recall outcome={} items={}", recall.get("outcome").and_then(Json::as_str).unwrap_or("?"), items.len());
    for item in items {
        if let Some(summary) = item.get("summary").and_then(Json::as_str) {
            println!("recall summary={}", summary);
        }
    }

    let context = client.call("context.build", "{\"focus\":\"git workflow\",\"max_tokens\":600}")?;
    let required = context.get("data").and_then(|d| d.get("required")).map(Json::as_array).unwrap_or(&[]);
    println!(
        "context outcome={} required={} revision={}",
        context.get("outcome").and_then(Json::as_str).unwrap_or("?"),
        required.len(),
        match context.get("revision") {
            Some(Json::Number(n)) => *n as i64,
            _ => -1,
        }
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {}", message);
            ExitCode::FAILURE
        }
    }
}
