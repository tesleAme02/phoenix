use phoenix::api;
use phoenix::draft::Draft;
use phoenix::engine::Engine;
use phoenix::gguf::Gguf;
use phoenix::key::Keys;
use phoenix::model::{Model, Options, SYSTEM};
use phoenix::sample::likeliest;
use phoenix::text::Text;
use phoenix::{Error, Result, serve, sys, terminal};
use std::io::{BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const USAGE: &str = "phoenix runs large mixture-of-experts models in little memory.

  phoenix import <model.gguf> [directory]   prepare a downloaded model
  phoenix import <folder> <directory>       the same, for Google's mobile Gemma 4
  phoenix chat <directory>                  talk with it
  phoenix serve <directory>                 an OpenAI- and Anthropic-compatible server
  phoenix key new <name>                    a key for who uses it; also: key list, key revoke <name>
  phoenix doctor [directory]                check this machine, and the model
  phoenix run <directory> --prompt <file>   continue a text and report the speed

  --ram GB         memory for the whole program (what is free, less what the system needs)
  --ctx N          tokens a conversation may have (4096; serve 8192)
  --threads N      (the fast cores, and the slow ones too to read a prompt)
  chat:   --system TEXT  --temp T (0.7)  --think on (for the models that can)
  serve:  --port N (8000)  --host ADDRESS (127.0.0.1)  --api-key KEY  --name MODEL
          --saved GB: disk for the conversations that wait (4, or a tenth of what is free)
          --allow-host NAME, --origin URL: who else may use it; both can be repeated
  run:    --tokens N (64)";

fn usage() -> Error {
    Error::Format(USAGE.into())
}

/// The options after a command, by name, and what is not one.
struct Args {
    plain: Vec<String>,
    named: Vec<(String, String)>,
}

impl Args {
    fn read(allowed: &[&str]) -> Result<Args> {
        let mut a = Args { plain: Vec::new(), named: Vec::new() };
        let mut args = std::env::args().skip(2);
        while let Some(arg) = args.next() {
            let Some(name) = arg.strip_prefix("--") else {
                a.plain.push(arg);
                continue;
            };
            if !allowed.contains(&name) && !["ram", "ctx", "context", "threads", "chunk"].contains(&name) {
                return Err(Error::Format(format!("there is no --{name} here\n\n{USAGE}")));
            }
            let value = args.next().ok_or_else(|| Error::Format(format!("--{name} needs a value")))?;
            a.named.push((name.into(), value));
        }
        Ok(a)
    }
    fn get(&self, name: &str) -> Option<&str> {
        self.named.iter().rev().find(|n| n.0 == name).map(|n| n.1.as_str())
    }
    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T> {
        self.get(name).map_or(Ok(default), |v| v.parse().map_err(|_| Error::Format(format!("--{name} {v}: not a number"))))
    }
    fn all(&self, name: &str) -> Vec<String> {
        self.named.iter().filter(|n| n.0 == name).map(|n| n.1.clone()).collect()
    }
    fn dir(&self) -> Result<&Path> {
        match &self.plain[..] {
            [dir] => Ok(Path::new(dir)),
            _ => Err(usage()),
        }
    }
    fn options(&self, context: usize) -> Result<Options> {
        let mut o = Options { context, ..Options::default() };
        if self.get("ram").is_some() {
            o.ram = (self.number("ram", 0.0f64)? * 1e9) as u64;
        }
        o.context = self.number("ctx", self.number("context", o.context)?)?;
        if self.get("threads").is_some() {
            o.threads = self.number("threads", o.threads)?;
            o.readers = o.threads;
        }
        o.chunk = self.number("chunk", o.chunk)?;
        Ok(o)
    }
}

fn main() {
    if let Some(why) = phoenix::sys::unfit() {
        eprintln!("phoenix: {why}");
        std::process::exit(1);
    }
    // colibri starts its engines with a cache size as their only argument
    let served = std::env::var("SERVE").is_ok_and(|v| v == "1");
    let command = std::env::args().nth(1).unwrap_or_default();
    let r = match command.as_str() {
        _ if served => run_server(),
        "import" => import(),
        "chat" => chat(),
        "serve" => serve_api(),
        "key" => key(),
        "doctor" => check(),
        "run" => run(),
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        "--version" | "-V" => {
            println!("phoenix {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => Err(usage()),
    };
    if let Err(e) = r {
        eprintln!("phoenix: {e}");
        std::process::exit(1);
    }
}

fn import() -> Result<()> {
    let args = Args::read(&[])?;
    let (source, dir) = match &args.plain[..] {
        [source] if Path::new(source).is_dir() => (Path::new(source), source.into()),
        [source] => (Path::new(source), Path::new(source).with_extension("")),
        [source, dir] => (Path::new(source), dir.into()),
        _ => return Err(usage()),
    };
    let mut shown = 0;
    phoenix::import::import(source, &dir, |done, all| {
        let percent = done * 100 / all.max(1);
        if percent > shown {
            shown = percent;
            eprint!("\r{percent} % of {:.1} GB", all as f64 / 1e9);
        }
    })?;
    eprintln!();
    println!("The model is ready. What it was made from is no longer needed. Talk with it:\n  phoenix chat {}", dir.display());
    Ok(())
}

fn open(args: &Args, context: usize) -> Result<(Engine, Option<phoenix::prompt::Template>)> {
    let (dir, mut o) = (args.dir()?, args.options(context)?);
    if args.get("ram").is_none() {
        // what is free now is a careful guess: the system can make room for what the model needs
        let gguf = Gguf::open(dir)?;
        let (least, most) = (Model::least(&gguf, o.context, o.chunk), phoenix::sys::physical_memory().saturating_sub(SYSTEM));
        let need = (least + Model::drafter_bytes(&gguf)).min(most);
        if need > o.ram && least <= most {
            eprintln!(
                "Only {:.2} GB of memory are free and the model needs {:.2}: close other programs if it is slow.",
                o.ram as f64 / 1e9,
                need as f64 / 1e9
            );
            o.ram = need;
        }
    }
    let (engine, template) = api::load(dir, &o)?;
    let experts = match engine.model.config().experts {
        0 => String::new(),
        _ => format!("{} experts a layer in {:.2} GB, ", engine.model.slots(), o.ram as f64 / 1e9),
    };
    eprintln!("{experts}{} tokens of context, {}{}", engine.model.context(), threads(&o), drafter(&engine.model));
    Ok((engine, template))
}

/// The threads that read prompts and those that write, if they are not the same.
fn threads(o: &Options) -> String {
    match o.readers == o.threads {
        true => format!("{} threads", o.threads),
        false => format!("{} threads to read and {} to write", o.readers, o.threads),
    }
}

/// What there is to say of the drafter beside a model, after the rest.
fn drafter(model: &Model) -> String {
    match model.drafter() {
        None => String::new(),
        Some(0) => ", a drafter that guesses ahead".into(),
        Some(lacks) => format!(", and no room for its drafter: {:.2} GB more (--ram)", (lacks as f64 / 1e7).ceil() / 100.0),
    }
}

fn chat() -> Result<()> {
    let args = Args::read(&["system", "temp", "think"])?;
    let temperature = args.number("temp", 0.7f32)?;
    if !(0.0..=2.0).contains(&temperature) {
        return Err(Error::Format("--temp goes from 0 to 2".into()));
    }
    let (mut engine, template) = open(&args, 4096)?;
    let template = template.ok_or_else(|| Error::Unsupported("this model has no chat template".into()))?;
    terminal::chat(&mut engine, &template, args.get("system"), temperature, args.get("think") == Some("on"))
}

fn serve_api() -> Result<()> {
    let args = Args::read(&["host", "port", "api-key", "name", "allow-host", "origin", "saved"])?;
    let (host, port) = (args.get("host").unwrap_or("127.0.0.1"), args.number("port", 8000u16)?);
    let key = args.get("api-key").map(str::to_string).or_else(|| std::env::var("PHOENIX_API_KEY").ok()).filter(|k| !k.is_empty());
    // before the model, which takes longer: a port in use should be said at once
    let listener = TcpListener::bind((host, port)).map_err(|e| std::io::Error::new(e.kind(), format!("{host}:{port}: {e}")))?;
    let keys = Keys::own();
    let made = keys.as_ref().map_or(Ok(None), Keys::list)?;
    let id = args.get("name").map_or_else(|| args.dir().map(api::model_id), |n| Ok(n.into()))?;
    let own = sys::own_dir().filter(|d| d.parent().is_some_and(Path::is_dir));
    let free = own.as_ref().and_then(|d| sys::free_space(d.parent()?)).unwrap_or(0);
    let saved = (args.number("saved", (free as f64 / 1e10).min(4.0))? * 1e9) as u64;
    let (mut engine, template) = open(&args, 8192)?;
    if let Some(dir) = own.filter(|_| saved > 0) {
        eprintln!("The conversations that wait are kept on disk, up to {:.1} GB (--saved GB)", saved as f64 / 1e9);
        engine.shelve(dir, saved);
    }
    let address = listener.local_addr()?;
    let mut hosts = args.all("allow-host");
    if !address.ip().is_loopback() {
        hosts.push(host.into());
    }
    match (&keys, made) {
        _ if key.is_some() => {}
        (Some(keys), Some(made)) if made.is_empty() => eprintln!("{}", keys.closed()),
        (_, Some(made)) => eprintln!("It asks for a key: {} can open it (phoenix key list).", made.len()),
        (_, None) if !address.ip().is_loopback() => {
            eprintln!("Anyone who reaches {address} can use this server. After phoenix key new NAME, only who has a key.");
        }
        _ => {}
    }
    eprintln!("The model {id} is served at http://{address}/v1");
    let settings = api::Settings { id, key, keys, hosts, origins: args.all("origin") };
    Arc::new(api::Server::new(engine, template, settings)).run(listener)
}

fn key() -> Result<()> {
    let args = Args::read(&[])?;
    let keys = Keys::own().ok_or_else(|| Error::Unsupported("this user has no home directory to keep keys in".into()))?;
    match args.plain.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["new", name] => {
            // alone in the output, so that it can be piped somewhere
            println!("{}", keys.make(name)?);
            eprintln!("Keep it now: it is not shown again. From now on, phoenix serve asks everybody for a key.");
        }
        ["list"] => {
            let made = keys.list()?.unwrap_or_default();
            if made.is_empty() {
                eprintln!("There are none: phoenix key new NAME makes one.");
            }
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let width = made.iter().map(|k| k.name.chars().count()).max().unwrap_or(0);
            for k in made {
                let age = match now.saturating_sub(k.made) / 86400 {
                    0 => "less than a day ago".into(),
                    1 => "1 day ago".into(),
                    days => format!("{days} days ago"),
                };
                println!("{:width$}  {age}", k.name);
            }
        }
        ["revoke", name] => {
            let left = keys.revoke(name)?;
            eprintln!("{name} can no longer be used.");
            if left == 0 {
                eprintln!("{}", keys.closed());
            }
        }
        _ => return Err(usage()),
    }
    Ok(())
}

fn check() -> Result<()> {
    let args = Args::read(&[])?;
    let dir = if args.plain.is_empty() { None } else { Some(args.dir()?) };
    match phoenix::doctor::check(dir, &args.options(4096)?)? {
        true => Ok(()),
        false => Err(Error::Unsupported("this will not work until what FAILs is solved".into())),
    }
}

/// As colibri starts an engine: the settings are in the environment.
fn run_server() -> Result<()> {
    let load = || {
        let set = |name| std::env::var(name).ok().filter(|v| !v.is_empty());
        let bad = |name| Error::Format(format!("{name} is not a number"));
        if set("SERVE_BATCH").as_deref() != Some("1") {
            return Err(Error::Unsupported("this engine needs SERVE_BATCH=1: use coli serve or coli chat".into()));
        }
        let dir = PathBuf::from(set("SNAP").ok_or_else(|| Error::Format("SNAP does not name a model directory".into()))?);
        let mut o = Options { context: 8192, ..Options::default() };
        match set("RAM_GB").filter(|v| v != "auto").map(|v| v.parse::<f64>().map_err(|_| bad("RAM_GB"))).transpose()? {
            Some(gb) if gb > 0.0 => o.ram = (gb * 1e9) as u64,
            _ => {}
        }
        // the name colibri has for this family's context
        if let Some(n) = set("Q36_MAXT") {
            o.context = n.parse().map_err(|_| bad("Q36_MAXT"))?;
        }
        let slots = set("KV_SLOTS").map_or(Ok(1), |v| v.parse().map_err(|_| bad("KV_SLOTS")))?;
        let model = Model::load(&dir, &o)?;
        // coli's first argument is a cache size from its own plan, which is for the C engine
        eprintln!(
            "phoenix: {} experts a layer in {:.2} GB, {} tokens of context, {} (--ram and --ctx set them, not --cap)",
            model.slots(),
            o.ram as f64 / 1e9,
            model.context(),
            threads(&o)
        );
        Ok((Engine::new(model, Text::load(&dir)?.into()), slots))
    };
    match load() {
        Ok((engine, slots)) => serve::serve(engine, slots, BufReader::new(std::io::stdin()), std::io::stdout()),
        Err(e) => {
            let kind = match e {
                Error::Io(_) => "io",
                Error::Format(_) => "format",
                Error::Unsupported(_) => "unsupported",
                Error::OutOfMemory(_) => "nomem",
            };
            println!("LOAD_FAIL kind={kind} {}", e.to_string().replace('\n', " "));
            Err(e)
        }
    }
}

fn run() -> Result<()> {
    let args = Args::read(&["prompt", "tokens"])?;
    let (dir, prompt, tokens, o) =
        (args.dir()?, args.get("prompt").ok_or_else(usage)?, args.number("tokens", 64usize)?, args.options(4096)?);

    let start = Instant::now();
    let text = Text::load(dir)?;
    let ids = text.prompt(&std::fs::read_to_string(prompt)?)?;
    let mut model = Model::load(dir, &o)?;
    let loaded = start.elapsed().as_secs_f64();
    eprintln!("loaded in {loaded:.1} s: {} experts a layer, {}{}", model.slots(), threads(&o), drafter(&model));

    let start = Instant::now();
    let mut scores = model.forward(&ids, 0, &mut || false)?.unwrap_or_default();
    let first = start.elapsed().as_secs_f64();
    let (read, start) = (model.stats(), Instant::now());
    let (mut made, mut steps) = (0, 0);
    let mut draft = Draft::new(ids.clone());
    let tokens = tokens.min(model.context() + 1 - ids.len());
    let mut out = std::io::stdout().lock();
    loop {
        let next = likeliest(model.scores(&mut scores, draft.row()));
        if text.stops().contains(&next) {
            break;
        }
        out.write_all(text.piece(next))?;
        out.flush()?;
        made += 1;
        if made == tokens {
            break;
        }
        if !draft.push(next) {
            let (step, pos) = model.step(&draft, tokens - made, text.stops());
            drop(std::mem::take(&mut scores));
            scores = model.forward_each(&step, pos, &mut || false)?.unwrap_or_default();
            draft.computed(step);
            steps += 1;
        }
    }
    let (t, s) = (start.elapsed().as_secs_f64(), model.stats());
    let after = made.saturating_sub(1).max(1) as f64;
    let (hits, misses) = (s.hits - read.hits, s.misses - read.misses);
    eprintln!(
        "\nprompt: {} tokens in {first:.2} s ({:.1} tok/s), {:.1} GB read, {:.1} s of it waiting\n\
         decode: {:.2} tok/s, {:.0} ms a token ({:.0} waiting for the disk), {:.1} % hits, {:.0} MB read a token, {steps} steps\n\
         peak memory: {:.2} GB",
        ids.len(),
        ids.len() as f64 / first,
        read.bytes as f64 / 1e9,
        read.wait.as_secs_f64(),
        after / t,
        t * 1e3 / after,
        (s.wait - read.wait).as_secs_f64() * 1e3 / after,
        100.0 * hits as f64 / (hits + misses).max(1) as f64,
        (s.bytes - read.bytes) as f64 / 1e6 / after,
        sys::peak_memory() as f64 / 1e9,
    );
    Ok(())
}
