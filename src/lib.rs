pub mod api;
pub mod cache;
pub mod delta;
pub mod doctor;
pub mod draft;
pub mod engine;
pub mod error;
pub mod formats;
mod gemma;
pub mod gguf;
mod grammar;
pub mod guide;
pub mod http;
pub mod import;
pub mod kernels;
pub mod key;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
pub mod model;
pub mod prompt;
pub mod protocol;
pub mod reader;
pub mod reply;
mod safetensors;
pub mod sample;
mod schema;
pub mod serve;
pub mod shelf;
pub mod sys;
mod team;
pub mod terminal;
pub mod text;
pub use error::{Error, Result};

#[global_allocator]
static ALLOCATOR: sys::Allocator = sys::Allocator;
