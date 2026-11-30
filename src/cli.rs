use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};

use crate::backend::fastembed_factory;
use crate::config::{resolve_model, InputType, ServiceConfig};
use crate::error::Result;
use crate::server::{embed_blocking, serve, App};

#[derive(Debug, Parser)]
#[command(
    name = "rust-embed-engine",
    about = "Small embedding and rerank service"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 11435)]
        port: u16,
        #[arg(long)]
        preload: Vec<String>,
        #[arg(long, default_value_t = 600)]
        keep_alive: u64,
        #[arg(long, default_value_t = 2)]
        max_loaded_models: usize,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    Pull {
        model: String,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    List {
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    Ps {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 11435)]
        port: u16,
    },
    Embed {
        #[arg(long)]
        model: String,
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "passage")]
        input_type: String,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
}

pub fn run() -> Result<()> {
    let command = Cli::parse().command;
    crate::logging::init();
    match command {
        Command::Serve {
            host,
            port,
            preload,
            keep_alive,
            max_loaded_models,
            models_dir,
        } => {
            let config = configured(
                host,
                port,
                preload,
                keep_alive,
                max_loaded_models,
                models_dir,
            );
            let app = std::sync::Arc::new(App::production(config));
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            runtime.block_on(serve(app))
        }
        Command::Pull { model, models_dir } => {
            let config = configured(String::new(), 0, Vec::new(), 600, 1, models_dir);
            let source = resolve_model(
                &model,
                config.models_dir.as_deref(),
                crate::config::current_executable_models_dir().as_deref(),
            )
            .ok_or_else(|| {
                tracing::error!(model = %model, "model not found");
                crate::error::Error::NotFound(model.clone())
            })?;
            fastembed_factory(&source, config.intra_threads)?;
            println!("pulled {model}");
            Ok(())
        }
        Command::List { models_dir } => {
            let config = configured(String::new(), 0, Vec::new(), 600, 1, models_dir);
            let app = App::production(config);
            for name in app.registry.list_names() {
                println!("{name}");
            }
            Ok(())
        }
        Command::Ps { host, port } => {
            let body = http_get(&host, port, "/api/ps")?;
            let parsed: serde_json::Value = serde_json::from_str(&body)
                .map_err(|err| crate::error::Error::Inference(err.to_string()))?;
            let models = parsed["models"].as_array();
            match models {
                Some(models) if models.is_empty() => println!("no loaded models"),
                Some(models) => {
                    for model in models {
                        let name = model["name"].as_str().unwrap_or("?");
                        let expires = model["expires_at"].as_str().unwrap_or("");
                        println!("{name}\texpires_at={expires}");
                    }
                }
                None => println!("{body}"),
            }
            Ok(())
        }
        Command::Embed {
            model,
            text,
            input_type,
            models_dir,
        } => {
            let kind = InputType::parse(&input_type).ok_or_else(|| {
                let err = crate::error::Error::Invalid(format!("unknown input_type {input_type}"));
                tracing::warn!(op = "cli", model = %model, error = %err, "request rejected");
                err
            })?;
            let config = configured(String::new(), 0, Vec::new(), 600, 1, models_dir);
            let app = App::production(config);
            let vectors = embed_blocking(&app, &model, &[text], kind)?;
            println!(
                "{}",
                serde_json::to_string(&vectors[0]).unwrap_or_else(|_| "[]".into())
            );
            Ok(())
        }
    }
}

fn http_get(host: &str, port: u16, path: &str) -> Result<String> {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let mut stream = TcpStream::connect((host, port))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    )?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or(("", &raw));
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        return Err(crate::error::Error::Inference(format!("ps failed: {head}")));
    }
    Ok(body.to_owned())
}

fn configured(
    host: String,
    port: u16,
    preload: Vec<String>,
    keep_alive: u64,
    max_loaded_models: usize,
    models_dir: Option<PathBuf>,
) -> ServiceConfig {
    ServiceConfig {
        host: if host.is_empty() {
            ServiceConfig::default().host
        } else {
            host
        },
        port: if port == 0 {
            ServiceConfig::default().port
        } else {
            port
        },
        preload,
        keep_alive: Duration::from_secs(keep_alive),
        max_loaded_models,
        models_dir,
        ..ServiceConfig::default()
    }
}
