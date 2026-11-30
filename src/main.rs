fn main() {
    if let Err(err) = rust_embed_engine::cli::run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
