use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const BGE_QUERY_PREFIX_ZH: &str = "为这个句子生成表示以用于检索相关文章：";
pub const BGE_QUERY_PREFIX_EN: &str = "Represent this sentence for searching relevant passages: ";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputType {
    Query,
    Passage,
}

impl InputType {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "query" => Some(Self::Query),
            "passage" | "document" => Some(Self::Passage),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelTask {
    Embed,
    Rerank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixKind {
    None,
    BgeZh,
    BgeEn,
}

#[derive(Clone, Copy, Debug)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub hf_id: &'static str,
    pub aliases: &'static [&'static str],
    pub task: ModelTask,
    pub dim: Option<usize>,
    pub prefix: PrefixKind,
}

const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "bge-small-zh",
        hf_id: "BAAI/bge-small-zh-v1.5",
        aliases: &[
            "bge-small-zh",
            "bge-small-zh-v1.5",
            "BAAI/bge-small-zh-v1.5",
        ],
        task: ModelTask::Embed,
        dim: Some(512),
        prefix: PrefixKind::BgeZh,
    },
    CatalogEntry {
        id: "bge-small-en",
        hf_id: "BAAI/bge-small-en-v1.5",
        aliases: &[
            "bge-small-en",
            "bge-small-en-v1.5",
            "BAAI/bge-small-en-v1.5",
        ],
        task: ModelTask::Embed,
        dim: Some(384),
        prefix: PrefixKind::BgeEn,
    },
    CatalogEntry {
        id: "bge-large-zh",
        hf_id: "BAAI/bge-large-zh-v1.5",
        aliases: &[
            "bge-large-zh",
            "bge-large-zh-v1.5",
            "BAAI/bge-large-zh-v1.5",
        ],
        task: ModelTask::Embed,
        dim: Some(1024),
        prefix: PrefixKind::BgeZh,
    },
    CatalogEntry {
        id: "bge-reranker-base",
        hf_id: "BAAI/bge-reranker-base",
        aliases: &["bge-reranker-base", "BAAI/bge-reranker-base"],
        task: ModelTask::Rerank,
        dim: None,
        prefix: PrefixKind::None,
    },
];

pub fn catalog() -> &'static [CatalogEntry] {
    CATALOG
}

pub fn find_catalog(name: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|entry| entry.aliases.contains(&name))
}

pub fn apply_prefix(kind: PrefixKind, input: InputType, text: &str) -> String {
    if input != InputType::Query {
        return text.to_owned();
    }
    match kind {
        PrefixKind::None => text.to_owned(),
        PrefixKind::BgeZh => format!("{BGE_QUERY_PREFIX_ZH}{text}"),
        PrefixKind::BgeEn => format!("{BGE_QUERY_PREFIX_EN}{text}"),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModel {
    pub name: String,
    pub root: PathBuf,
    pub onnx: PathBuf,
}

pub fn scan_models_dir(dir: &Path) -> Vec<LocalModel> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return Vec::new(),
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
            continue;
        };
        let Some(onnx) = onnx_in(&path) else {
            continue;
        };
        if !path.join("tokenizer.json").is_file() {
            continue;
        }
        found.push(LocalModel {
            name,
            root: path,
            onnx,
        });
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

fn onnx_in(root: &Path) -> Option<PathBuf> {
    let direct = root.join("model.onnx");
    if direct.is_file() {
        return Some(direct);
    }
    let nested = root.join("onnx").join("model.onnx");
    if nested.is_file() {
        return Some(nested);
    }
    None
}

pub fn models_dir_beside_executable(exe: &Path) -> PathBuf {
    exe.parent()
        .unwrap_or_else(|| Path::new("."))
        .join("models")
}

pub fn current_executable_models_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .map(|exe| models_dir_beside_executable(&exe))
}

#[derive(Clone, Debug)]
pub enum ModelSource {
    Explicit(LocalModel),
    BesideExe(LocalModel),
    Catalog(&'static CatalogEntry),
}

impl ModelSource {
    pub fn name(&self) -> &str {
        match self {
            Self::Explicit(model) | Self::BesideExe(model) => &model.name,
            Self::Catalog(entry) => entry.id,
        }
    }

    pub fn task(&self) -> ModelTask {
        match self {
            Self::Catalog(entry) => entry.task,
            Self::Explicit(model) | Self::BesideExe(model) => find_catalog(&model.name)
                .map(|entry| entry.task)
                .unwrap_or(ModelTask::Embed),
        }
    }

    pub fn prefix(&self) -> PrefixKind {
        match self {
            Self::Explicit(model) | Self::BesideExe(model) => prefix_for_local_name(&model.name),
            Self::Catalog(entry) => entry.prefix,
        }
    }

    pub fn dim(&self) -> Option<usize> {
        match self {
            Self::Explicit(_) | Self::BesideExe(_) => None,
            Self::Catalog(entry) => entry.dim,
        }
    }
}

fn prefix_for_local_name(name: &str) -> PrefixKind {
    find_catalog(name)
        .map(|entry| entry.prefix)
        .unwrap_or(PrefixKind::None)
}

pub fn resolve_model(
    name: &str,
    explicit_dir: Option<&Path>,
    exe_models: Option<&Path>,
) -> Option<ModelSource> {
    if let Some(model) = explicit_dir.and_then(|dir| find_local(dir, name)) {
        return Some(ModelSource::Explicit(model));
    }
    if let Some(model) = exe_models.and_then(|dir| find_local(dir, name)) {
        return Some(ModelSource::BesideExe(model));
    }
    find_catalog(name).map(ModelSource::Catalog)
}

fn find_local(dir: &Path, name: &str) -> Option<LocalModel> {
    scan_models_dir(dir)
        .into_iter()
        .find(|model| model.name == name)
}

pub fn list_model_names(explicit_dir: Option<&Path>, exe_models: Option<&Path>) -> Vec<String> {
    let mut names = Vec::new();
    push_unique(&mut names, explicit_dir);
    push_unique(&mut names, exe_models);
    for entry in CATALOG {
        if !names.iter().any(|name| name == entry.id) {
            names.push(entry.id.to_owned());
        }
    }
    names
}

fn push_unique(names: &mut Vec<String>, dir: Option<&Path>) {
    let Some(dir) = dir else {
        return;
    };
    for model in scan_models_dir(dir) {
        if !names.iter().any(|name| name == &model.name) {
            names.push(model.name);
        }
    }
}

#[derive(Clone, Debug)]
pub struct ServiceConfig {
    pub host: String,
    pub port: u16,
    pub max_batch_size: usize,
    pub batch_window: Duration,
    pub queue_capacity: usize,
    pub max_loaded_models: usize,
    pub keep_alive: Duration,
    pub intra_threads: usize,
    pub max_inputs: usize,
    pub max_input_bytes: usize,
    pub models_dir: Option<PathBuf>,
    pub preload: Vec<String>,
    pub cache_capacity: usize,
}

impl Default for ServiceConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 11435,
            max_batch_size: 32,
            batch_window: Duration::from_millis(1),
            queue_capacity: 512,
            max_loaded_models: 2,
            keep_alive: Duration::from_secs(600),
            intra_threads: parallelism(),
            max_inputs: 256,
            max_input_bytes: 32 * 1024,
            models_dir: None,
            preload: Vec::new(),
            cache_capacity: 1024,
        }
    }
}

pub fn parallelism() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

impl ServiceConfig {
    pub fn thread_budget_ok(&self, loaded_workers: usize) -> bool {
        loaded_workers.saturating_mul(self.intra_threads) <= parallelism().max(self.intra_threads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_bge_query_prefix_is_language_specific() {
        let zh = apply_prefix(PrefixKind::BgeZh, InputType::Query, "天气");
        assert_eq!(zh, format!("{BGE_QUERY_PREFIX_ZH}天气"));
        let en = apply_prefix(PrefixKind::BgeEn, InputType::Query, "weather");
        assert!(en.starts_with(BGE_QUERY_PREFIX_EN));
        let passage = apply_prefix(PrefixKind::BgeZh, InputType::Passage, "天气");
        assert_eq!(passage, "天气");
        assert_eq!(
            apply_prefix(PrefixKind::None, InputType::Query, "天气"),
            "天气"
        );
    }

    #[test]
    fn config_catalog_aliases_resolve() {
        let zh = find_catalog("BAAI/bge-small-zh-v1.5").unwrap();
        assert_eq!(zh.id, "bge-small-zh");
        assert_eq!(zh.dim, Some(512));
        assert_eq!(zh.prefix, PrefixKind::BgeZh);
        assert_eq!(
            find_catalog("bge-reranker-base").unwrap().task,
            ModelTask::Rerank
        );
        assert!(find_catalog("missing").is_none());
    }

    #[test]
    fn config_scan_and_priority() {
        let root = std::env::temp_dir().join(format!("ree-config-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let explicit = root.join("explicit");
        let beside = root.join("beside");
        write_model(&explicit.join("bge-small-zh"), true);
        write_model(&explicit.join("bare"), false);
        write_model(&beside.join("bge-small-zh"), true);
        write_model(&beside.join("local-only"), true);
        fs::write(explicit.join("flat.onnx"), b"x").unwrap();

        assert!(scan_models_dir(&root.join("missing")).is_empty());
        let explicit_found = scan_models_dir(&explicit);
        assert_eq!(explicit_found.len(), 1);
        assert_eq!(explicit_found[0].name, "bge-small-zh");
        assert!(explicit_found[0].onnx.ends_with("onnx/model.onnx"));

        let resolved = resolve_model("bge-small-zh", Some(&explicit), Some(&beside)).unwrap();
        assert!(matches!(resolved, ModelSource::Explicit(_)));
        let local = resolve_model("local-only", Some(&explicit), Some(&beside)).unwrap();
        assert!(matches!(local, ModelSource::BesideExe(_)));
        let remote = resolve_model("bge-large-zh", Some(&explicit), Some(&beside)).unwrap();
        assert!(matches!(remote, ModelSource::Catalog(entry) if entry.id == "bge-large-zh"));

        let names = list_model_names(Some(&explicit), Some(&beside));
        assert_eq!(names[0], "bge-small-zh");
        assert!(names.iter().any(|name| name == "local-only"));
        assert!(names.iter().any(|name| name == "bge-large-zh"));
        assert_eq!(
            names.iter().filter(|name| *name == "bge-small-zh").count(),
            1
        );

        let beside_exe = models_dir_beside_executable(Path::new("dist/rust-embed-engine"));
        assert_eq!(beside_exe, PathBuf::from("dist/models"));
        fs::remove_dir_all(&root).unwrap();
    }

    fn write_model(dir: &Path, with_tokenizer: bool) {
        fs::create_dir_all(dir.join("onnx")).unwrap();
        fs::write(dir.join("onnx").join("model.onnx"), b"onnx").unwrap();
        if with_tokenizer {
            fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        }
    }
}
