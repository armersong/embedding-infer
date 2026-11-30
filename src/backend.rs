use std::fs;
use std::path::Path;

use fastembed::{
    EmbeddingModel, InitOptions, InitOptionsUserDefined, Pooling, RerankInitOptions,
    RerankInitOptionsUserDefined, RerankerModel, TextEmbedding, TextRerank, TokenizerFiles,
    UserDefinedEmbeddingModel, UserDefinedRerankingModel,
};

use crate::api::l2_normalize;
use crate::config::{ModelSource, ModelTask};
use crate::error::{Error, Result};

pub trait ModelEngine: Send {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<f32>>;
}

pub struct DeterministicEngine {
    dim: usize,
    task: ModelTask,
}

impl ModelEngine for DeterministicEngine {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.task != ModelTask::Embed {
            return Err(Error::Invalid("model is a reranker".into()));
        }
        Ok(texts
            .iter()
            .map(|text| hash_embedding(text, self.dim))
            .collect())
    }

    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if self.task != ModelTask::Rerank {
            return Err(Error::Invalid("model is an embedder".into()));
        }
        Ok(documents
            .iter()
            .map(|doc| overlap_score(query, doc))
            .collect())
    }
}

pub fn deterministic_factory(
    source: &ModelSource,
    _intra_threads: usize,
) -> Result<Box<dyn ModelEngine>> {
    Ok(Box::new(DeterministicEngine {
        dim: source.dim().unwrap_or(8),
        task: source.task(),
    }))
}

pub fn fastembed_factory(
    source: &ModelSource,
    intra_threads: usize,
) -> Result<Box<dyn ModelEngine>> {
    let model = source.name().to_owned();
    let origin = match source {
        ModelSource::Catalog(entry) => entry.hf_id.to_owned(),
        ModelSource::Explicit(local) | ModelSource::BesideExe(local) => {
            local.onnx.display().to_string()
        }
    };
    tracing::info!(model = %model, source = %origin, "loading model");
    let started = std::time::Instant::now();
    let result = load_source(source, intra_threads);
    let elapsed_ms = crate::logging::elapsed_ms(started);
    match &result {
        Ok(_) => tracing::info!(model = %model, elapsed_ms, "model loaded"),
        Err(err) => tracing::error!(model = %model, elapsed_ms, error = %err, "model load failed"),
    }
    result
}

fn load_source(source: &ModelSource, intra_threads: usize) -> Result<Box<dyn ModelEngine>> {
    let threads = intra_threads.max(1);
    match source {
        ModelSource::Catalog(entry) => load_catalog(entry.id, threads),
        ModelSource::Explicit(model) | ModelSource::BesideExe(model) => {
            load_local(&model.root, source.task(), threads)
        }
    }
}

fn load_catalog(id: &str, threads: usize) -> Result<Box<dyn ModelEngine>> {
    match id {
        "bge-small-zh" => load_text(EmbeddingModel::BGESmallZHV15, threads),
        "bge-small-en" => load_text(EmbeddingModel::BGESmallENV15, threads),
        "bge-large-zh" => load_text(EmbeddingModel::BGELargeZHV15, threads),
        "bge-reranker-base" => load_rerank(threads),
        other => Err(Error::NotFound(other.into())),
    }
}

fn load_text(model: EmbeddingModel, _threads: usize) -> Result<Box<dyn ModelEngine>> {
    let options = InitOptions::new(model).with_show_download_progress(false);
    let loaded =
        TextEmbedding::try_new(options).map_err(|err| Error::Inference(err.to_string()))?;
    Ok(Box::new(FastembedEngine::Text(loaded)))
}

fn load_rerank(_threads: usize) -> Result<Box<dyn ModelEngine>> {
    let options =
        RerankInitOptions::new(RerankerModel::BGERerankerBase).with_show_download_progress(false);
    let loaded = TextRerank::try_new(options).map_err(|err| Error::Inference(err.to_string()))?;
    Ok(Box::new(FastembedEngine::Rerank(loaded)))
}

fn load_local(root: &Path, task: ModelTask, _threads: usize) -> Result<Box<dyn ModelEngine>> {
    let onnx = locate_onnx(root)?;
    let tokenizer = read_tokenizer(root)?;
    tracing::info!(path = %onnx.display(), "reading onnx");
    let started = std::time::Instant::now();
    let weights = fs::read(&onnx)?;
    tracing::info!(
        path = %onnx.display(),
        bytes = weights.len(),
        elapsed_ms = crate::logging::elapsed_ms(started),
        "onnx read"
    );
    match task {
        ModelTask::Embed => {
            let model =
                UserDefinedEmbeddingModel::new(weights, tokenizer).with_pooling(Pooling::Cls);
            let options = InitOptionsUserDefined::new();
            let loaded = TextEmbedding::try_new_from_user_defined(model, options)
                .map_err(|err| Error::Inference(err.to_string()))?;
            Ok(Box::new(FastembedEngine::Text(loaded)))
        }
        ModelTask::Rerank => {
            let model = UserDefinedRerankingModel::new(weights, tokenizer);
            let options = RerankInitOptionsUserDefined::default();
            let loaded = TextRerank::try_new_from_user_defined(model, options)
                .map_err(|err| Error::Inference(err.to_string()))?;
            Ok(Box::new(FastembedEngine::Rerank(loaded)))
        }
    }
}

fn locate_onnx(root: &Path) -> Result<std::path::PathBuf> {
    let direct = root.join("model.onnx");
    if direct.is_file() {
        return Ok(direct);
    }
    let nested = root.join("onnx").join("model.onnx");
    if nested.is_file() {
        return Ok(nested);
    }
    Err(Error::Inference(format!(
        "missing model.onnx in {}",
        root.display()
    )))
}

fn read_tokenizer(root: &Path) -> Result<TokenizerFiles> {
    Ok(TokenizerFiles {
        tokenizer_file: fs::read(root.join("tokenizer.json"))?,
        config_file: read_optional(root.join("config.json"))?,
        special_tokens_map_file: read_optional(root.join("special_tokens_map.json"))?,
        tokenizer_config_file: read_optional(root.join("tokenizer_config.json"))?,
    })
}

fn read_optional(path: std::path::PathBuf) -> Result<Vec<u8>> {
    if path.is_file() {
        Ok(fs::read(path)?)
    } else {
        Ok(b"{}".to_vec())
    }
}

enum FastembedEngine {
    Text(TextEmbedding),
    Rerank(TextRerank),
}

impl ModelEngine for FastembedEngine {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Text(model) => model
                .embed(texts.to_vec(), None)
                .map_err(|err| Error::Inference(err.to_string())),
            Self::Rerank(_) => Err(Error::Invalid("model is a reranker".into())),
        }
    }

    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        let Self::Rerank(model) = self else {
            return Err(Error::Invalid("model is an embedder".into()));
        };
        let ranked = model
            .rerank(query.to_owned(), documents.to_vec(), false, None)
            .map_err(|err| Error::Inference(err.to_string()))?;
        let mut scores = vec![0.0; documents.len()];
        for hit in ranked {
            if let Some(slot) = scores.get_mut(hit.index) {
                *slot = hit.score;
            }
        }
        Ok(scores)
    }
}

fn hash_embedding(text: &str, dim: usize) -> Vec<f32> {
    let dim = dim.max(1);
    let mut values = vec![0.0; dim];
    for (index, byte) in text.as_bytes().iter().enumerate() {
        values[index % dim] += f32::from(*byte) * ((index % 7) as f32 + 1.0);
    }
    if values.iter().all(|value| *value == 0.0) {
        values[0] = 1.0;
    }
    l2_normalize(&mut values);
    values
}

fn overlap_score(query: &str, document: &str) -> f32 {
    if query.is_empty() || document.is_empty() {
        return 0.0;
    }
    let hits = query.chars().filter(|ch| document.contains(*ch)).count();
    hits as f32 / query.chars().count() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{find_catalog, ModelSource};

    #[test]
    fn backend_deterministic_changes_when_text_changes() {
        let source = ModelSource::Catalog(find_catalog("bge-small-en").unwrap());
        let mut engine = deterministic_factory(&source, 1).unwrap();
        let first = engine.embed(&["cat".into()]).unwrap();
        let second = engine.embed(&["catalog".into()]).unwrap();
        assert_eq!(first[0].len(), 384);
        assert_ne!(first, second);
        let norm: f32 = first[0].iter().map(|value| value * value).sum();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
