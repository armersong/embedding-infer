use std::sync::Arc;

use poem::listener::TcpListener;
use poem::middleware::AddData;
use poem::web::{Data, Json};
use poem::{get, handler, post, Endpoint, EndpointExt, Route, Server};

use crate::api::{
    build_embedding_response, build_rerank_response, check_texts, model_list, ollama_tags,
    EmbeddingRequest, OllamaEmbedRequest, OllamaEmbedResponse, OllamaProcess, OllamaPs,
    RerankRequest,
};
use crate::backend::fastembed_factory;
use crate::cache::{cache_key, EmbedCache};
use crate::config::{InputType, ServiceConfig};
use crate::error::{Error, Result};
use crate::registry::{EngineFactory, Registry};

pub struct App {
    pub registry: Registry,
    pub cache: EmbedCache,
    pub config: ServiceConfig,
}

impl App {
    pub fn production(config: ServiceConfig) -> Self {
        Self::with_factory(config, None, Arc::new(fastembed_factory), true)
    }

    pub fn with_factory(
        config: ServiceConfig,
        exe_models: Option<std::path::PathBuf>,
        factory: EngineFactory,
        scan_executable: bool,
    ) -> Self {
        let exe_models = if scan_executable {
            crate::config::current_executable_models_dir().or(exe_models)
        } else {
            exe_models
        };
        let cache_capacity = config.cache_capacity;
        Self {
            registry: Registry::with_factory(config.clone(), exe_models, factory),
            cache: EmbedCache::new(cache_capacity),
            config,
        }
    }
}

pub fn router(app: Arc<App>) -> impl Endpoint {
    Route::new()
        .at("/health", get(health))
        .at("/v1/models", get(models))
        .at("/v1/embeddings", post(embeddings))
        .at("/v1/rerank", post(rerank))
        .at("/api/embed", post(ollama_embed))
        .at("/api/tags", get(tags))
        .at("/api/ps", get(ps))
        .with(AddData::new(app))
}

pub async fn serve(app: Arc<App>) -> Result<()> {
    app.registry.preload()?;
    let reaper = Arc::clone(&app);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            reaper.registry.reap();
        }
    });
    let address = format!("{}:{}", app.config.host, app.config.port);
    let route = router(app);
    Server::new(TcpListener::bind(address))
        .run(route)
        .await
        .map_err(Error::Io)
}

#[handler]
async fn health() -> &'static str {
    "ok"
}

#[handler]
async fn models(data: Data<&Arc<App>>) -> Json<crate::api::ModelList> {
    Json(model_list(data.registry.list_names()))
}

#[handler]
async fn tags(data: Data<&Arc<App>>) -> Json<crate::api::OllamaTags> {
    Json(ollama_tags(data.registry.list_names()))
}

#[handler]
async fn ps(data: Data<&Arc<App>>) -> Json<OllamaPs> {
    let resident = data
        .registry
        .residents()
        .into_iter()
        .map(|item| OllamaProcess {
            name: item.name,
            size: item.size,
            expires_at: item.expires_at.to_string(),
        })
        .collect();
    Json(OllamaPs { models: resident })
}

#[handler]
async fn embeddings(
    data: Data<&Arc<App>>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Json<crate::api::EmbeddingResponse>> {
    let format = req.format()?;
    let input_type = req.input_type()?;
    let texts = req
        .input
        .into_texts(data.config.max_inputs, data.config.max_input_bytes)?;
    let app = Arc::clone(&data);
    let model = req.model.clone();
    let job_texts = texts.clone();
    let vectors = tokio::task::spawn_blocking(move || embed_cached(&app, &model, &job_texts, input_type))
        .await
        .map_err(|err| Error::Inference(err.to_string()))??;
    Ok(Json(build_embedding_response(
        req.model,
        &texts,
        vectors,
        format,
        req.dimensions,
    )?))
}

#[handler]
async fn ollama_embed(
    data: Data<&Arc<App>>,
    Json(req): Json<OllamaEmbedRequest>,
) -> Result<Json<OllamaEmbedResponse>> {
    let texts = req
        .input
        .into_texts(data.config.max_inputs, data.config.max_input_bytes)?;
    let app = Arc::clone(&data);
    let model = req.model.clone();
    let job_texts = texts.clone();
    let vectors =
        tokio::task::spawn_blocking(move || embed_cached(&app, &model, &job_texts, InputType::Passage))
            .await
            .map_err(|err| Error::Inference(err.to_string()))??;
    Ok(Json(OllamaEmbedResponse {
        model: req.model,
        embeddings: vectors,
    }))
}

#[handler]
async fn rerank(data: Data<&Arc<App>>, Json(req): Json<RerankRequest>) -> Result<Json<crate::api::RerankResponse>> {
    let documents: Vec<String> = req.documents.into_iter().map(|doc| doc.into_text()).collect();
    check_texts(&documents, data.config.max_inputs, data.config.max_input_bytes)?;
    if req.query.len() > data.config.max_input_bytes {
        return Err(Error::TooLarge);
    }
    let app = Arc::clone(&data);
    let model = req.model.clone();
    let query = req.query.clone();
    let job_docs = documents.clone();
    let scores = tokio::task::spawn_blocking(move || app.registry.rerank(&model, &query, &job_docs))
        .await
        .map_err(|err| Error::Inference(err.to_string()))??;
    Ok(Json(build_rerank_response(
        scores,
        &documents,
        req.top_n,
        req.return_documents,
    )?))
}

fn embed_cached(app: &App, model: &str, texts: &[String], input_type: InputType) -> Result<Vec<Vec<f32>>> {
    let mut out = vec![None; texts.len()];
    let mut pending_index = Vec::new();
    let mut pending_text = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        let key = cache_key(model, input_type, text);
        if let Some(hit) = app.cache.get(&key) {
            out[index] = Some(hit);
        } else {
            pending_index.push(index);
            pending_text.push(text.clone());
        }
    }
    if !pending_text.is_empty() {
        let fresh = app.registry.embed(model, &pending_text, input_type)?;
        for (index, vector) in pending_index.into_iter().zip(fresh) {
            app.cache
                .insert(cache_key(model, input_type, &texts[index]), vector.clone());
            out[index] = Some(vector);
        }
    }
    out.into_iter()
        .map(|item| item.ok_or_else(|| Error::Inference("missing embedding".into())))
        .collect()
}

pub fn embed_blocking(app: &App, model: &str, texts: &[String], input_type: InputType) -> Result<Vec<Vec<f32>>> {
    embed_cached(app, model, texts, input_type)
}
