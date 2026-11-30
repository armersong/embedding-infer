use std::sync::Arc;

use poem::listener::TcpAcceptor;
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
    let models_dir = app
        .config
        .models_dir
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "-".into());
    let available = app.registry.list_names();
    tracing::info!(
        host = %app.config.host,
        port = app.config.port,
        models_dir = %models_dir,
        available = available.len(),
        preload = ?app.config.preload,
        keep_alive_secs = app.config.keep_alive.as_secs(),
        max_loaded_models = app.config.max_loaded_models,
        max_batch_size = app.config.max_batch_size,
        queue_capacity = app.config.queue_capacity,
        cache_capacity = app.config.cache_capacity,
        intra_threads = app.config.intra_threads,
        "starting"
    );
    tracing::debug!(models = ?available, "available models");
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
    let listener = std::net::TcpListener::bind(&address)?;
    listener.set_nonblocking(true)?;
    let bound = listener.local_addr()?;
    let acceptor = TcpAcceptor::from_std(listener)?;
    tracing::info!(address = %bound, "listening");
    Server::new_with_acceptor(acceptor)
        .run(route)
        .await
        .map_err(|err| {
            tracing::error!(address = %bound, error = %err, "server stopped");
            Error::Io(err)
        })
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
    let model_name = req.model.clone();
    let format = req
        .format()
        .map_err(|err| reject("embeddings", &model_name, err))?;
    let input_type = req
        .input_type()
        .map_err(|err| reject("embeddings", &model_name, err))?;
    let texts = req
        .input
        .into_texts(data.config.max_inputs, data.config.max_input_bytes)
        .map_err(|err| reject("embeddings", &model_name, err))?;
    let app = Arc::clone(&data);
    let model = model_name.clone();
    let job_texts = texts.clone();
    let vectors = tokio::task::spawn_blocking(move || {
        embed_cached(&app, &model, &job_texts, input_type, "embeddings")
    })
    .await
    .map_err(|err| {
        let err = Error::Inference(err.to_string());
        tracing::error!(op = "embeddings", model = %model_name, error = %err, "blocking task failed");
        err
    })??;
    build_embedding_response(req.model, &texts, vectors, format, req.dimensions)
        .map(Json)
        .map_err(|err| reject("embeddings", &model_name, err))
}

#[handler]
async fn ollama_embed(
    data: Data<&Arc<App>>,
    Json(req): Json<OllamaEmbedRequest>,
) -> Result<Json<OllamaEmbedResponse>> {
    let model_name = req.model.clone();
    let texts = req
        .input
        .into_texts(data.config.max_inputs, data.config.max_input_bytes)
        .map_err(|err| reject("ollama", &model_name, err))?;
    let app = Arc::clone(&data);
    let model = model_name.clone();
    let job_texts = texts.clone();
    let vectors = tokio::task::spawn_blocking(move || {
        embed_cached(&app, &model, &job_texts, InputType::Passage, "ollama")
    })
    .await
    .map_err(|err| {
        let err = Error::Inference(err.to_string());
        tracing::error!(op = "ollama", model = %model_name, error = %err, "blocking task failed");
        err
    })??;
    Ok(Json(OllamaEmbedResponse {
        model: req.model,
        embeddings: vectors,
    }))
}

#[handler]
async fn rerank(
    data: Data<&Arc<App>>,
    Json(req): Json<RerankRequest>,
) -> Result<Json<crate::api::RerankResponse>> {
    let started = std::time::Instant::now();
    let model = req.model.clone();
    let inputs = req.documents.len();
    let result = async {
        let documents: Vec<String> = req
            .documents
            .into_iter()
            .map(|doc| doc.into_text())
            .collect();
        check_texts(
            &documents,
            data.config.max_inputs,
            data.config.max_input_bytes,
        )?;
        if req.query.len() > data.config.max_input_bytes {
            return Err(Error::TooLarge);
        }
        let app = Arc::clone(&data);
        let query = req.query.clone();
        let job_model = req.model.clone();
        let job_docs = documents.clone();
        let scores =
            tokio::task::spawn_blocking(move || app.registry.rerank(&job_model, &query, &job_docs))
                .await
                .map_err(|err| Error::Inference(err.to_string()))??;
        Ok(Json(build_rerank_response(
            scores,
            &documents,
            req.top_n,
            req.return_documents,
        )?))
    }
    .await;
    log_request("rerank", &model, inputs, started, &result);
    result
}

fn reject(op: &'static str, model: &str, err: Error) -> Error {
    tracing::warn!(op, model, error = %err, "request rejected");
    err
}

fn log_request<T>(
    op: &'static str,
    model: &str,
    inputs: usize,
    started: std::time::Instant,
    result: &Result<T>,
) {
    let elapsed_ms = crate::logging::elapsed_ms(started);
    match result {
        Ok(_) => tracing::info!(op, model, inputs, elapsed_ms, "request"),
        Err(err) => tracing::warn!(op, model, inputs, elapsed_ms, error = %err, "request failed"),
    }
}

fn embed_cached(
    app: &App,
    model: &str,
    texts: &[String],
    input_type: InputType,
    op: &'static str,
) -> Result<Vec<Vec<f32>>> {
    let started = std::time::Instant::now();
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
    let computed = pending_text.len();
    let cache_hits = texts.len() - computed;
    let result = (|| {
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
            .collect::<Result<Vec<_>>>()
    })();
    let elapsed_ms = crate::logging::elapsed_ms(started);
    match &result {
        Ok(vectors) => {
            let dim = vectors.first().map(Vec::len).unwrap_or(0);
            tracing::info!(
                op,
                model,
                input_type = ?input_type,
                inputs = texts.len(),
                cache_hits,
                computed,
                dim,
                elapsed_ms,
                "request"
            );
        }
        Err(err) => {
            tracing::warn!(
                op,
                model,
                input_type = ?input_type,
                inputs = texts.len(),
                cache_hits,
                computed,
                elapsed_ms,
                error = %err,
                "request failed"
            );
        }
    }
    result
}

pub fn embed_blocking(
    app: &App,
    model: &str,
    texts: &[String],
    input_type: InputType,
) -> Result<Vec<Vec<f32>>> {
    embed_cached(app, model, texts, input_type, "cli")
}
