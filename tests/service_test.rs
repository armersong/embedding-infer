use std::fs;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use poem::test::{TestClient, TestJsonValue};
use rust_embed_engine::api::base64_to_f32s;
use rust_embed_engine::backend::{deterministic_factory, ModelEngine};
use rust_embed_engine::config::ServiceConfig;
use rust_embed_engine::error::Result;
use rust_embed_engine::server::App;
use serde_json::json;

fn config() -> ServiceConfig {
    ServiceConfig {
        max_inputs: 2,
        max_input_bytes: 8,
        queue_capacity: 1,
        max_batch_size: 8,
        batch_window: Duration::from_millis(30),
        intra_threads: 1,
        keep_alive: Duration::from_secs(60),
        max_loaded_models: 2,
        ..ServiceConfig::default()
    }
}

fn names(value: TestJsonValue<'_>, field: &str, key: &str) -> Vec<String> {
    let items = value.object().get(field).array();
    let mut found = Vec::new();
    let mut index = 0;
    while let Some(item) = items.get_opt(index) {
        found.push(item.object().get(key).string().to_owned());
        index += 1;
    }
    found
}

#[tokio::test]
async fn http_embeddings_rerank_and_model_list() {
    let root = std::env::temp_dir().join(format!("ree-http-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let models = root.join("models");
    fs::create_dir_all(models.join("local-zh").join("onnx")).unwrap();
    fs::write(
        models.join("local-zh").join("onnx").join("model.onnx"),
        b"x",
    )
    .unwrap();
    fs::write(models.join("local-zh").join("tokenizer.json"), b"{}").unwrap();
    fs::write(models.join("flat.onnx"), b"x").unwrap();

    let application = Arc::new(App::with_factory(
        config(),
        Some(models),
        Arc::new(deterministic_factory),
        false,
    ));
    let client = TestClient::new(rust_embed_engine::router(Arc::clone(&application)));
    client.get("/health").send().await.assert_status_is_ok();

    let listed = client.get("/v1/models").send().await;
    listed.assert_status_is_ok();
    let ids = names(listed.json().await.value(), "data", "id");
    assert!(ids.iter().any(|id| id == "local-zh"));
    assert!(ids.iter().any(|id| id == "bge-small-en"));
    assert!(ids.iter().all(|id| id != "flat.onnx"));

    let tags = client.get("/api/tags").send().await;
    tags.assert_status_is_ok();
    let tag_names = names(tags.json().await.value(), "models", "name");
    assert!(tag_names.iter().any(|name| name == "local-zh"));

    let embedded = client
        .post("/v1/embeddings")
        .body_json(&json!({"model":"bge-small-en","input":"cat","encoding_format":"base64","dimensions":4,"input_type":"query"}))
        .send()
        .await;
    embedded.assert_status_is_ok();
    let embedded_json = embedded.json().await;
    let encoded = embedded_json
        .value()
        .object()
        .get("data")
        .array()
        .get(0)
        .object()
        .get("embedding")
        .string()
        .to_owned();
    let decoded = base64_to_f32s(&encoded).unwrap();
    assert_eq!(decoded.len(), 4);
    let norm: f32 = decoded.iter().map(|value| value * value).sum();
    assert!((norm - 1.0).abs() < 1e-5);

    let passage = client
        .post("/v1/embeddings")
        .body_json(&json!({"model":"bge-small-zh","input":["天气","气候"],"input_type":"passage"}))
        .send()
        .await;
    passage.assert_status_is_ok();
    let passage_vector = passage
        .json()
        .await
        .value()
        .object()
        .get("data")
        .array()
        .get(0)
        .object()
        .get("embedding")
        .f64_array();
    let query = client
        .post("/v1/embeddings")
        .body_json(&json!({"model":"bge-small-zh","input":["天气","气候"],"input_type":"query"}))
        .send()
        .await;
    query.assert_status_is_ok();
    let query_vector = query
        .json()
        .await
        .value()
        .object()
        .get("data")
        .array()
        .get(0)
        .object()
        .get("embedding")
        .f64_array();
    assert_ne!(passage_vector, query_vector);

    let ollama = client
        .post("/api/embed")
        .body_json(&json!({"model":"bge-small-en","input":"cat"}))
        .send()
        .await;
    ollama.assert_status_is_ok();
    assert_eq!(
        ollama
            .json()
            .await
            .value()
            .object()
            .get("embeddings")
            .array()
            .get(0)
            .f64_array()
            .len(),
        384
    );

    let ranked = client
        .post("/v1/rerank")
        .body_json(&json!({"model":"bge-reranker-base","query":"猫","documents":["狗","猫科"],"top_n":1,"return_documents":true}))
        .send()
        .await;
    ranked.assert_status_is_ok();
    ranked
        .json()
        .await
        .value()
        .object()
        .get("results")
        .array()
        .get(0)
        .object()
        .get("index")
        .assert_i64(1);

    client
        .post("/v1/embeddings")
        .body_json(&json!({"model":"missing","input":"cat"}))
        .send()
        .await
        .assert_status(poem::http::StatusCode::NOT_FOUND);
    client
        .post("/v1/embeddings")
        .body_json(&json!({"model":"bge-small-en","input":["a","b","c"]}))
        .send()
        .await
        .assert_status(poem::http::StatusCode::PAYLOAD_TOO_LARGE);

    let ps = client.get("/api/ps").send().await;
    ps.assert_status_is_ok();
    assert!(!names(ps.json().await.value(), "models", "name").is_empty());
    fs::remove_dir_all(&root).unwrap();
}

struct Hold {
    entered: Arc<(Mutex<bool>, Condvar)>,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl ModelEngine for Hold {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        {
            let (lock, cv) = &*self.entered;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        let (lock, cv) = &*self.release;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
        Ok(texts.iter().map(|_| vec![1.0]).collect())
    }

    fn rerank(&mut self, _query: &str, documents: &[String]) -> Result<Vec<f32>> {
        Ok(vec![0.0; documents.len()])
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_returns_429_when_the_worker_queue_is_full() {
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let entered_factory = Arc::clone(&entered);
    let release_factory = Arc::clone(&release);
    let application = Arc::new(App::with_factory(
        ServiceConfig {
            queue_capacity: 1,
            max_batch_size: 1,
            batch_window: Duration::from_millis(1),
            intra_threads: 1,
            ..ServiceConfig::default()
        },
        None,
        Arc::new(move |_source, _threads| {
            Ok(Box::new(Hold {
                entered: Arc::clone(&entered_factory),
                release: Arc::clone(&release_factory),
            }) as Box<dyn ModelEngine>)
        }),
        false,
    ));
    let first = TestClient::new(rust_embed_engine::router(Arc::clone(&application)));
    let second = TestClient::new(rust_embed_engine::router(Arc::clone(&application)));
    let third = TestClient::new(rust_embed_engine::router(application));
    let running = tokio::spawn(async move {
        first
            .post("/v1/embeddings")
            .body_json(&json!({"model":"bge-small-en","input":"hold"}))
            .send()
            .await
    });
    {
        let (lock, cv) = &*entered;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
    }
    let queued = tokio::spawn(async move {
        second
            .post("/v1/embeddings")
            .body_json(&json!({"model":"bge-small-en","input":"queued"}))
            .send()
            .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    third
        .post("/v1/embeddings")
        .body_json(&json!({"model":"bge-small-en","input":"overflow"}))
        .send()
        .await
        .assert_status(poem::http::StatusCode::TOO_MANY_REQUESTS);
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    running.await.unwrap().assert_status_is_ok();
    queued.await.unwrap().assert_status_is_ok();
}
