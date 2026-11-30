use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::backend::{fastembed_factory, ModelEngine};
use crate::config::{
    apply_prefix, current_executable_models_dir, list_model_names, resolve_model, InputType,
    ModelSource, ServiceConfig,
};
use crate::error::{Error, Result};
use crate::worker::Worker;

pub type EngineFactory =
    Arc<dyn Fn(&ModelSource, usize) -> Result<Box<dyn ModelEngine>> + Send + Sync>;

#[derive(Clone, Debug)]
pub struct Resident {
    pub name: String,
    pub size: u64,
    pub expires_at: u64,
}

struct Slot {
    name: String,
    worker: Worker,
    last_used: Instant,
}

pub struct Registry {
    config: ServiceConfig,
    exe_models: Option<PathBuf>,
    factory: EngineFactory,
    loaded: Mutex<Vec<Slot>>,
}

impl Registry {
    pub fn production(config: ServiceConfig) -> Self {
        Self::with_factory(
            config,
            current_executable_models_dir(),
            Arc::new(fastembed_factory),
        )
    }

    pub fn with_factory(
        config: ServiceConfig,
        exe_models: Option<PathBuf>,
        factory: EngineFactory,
    ) -> Self {
        Self {
            config,
            exe_models,
            factory,
            loaded: Mutex::new(Vec::new()),
        }
    }

    pub fn list_names(&self) -> Vec<String> {
        list_model_names(
            self.config.models_dir.as_deref(),
            self.exe_models.as_deref(),
        )
    }

    pub fn residents(&self) -> Vec<Resident> {
        let loaded = self.loaded.lock().unwrap_or_else(|err| err.into_inner());
        let now = Instant::now();
        let unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        loaded
            .iter()
            .map(|slot| {
                let remaining = self
                    .config
                    .keep_alive
                    .saturating_sub(now.saturating_duration_since(slot.last_used));
                Resident {
                    name: slot.name.clone(),
                    size: 0,
                    expires_at: unix.saturating_add(remaining.as_secs()),
                }
            })
            .collect()
    }

    pub fn preload(&self) -> Result<()> {
        for name in &self.config.preload {
            self.prepare(name)?;
        }
        Ok(())
    }

    pub fn embed(
        &self,
        model: &str,
        texts: &[String],
        input_type: InputType,
    ) -> Result<Vec<Vec<f32>>> {
        let source = self.resolve(model)?;
        let prefixed: Vec<String> = texts
            .iter()
            .map(|text| apply_prefix(source.prefix(), input_type, text))
            .collect();
        let rx = {
            let slot = self.prepare_source(model, &source)?;
            slot.embed(prefixed)?
        };
        rx.blocking_recv()
            .map_err(|_| Error::Inference("worker closed".into()))?
    }

    pub fn rerank(&self, model: &str, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        let source = self.resolve(model)?;
        if source.task() != crate::config::ModelTask::Rerank {
            return Err(Error::Invalid(format!("{model} is not a reranker")));
        }
        let rx = {
            let slot = self.prepare_source(model, &source)?;
            slot.rerank(query.to_owned(), documents.to_vec())?
        };
        rx.blocking_recv()
            .map_err(|_| Error::Inference("worker closed".into()))?
    }

    pub fn reap(&self) {
        let mut loaded = self.loaded.lock().unwrap_or_else(|err| err.into_inner());
        let now = Instant::now();
        let keep = self.config.keep_alive;
        let mut expired = Vec::new();
        let mut kept = Vec::new();
        for slot in loaded.drain(..) {
            if now.saturating_duration_since(slot.last_used) >= keep {
                expired.push((slot.name, slot.worker));
            } else {
                kept.push(slot);
            }
        }
        *loaded = kept;
        drop(loaded);
        for (name, mut worker) in expired {
            tracing::info!(model = %name, reason = "idle", "unloading model");
            worker.shutdown();
        }
    }

    fn resolve(&self, model: &str) -> Result<ModelSource> {
        resolve_model(
            model,
            self.config.models_dir.as_deref(),
            self.exe_models.as_deref(),
        )
        .ok_or_else(|| Error::NotFound(model.into()))
    }

    fn prepare(&self, model: &str) -> Result<()> {
        let source = self.resolve(model).map_err(|err| {
            tracing::error!(model, error = %err, "model load failed");
            err
        })?;
        self.prepare_source(model, &source).map(|_| ())
    }

    fn prepare_source(&self, model: &str, source: &ModelSource) -> Result<WorkerLease<'_>> {
        let mut loaded = self.loaded.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(slot) = loaded.iter_mut().find(|slot| slot.name == model) {
            slot.last_used = Instant::now();
            return Ok(WorkerLease {
                guard: loaded,
                name: model.to_owned(),
            });
        }
        self.make_room(&mut loaded)?;
        let engine = (self.factory)(source, self.config.intra_threads)?;
        loaded.push(Slot {
            name: model.to_owned(),
            worker: Worker::spawn(
                engine,
                self.config.max_batch_size,
                self.config.batch_window,
                self.config.queue_capacity,
            ),
            last_used: Instant::now(),
        });
        Ok(WorkerLease {
            guard: loaded,
            name: model.to_owned(),
        })
    }

    fn make_room(&self, loaded: &mut Vec<Slot>) -> Result<()> {
        while !loaded.is_empty()
            && (loaded.len() >= self.config.max_loaded_models
                || !self.config.thread_budget_ok(loaded.len() + 1))
        {
            let oldest = loaded
                .iter()
                .enumerate()
                .min_by_key(|(_, slot)| slot.last_used)
                .map(|(index, _)| index);
            let Some(index) = oldest else {
                break;
            };
            let reason = if loaded.len() >= self.config.max_loaded_models {
                "capacity"
            } else {
                "thread_budget"
            };
            let mut slot = loaded.remove(index);
            tracing::info!(model = %slot.name, reason, "unloading model");
            slot.worker.shutdown();
        }
        if !self.config.thread_budget_ok(loaded.len() + 1) && !loaded.is_empty() {
            tracing::warn!(resident = loaded.len(), "cannot load model: thread budget");
            return Err(Error::Busy);
        }
        Ok(())
    }
}

struct WorkerLease<'a> {
    guard: std::sync::MutexGuard<'a, Vec<Slot>>,
    name: String,
}

impl WorkerLease<'_> {
    fn worker(&self) -> Result<&Worker> {
        self.guard
            .iter()
            .find(|slot| slot.name == self.name)
            .map(|slot| &slot.worker)
            .ok_or_else(|| Error::Inference("model disappeared".into()))
    }

    fn embed(
        &self,
        texts: Vec<String>,
    ) -> Result<tokio::sync::oneshot::Receiver<Result<Vec<Vec<f32>>>>> {
        self.worker()?.embed(texts)
    }

    fn rerank(
        &self,
        query: String,
        documents: Vec<String>,
    ) -> Result<tokio::sync::oneshot::Receiver<Result<Vec<f32>>>> {
        self.worker()?.rerank(query, documents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::deterministic_factory;
    use std::fs;
    use std::time::Duration;

    fn registry(
        explicit: Option<PathBuf>,
        exe: Option<PathBuf>,
        max_loaded: usize,
        keep_alive: Duration,
    ) -> Registry {
        Registry::with_factory(
            ServiceConfig {
                models_dir: explicit,
                max_loaded_models: max_loaded,
                keep_alive,
                intra_threads: 1,
                queue_capacity: 8,
                ..ServiceConfig::default()
            },
            exe,
            Arc::new(deterministic_factory),
        )
    }

    #[test]
    fn registry_prefixes_queries_and_prefers_explicit_dir() {
        let root = std::env::temp_dir().join(format!("ree-reg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let explicit = root.join("explicit");
        fs::create_dir_all(explicit.join("bge-small-zh").join("onnx")).unwrap();
        fs::write(
            explicit
                .join("bge-small-zh")
                .join("onnx")
                .join("model.onnx"),
            b"x",
        )
        .unwrap();
        fs::write(explicit.join("bge-small-zh").join("tokenizer.json"), b"{}").unwrap();
        let registry = registry(Some(explicit), None, 2, Duration::from_secs(60));
        let passage = registry
            .embed("bge-small-zh", &["天气".into()], InputType::Passage)
            .unwrap();
        let query = registry
            .embed("bge-small-zh", &["天气".into()], InputType::Query)
            .unwrap();
        assert_eq!(passage[0].len(), 8);
        assert_ne!(passage, query);
        assert!(registry
            .list_names()
            .iter()
            .any(|name| name == "bge-small-zh"));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn registry_evicts_and_reaps_idle_models() {
        let registry = registry(None, None, 1, Duration::from_millis(20));
        registry
            .embed("bge-small-en", &["a".into()], InputType::Passage)
            .unwrap();
        registry
            .embed("bge-large-zh", &["b".into()], InputType::Passage)
            .unwrap();
        let names: Vec<_> = registry
            .residents()
            .into_iter()
            .map(|item| item.name)
            .collect();
        assert_eq!(names, vec!["bge-large-zh".to_owned()]);
        std::thread::sleep(Duration::from_millis(30));
        registry.reap();
        assert!(registry.residents().is_empty());
    }
}
