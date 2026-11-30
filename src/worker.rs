use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use crate::backend::ModelEngine;
use crate::error::{Error, Result};

enum Job {
    Embed {
        texts: Vec<String>,
        reply: oneshot::Sender<Result<Vec<Vec<f32>>>>,
    },
    Rerank {
        query: String,
        documents: Vec<String>,
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    Shutdown,
}

pub struct Worker {
    tx: SyncSender<Job>,
    closed: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub fn spawn(
        mut engine: Box<dyn ModelEngine>,
        max_batch: usize,
        window: Duration,
        queue_capacity: usize,
    ) -> Self {
        let (tx, rx) = sync_channel(queue_capacity.max(1));
        let closed = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&closed);
        let thread =
            thread::spawn(move || run_loop(engine.as_mut(), rx, flag, max_batch.max(1), window));
        Self {
            tx,
            closed,
            thread: Some(thread),
        }
    }

    pub fn embed(&self, texts: Vec<String>) -> Result<oneshot::Receiver<Result<Vec<Vec<f32>>>>> {
        let (reply, rx) = oneshot::channel();
        self.send(Job::Embed { texts, reply })?;
        Ok(rx)
    }

    pub fn rerank(
        &self,
        query: String,
        documents: Vec<String>,
    ) -> Result<oneshot::Receiver<Result<Vec<f32>>>> {
        let (reply, rx) = oneshot::channel();
        self.send(Job::Rerank {
            query,
            documents,
            reply,
        })?;
        Ok(rx)
    }

    pub fn shutdown(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        let _ = self.tx.send(Job::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    fn send(&self, job: Job) -> Result<()> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(Error::Busy);
        }
        match self.tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                tracing::warn!("worker queue full");
                Err(Error::Busy)
            }
            Err(TrySendError::Disconnected(_)) => {
                tracing::error!("worker stopped");
                Err(Error::Inference("worker stopped".into()))
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.shutdown();
        }
    }
}

fn run_loop(
    engine: &mut dyn ModelEngine,
    rx: Receiver<Job>,
    closed: Arc<AtomicBool>,
    max_batch: usize,
    window: Duration,
) {
    loop {
        if closed.load(Ordering::SeqCst) {
            break;
        }
        let first = match rx.recv() {
            Ok(Job::Shutdown) | Err(_) => break,
            Ok(job) => job,
        };
        let mut embeds = Vec::new();
        let mut rest = Vec::new();
        match first {
            Job::Embed { texts, reply } => embeds.push((texts, reply)),
            Job::Shutdown => break,
            other => rest.push(other),
        }
        if !embeds.is_empty() {
            let deadline = Instant::now() + window;
            while embeds.len() < max_batch {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                match rx.recv_timeout(deadline.saturating_duration_since(now)) {
                    Ok(Job::Embed { texts, reply }) => embeds.push((texts, reply)),
                    Ok(Job::Shutdown) => {
                        rest.push(Job::Shutdown);
                        break;
                    }
                    Ok(job) => {
                        rest.push(job);
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            run_embeds(engine, embeds);
        }
        let mut stop = false;
        for job in rest {
            match job {
                Job::Shutdown => stop = true,
                Job::Embed { texts, reply } => run_embeds(engine, vec![(texts, reply)]),
                Job::Rerank {
                    query,
                    documents,
                    reply,
                } => {
                    let result = engine.rerank(&query, &documents);
                    let _ = reply.send(result);
                }
            }
        }
        if stop {
            break;
        }
    }
}

type EmbedJob = (Vec<String>, oneshot::Sender<Result<Vec<Vec<f32>>>>);

fn run_embeds(engine: &mut dyn ModelEngine, jobs: Vec<EmbedJob>) {
    let mut flat = Vec::new();
    let mut counts = Vec::with_capacity(jobs.len());
    for (texts, _) in &jobs {
        counts.push(texts.len());
        flat.extend(texts.iter().cloned());
    }
    let started = Instant::now();
    let inferred = engine.embed(&flat);
    let elapsed_ms = crate::logging::elapsed_ms(started);
    match &inferred {
        Ok(_) => tracing::debug!(
            jobs = jobs.len(),
            texts = flat.len(),
            elapsed_ms,
            "embed batch"
        ),
        Err(err) => {
            tracing::error!(jobs = jobs.len(), texts = flat.len(), elapsed_ms, error = %err, "embed batch failed");
        }
    }
    let mut offset = 0;
    for ((_, reply), count) in jobs.into_iter().zip(counts) {
        let result = match &inferred {
            Ok(all) => {
                if offset + count > all.len() {
                    tracing::error!(offset, count, total = all.len(), "short embedding batch");
                    Err(Error::Inference("short embedding batch".into()))
                } else {
                    Ok(all[offset..offset + count].to_vec())
                }
            }
            Err(err) => Err(Error::Inference(err.to_string())),
        };
        offset += count;
        let _ = reply.send(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{deterministic_factory, ModelEngine};
    use crate::config::{find_catalog, ModelSource};
    use std::sync::{Condvar, Mutex};

    #[test]
    fn worker_merges_embed_jobs_inside_the_window() {
        let source = ModelSource::Catalog(find_catalog("bge-small-en").unwrap());
        let engine = deterministic_factory(&source, 1).unwrap();
        let worker = Worker::spawn(engine, 8, Duration::from_millis(200), 16);
        let receivers =
            ["alpha", "beta", "gamma"].map(|text| worker.embed(vec![text.into()]).unwrap());
        let vectors: Vec<_> = receivers
            .into_iter()
            .map(|rx| rx.blocking_recv().unwrap().unwrap())
            .collect();
        assert_eq!(vectors.len(), 3);
        assert_ne!(vectors[0], vectors[1]);
        assert_eq!(vectors[0][0].len(), 384);
    }

    struct Gate {
        pair: Arc<(Mutex<bool>, Condvar)>,
    }

    impl ModelEngine for Gate {
        fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let (lock, cv) = &*self.pair;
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

    #[test]
    fn worker_returns_busy_when_the_queue_is_full() {
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let worker = Worker::spawn(
            Box::new(Gate {
                pair: Arc::clone(&pair),
            }),
            1,
            Duration::from_millis(1),
            1,
        );
        let _first = worker.embed(vec!["hold".into()]).unwrap();
        thread::sleep(Duration::from_millis(20));
        let _queued = worker.embed(vec!["queued".into()]).unwrap();
        let busy = worker.embed(vec!["overflow".into()]);
        assert!(matches!(busy, Err(Error::Busy)));
        {
            let (lock, cv) = &*pair;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
    }
}
