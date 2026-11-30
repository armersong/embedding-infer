use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use crate::config::InputType;

#[derive(Debug)]
pub struct EmbedCache {
    inner: Mutex<Inner>,
}

#[derive(Debug)]
struct Inner {
    cap: usize,
    map: HashMap<String, Vec<f32>>,
    order: VecDeque<String>,
}

impl EmbedCache {
    pub fn new(cap: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                cap,
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    pub fn get(&self, key: &str) -> Option<Vec<f32>> {
        let mut inner = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        if inner.cap == 0 || !inner.map.contains_key(key) {
            return None;
        }
        if let Some(pos) = inner.order.iter().position(|item| item == key) {
            if let Some(item) = inner.order.remove(pos) {
                inner.order.push_back(item);
            }
        }
        inner.map.get(key).cloned()
    }

    pub fn insert(&self, key: String, value: Vec<f32>) {
        let mut inner = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        if inner.cap == 0 {
            return;
        }
        if inner.map.contains_key(&key) {
            inner.map.insert(key.clone(), value);
            if let Some(pos) = inner.order.iter().position(|item| item == &key) {
                if let Some(item) = inner.order.remove(pos) {
                    inner.order.push_back(item);
                }
            }
            return;
        }
        while inner.order.len() >= inner.cap {
            if let Some(old) = inner.order.pop_front() {
                inner.map.remove(&old);
            } else {
                break;
            }
        }
        inner.order.push_back(key.clone());
        inner.map.insert(key, value);
    }
}

pub fn cache_key(model: &str, input_type: InputType, text: &str) -> String {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    model.hash(&mut hasher);
    input_type.hash(&mut hasher);
    text.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_evicts_least_recent_and_refreshes_on_get() {
        let cache = EmbedCache::new(2);
        cache.insert("a".into(), vec![1.0]);
        cache.insert("b".into(), vec![2.0]);
        assert_eq!(cache.get("a").unwrap(), vec![1.0]);
        cache.insert("c".into(), vec![3.0]);
        assert!(cache.get("b").is_none());
        assert_eq!(cache.get("a").unwrap(), vec![1.0]);
        assert_eq!(cache.get("c").unwrap(), vec![3.0]);
    }

    #[test]
    fn cache_key_changes_with_model_and_input_type() {
        let query = cache_key("bge-small-zh", InputType::Query, "天气");
        let passage = cache_key("bge-small-zh", InputType::Passage, "天气");
        let other = cache_key("bge-small-en", InputType::Query, "天气");
        assert_ne!(query, passage);
        assert_ne!(query, other);
    }
}
