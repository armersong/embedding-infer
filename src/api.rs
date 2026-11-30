use serde::{Deserialize, Serialize};

use crate::config::InputType;
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

impl EncodingFormat {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "float" => Some(Self::Float),
            "base64" => Some(Self::Base64),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    One(String),
    Many(Vec<String>),
}

impl Default for EmbeddingInput {
    fn default() -> Self {
        Self::Many(Vec::new())
    }
}

impl EmbeddingInput {
    pub fn into_texts(self, max_inputs: usize, max_input_bytes: usize) -> Result<Vec<String>> {
        let texts = match self {
            Self::One(text) => vec![text],
            Self::Many(texts) => texts,
        };
        check_texts(&texts, max_inputs, max_input_bytes)?;
        Ok(texts)
    }
}

pub fn check_texts(texts: &[String], max_inputs: usize, max_input_bytes: usize) -> Result<()> {
    if texts.is_empty() {
        return Err(Error::Invalid("input is empty".into()));
    }
    if texts.len() > max_inputs {
        return Err(Error::TooLarge);
    }
    if texts.iter().any(|text| text.len() > max_input_bytes) {
        return Err(Error::TooLarge);
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    #[serde(default)]
    pub input: EmbeddingInput,
    #[serde(default = "default_format")]
    pub encoding_format: String,
    pub dimensions: Option<usize>,
    pub input_type: Option<String>,
}

fn default_format() -> String {
    "float".into()
}

impl EmbeddingRequest {
    pub fn format(&self) -> Result<EncodingFormat> {
        EncodingFormat::parse(&self.encoding_format).ok_or_else(|| {
            Error::Invalid(format!("unknown encoding_format {}", self.encoding_format))
        })
    }

    pub fn input_type(&self) -> Result<InputType> {
        match &self.input_type {
            None => Ok(InputType::Passage),
            Some(value) => InputType::parse(value)
                .ok_or_else(|| Error::Invalid(format!("unknown input_type {value}"))),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum EmbeddingValue {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Clone, Debug, Serialize)]
pub struct EmbeddingDatum {
    pub object: &'static str,
    pub index: usize,
    pub embedding: EmbeddingValue,
}

#[derive(Clone, Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingDatum>,
    pub model: String,
    pub usage: Usage,
}

pub fn usage_of(texts: &[&str]) -> Usage {
    let prompt_tokens = texts.iter().map(|text| text.chars().count()).sum();
    Usage {
        prompt_tokens,
        total_tokens: prompt_tokens,
    }
}

pub fn fit_dimensions(mut values: Vec<f32>, dimensions: Option<usize>) -> Result<Vec<f32>> {
    if let Some(dim) = dimensions {
        if dim == 0 || dim > values.len() {
            return Err(Error::Invalid(format!("dimensions {dim} is out of range")));
        }
        values.truncate(dim);
    }
    l2_normalize(&mut values);
    Ok(values)
}

pub fn l2_normalize(values: &mut [f32]) {
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let norm = sum.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return;
    }
    for value in values {
        *value /= norm;
    }
}

pub fn encode_embedding(values: Vec<f32>, format: EncodingFormat) -> EmbeddingValue {
    match format {
        EncodingFormat::Float => EmbeddingValue::Float(values),
        EncodingFormat::Base64 => EmbeddingValue::Base64(f32s_to_base64(&values)),
    }
}

pub fn build_embedding_response(
    model: String,
    texts: &[String],
    vectors: Vec<Vec<f32>>,
    format: EncodingFormat,
    dimensions: Option<usize>,
) -> Result<EmbeddingResponse> {
    if vectors.len() != texts.len() {
        return Err(Error::Inference("embedding count mismatch".into()));
    }
    let mut data = Vec::with_capacity(vectors.len());
    for (index, vector) in vectors.into_iter().enumerate() {
        let fitted = fit_dimensions(vector, dimensions)?;
        data.push(EmbeddingDatum {
            object: "embedding",
            index,
            embedding: encode_embedding(fitted, format),
        });
    }
    let borrowed: Vec<&str> = texts.iter().map(String::as_str).collect();
    Ok(EmbeddingResponse {
        object: "list",
        data,
        model,
        usage: usage_of(&borrowed),
    })
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum DocumentInput {
    Text(String),
    Object { text: String },
}

impl DocumentInput {
    pub fn into_text(self) -> String {
        match self {
            Self::Text(text) => text,
            Self::Object { text } => text,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<DocumentInput>,
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct RerankDocument {
    pub text: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RerankHit {
    pub index: usize,
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocument>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RerankResponse {
    pub results: Vec<RerankHit>,
}

pub fn build_rerank_response(
    scores: Vec<f32>,
    documents: &[String],
    top_n: Option<usize>,
    return_documents: bool,
) -> Result<RerankResponse> {
    if scores.len() != documents.len() {
        return Err(Error::Inference("rerank count mismatch".into()));
    }
    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(limit) = top_n {
        ranked.truncate(limit);
    }
    let results = ranked
        .into_iter()
        .map(|(index, relevance_score)| RerankHit {
            document: return_documents.then(|| RerankDocument {
                text: documents[index].clone(),
            }),
            index,
            relevance_score,
        })
        .collect();
    Ok(RerankResponse { results })
}

#[derive(Debug, Deserialize)]
pub struct OllamaEmbedRequest {
    pub model: String,
    pub input: EmbeddingInput,
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaEmbedResponse {
    pub model: String,
    pub embeddings: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

pub fn model_list(ids: impl IntoIterator<Item = String>) -> ModelList {
    ModelList {
        object: "list",
        data: ids
            .into_iter()
            .map(|id| ModelCard {
                id,
                object: "model",
                owned_by: "local",
            })
            .collect(),
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaTag {
    pub name: String,
    pub model: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaTags {
    pub models: Vec<OllamaTag>,
}

pub fn ollama_tags(ids: impl IntoIterator<Item = String>) -> OllamaTags {
    OllamaTags {
        models: ids
            .into_iter()
            .map(|name| OllamaTag {
                model: name.clone(),
                name,
            })
            .collect(),
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaProcess {
    pub name: String,
    pub size: u64,
    pub expires_at: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct OllamaPs {
    pub models: Vec<OllamaProcess>,
}

pub fn f32s_to_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    encode_base64(&bytes)
}

pub fn base64_to_f32s(text: &str) -> Result<Vec<f32>> {
    let bytes = decode_base64(text)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::Invalid(
            "base64 payload is not float32 aligned".into(),
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    let mut index = 0;
    while index + 3 <= bytes.len() {
        let n = ((bytes[index] as u32) << 16)
            | ((bytes[index + 1] as u32) << 8)
            | bytes[index + 2] as u32;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        index += 3;
    }
    let rest = bytes.len() - index;
    if rest == 1 {
        let n = (bytes[index] as u32) << 16;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rest == 2 {
        let n = ((bytes[index] as u32) << 16) | ((bytes[index + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

fn decode_base64(text: &str) -> Result<Vec<u8>> {
    fn value(byte: u8) -> Result<u8> {
        match byte {
            b'A'..=b'Z' => Ok(byte - b'A'),
            b'a'..=b'z' => Ok(byte - b'a' + 26),
            b'0'..=b'9' => Ok(byte - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(Error::Invalid("invalid base64".into())),
        }
    }
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::Invalid("invalid base64 length".into()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let pad = chunk.iter().rev().take_while(|byte| **byte == b'=').count();
        if pad > 2 {
            return Err(Error::Invalid("invalid base64 padding".into()));
        }
        let a = value(chunk[0])?;
        let b = value(chunk[1])?;
        let c = if pad == 2 { 0 } else { value(chunk[2])? };
        let d = if pad >= 1 { 0 } else { value(chunk[3])? };
        let n = ((a as u32) << 18) | ((b as u32) << 12) | ((c as u32) << 6) | d as u32;
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_embedding_base64_and_dimensions() {
        let request: EmbeddingRequest = serde_json::from_str(
            r#"{"model":"bge-small-en","input":["a","bb"],"encoding_format":"base64","dimensions":2,"input_type":"query"}"#,
        )
        .unwrap();
        assert_eq!(request.format().unwrap(), EncodingFormat::Base64);
        assert_eq!(request.input_type().unwrap(), InputType::Query);
        let texts = request.input.into_texts(8, 32).unwrap();
        let response = build_embedding_response(
            request.model,
            &texts,
            vec![vec![3.0, 4.0, 0.0], vec![0.0, 0.0, 5.0]],
            EncodingFormat::Base64,
            Some(2),
        )
        .unwrap();
        assert_eq!(response.usage.prompt_tokens, 3);
        let EmbeddingValue::Base64(encoded) = &response.data[0].embedding else {
            panic!("expected base64");
        };
        let decoded = base64_to_f32s(encoded).unwrap();
        assert_eq!(decoded.len(), 2);
        let norm = decoded[0] * decoded[0] + decoded[1] * decoded[1];
        assert!((norm - 1.0).abs() < 1e-5);
        let zeros = fit_dimensions(vec![0.0, 0.0], None).unwrap();
        assert!(zeros.iter().all(|value| value.is_finite()));
        assert!(fit_dimensions(vec![1.0], Some(2)).is_err());
    }

    #[test]
    fn api_rejects_oversized_input_and_ranks_documents() {
        let err = EmbeddingInput::Many(vec!["x".into(), "y".into()])
            .into_texts(1, 8)
            .unwrap_err();
        assert!(matches!(err, Error::TooLarge));
        let huge = "a".repeat(9);
        let err = EmbeddingInput::One(huge).into_texts(4, 8).unwrap_err();
        assert!(matches!(err, Error::TooLarge));
        let docs = vec!["low".into(), "high".into()];
        let ranked = build_rerank_response(vec![0.1, 0.9], &docs, Some(1), true).unwrap();
        assert_eq!(ranked.results.len(), 1);
        assert_eq!(ranked.results[0].index, 1);
        assert_eq!(ranked.results[0].document.as_ref().unwrap().text, "high");
    }

    #[test]
    fn api_model_lists_keep_ids() {
        let openai = model_list(["bge-small-zh".into()]);
        let json = serde_json::to_value(&openai).unwrap();
        assert_eq!(json["data"][0]["id"], "bge-small-zh");
        assert_eq!(json["data"][0]["object"], "model");
        let tags = ollama_tags(["bge-m3".into()]);
        assert_eq!(tags.models[0].name, "bge-m3");
    }
}
