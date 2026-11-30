use poem::error::ResponseError;
use poem::http::StatusCode;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid request: {0}")]
    Invalid(String),
    #[error("payload too large")]
    TooLarge,
    #[error("busy")]
    Busy,
    #[error("model not found: {0}")]
    NotFound(String),
    #[error("{0}")]
    Inference(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

impl ResponseError for Error {
    fn status(&self) -> StatusCode {
        match self {
            Error::Invalid(_) => StatusCode::BAD_REQUEST,
            Error::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Error::Busy => StatusCode::TOO_MANY_REQUESTS,
            Error::NotFound(_) => StatusCode::NOT_FOUND,
            Error::Inference(_) | Error::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}
