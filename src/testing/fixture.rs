//! Prerecorded media shared by remote responses and local file publication.
use super::scenario::mismatch;
use crate::{
    RathError,
    audio::{
        generation::{AudioData, AudioResponse},
        speech::SpeechResponse,
    },
    images::{ImageData, ImageResponse},
    video::{VideoData, VideoResponse},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::path::{Path, PathBuf};

/// A caller-owned prerecorded fixture. File contents are read when needed.
#[derive(Debug)]
pub enum Fixture {
    /// Read the file when the fixture is used.
    File(PathBuf),
    /// Encoded bytes without a media type, for local publication.
    Bytes(Vec<u8>),
    /// Encoded media bytes with an explicit MIME type.
    Encoded {
        /// Parameter-free MIME type.
        mime_type: String,
        /// Complete encoded media.
        bytes: Vec<u8>,
    },
}

impl Fixture {
    /// Selects a prerecorded file.
    pub fn file(path: impl Into<PathBuf>) -> Self {
        Self::File(path.into())
    }

    /// Supplies bytes for local publication.
    pub fn bytes(bytes: impl Into<Vec<u8>>) -> Self {
        Self::Bytes(bytes.into())
    }

    /// Supplies typed encoded bytes for a remote response or local publication.
    pub fn encoded(mime_type: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        Self::Encoded {
            mime_type: mime_type.into(),
            bytes: bytes.into(),
        }
    }

    /// Reads a single image response. Files use the MIME type of their extension.
    pub async fn image(self) -> Result<ImageResponse, RathError> {
        let (mime_type, bytes) = self.media("image/").await?;
        Ok(ImageResponse::new(vec![ImageData::Base64 {
            mime_type,
            data: STANDARD.encode(bytes),
        }]))
    }

    /// Reads a single video response.
    pub async fn video(self) -> Result<VideoResponse, RathError> {
        let (mime_type, bytes) = self.media("video/").await?;
        Ok(VideoResponse::new(vec![VideoData::Base64 {
            mime_type,
            data: STANDARD.encode(bytes),
        }]))
    }

    /// Reads an encoded audio response (music or sound).
    pub async fn audio(self) -> Result<AudioResponse, RathError> {
        let (mime_type, data) = self.media("audio/").await?;
        Ok(AudioResponse::new(AudioData::Bytes { mime_type, data }))
    }

    /// Reads an encoded speech response.
    pub async fn speech(self) -> Result<SpeechResponse, RathError> {
        let (mime_type, bytes) = self.media("audio/").await?;
        Ok(SpeechResponse::new(mime_type, bytes))
    }

    async fn media(self, category: &str) -> Result<(String, Vec<u8>), RathError> {
        let mime_type = match &self {
            Self::Encoded { mime_type, .. } => mime_type.clone(),
            Self::File(path) => file_mime(path, category)?.into(),
            Self::Bytes(_) => {
                return Err(mismatch(
                    "remote fixture bytes require Fixture::encoded with a MIME type",
                ));
            }
        };
        // Use Rath's media syntax validation; the bytes are already encoded fixtures.
        crate::core::media::validate_mime(&mime_type, category)?;
        let bytes = self.load().await?;
        Ok((mime_type, bytes))
    }

    pub(super) async fn load(self) -> Result<Vec<u8>, RathError> {
        let bytes = match self {
            Self::File(path) => tokio::fs::read(path).await.map_err(fixture_io_error)?,
            Self::Bytes(bytes) | Self::Encoded { bytes, .. } => bytes,
        };
        if bytes.is_empty() {
            return Err(mismatch("mock fixture must be nonempty"));
        }
        Ok(bytes)
    }
}

fn file_mime(path: &Path, category: &str) -> Result<&'static str, RathError> {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "png" => Ok("image/png"),
        "jpg" | "jpeg" => Ok("image/jpeg"),
        "webp" => Ok("image/webp"),
        "gif" => Ok("image/gif"),
        "wav" => Ok("audio/wav"),
        "mp3" => Ok("audio/mpeg"),
        "flac" => Ok("audio/flac"),
        "ogg" => Ok("audio/ogg"),
        "opus" => Ok("audio/opus"),
        "m4a" => Ok("audio/mp4"),
        "aac" => Ok("audio/aac"),
        "mp4" if category == "audio/" => Ok("audio/mp4"),
        "webm" if category == "audio/" => Ok("audio/webm"),
        "mp4" => Ok("video/mp4"),
        "webm" => Ok("video/webm"),
        "mov" => Ok("video/quicktime"),
        _ => Err(mismatch(format!(
            "unsupported mock media fixture extension '{extension}'"
        ))),
    }
}

#[cfg(feature = "local-media")]
fn fixture_io_error(error: std::io::Error) -> RathError {
    crate::processing::diagnostic::io_error(
        "mock_fixture",
        crate::processing::LocalStage::Render,
        error,
    )
}

#[cfg(not(feature = "local-media"))]
fn fixture_io_error(error: std::io::Error) -> RathError {
    RathError::new(crate::ErrorKind::Other, "could not read mock fixture").with_source(
        RathError::from_native_error(crate::ErrorKind::Other, &error),
    )
}
