//! Native still-image processor and its borrowed sources and destinations.
use super::{
    ExecuteLocal, LocalRequest, MediaInfo, MediaProfile, ProbeMedia, RenderImage, ValidateMedia,
    image::invalid, still, still_codec,
};
use crate::RathError;
use std::{
    fmt,
    path::{Path, PathBuf},
};

/// Source of encoded PNG, JPEG, or WebP bytes. The signature selects the decoder.
#[derive(Clone, Copy)]
pub enum ImageInput<'a> {
    /// Read a local file when the request executes.
    File(&'a Path),
    /// Decode these bytes in memory.
    Buffer(&'a [u8]),
}
impl fmt::Debug for ImageInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Buffer(b) => f.debug_struct("Buffer").field("len", &b.len()).finish(),
        }
    }
}
impl<'a> From<&'a Path> for ImageInput<'a> {
    fn from(p: &'a Path) -> Self {
        Self::File(p)
    }
}
impl<'a> From<&'a PathBuf> for ImageInput<'a> {
    fn from(p: &'a PathBuf) -> Self {
        Self::File(p)
    }
}
impl<'a> From<&'a [u8]> for ImageInput<'a> {
    fn from(b: &'a [u8]) -> Self {
        Self::Buffer(b)
    }
}
impl<'a> From<&'a Vec<u8>> for ImageInput<'a> {
    fn from(b: &'a Vec<u8>) -> Self {
        Self::Buffer(b)
    }
}
impl<'a, const N: usize> From<&'a [u8; N]> for ImageInput<'a> {
    fn from(b: &'a [u8; N]) -> Self {
        Self::Buffer(b)
    }
}

/// Publication destination. Failed requests preserve the original destination.
pub enum ImageOutput<'a> {
    /// Publish a new file using create-new semantics.
    File(&'a Path),
    /// Replace the vector only after the encoded image passes verification.
    Buffer(&'a mut Vec<u8>),
}
impl fmt::Debug for ImageOutput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(p) => f.debug_tuple("File").field(p).finish(),
            Self::Buffer(b) => f.debug_struct("Buffer").field("len", &b.len()).finish(),
        }
    }
}
impl<'a> From<&'a Path> for ImageOutput<'a> {
    fn from(p: &'a Path) -> Self {
        Self::File(p)
    }
}
impl<'a> From<&'a PathBuf> for ImageOutput<'a> {
    fn from(p: &'a PathBuf) -> Self {
        Self::File(p)
    }
}
impl<'a> From<&'a mut Vec<u8>> for ImageOutput<'a> {
    fn from(b: &'a mut Vec<u8>) -> Self {
        Self::Buffer(b)
    }
}

/// Output encoding. PNG and lossless WebP retain alpha.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageEncoding {
    /// Eight-bit RGBA PNG.
    #[default]
    Png,
    /// JPEG with alpha composited onto white.
    Jpeg {
        /// Quality from 1 through 100.
        quality: u8,
    },
    /// Lossless eight-bit RGBA WebP.
    WebP,
}

/// Stateless native still-image executor. Construction needs no tools, discovery, or installation.
#[derive(Debug, Default, Copy, Clone)]
pub struct ImageProcessor;
impl ImageProcessor {
    /// Constructs a processor ready to execute native image requests.
    pub fn new() -> Self {
        Self
    }
    /// Runs a typed still operation and returns its verified output or structured diagnostic.
    pub async fn execute<R: LocalRequest>(&self, request: R) -> Result<R::Output, RathError>
    where
        Self: ExecuteLocal<R>,
    {
        ExecuteLocal::execute(self, request).await
    }
}
impl ExecuteLocal<RenderImage<'_>> for ImageProcessor {
    async fn execute(&self, request: RenderImage<'_>) -> Result<(), RathError> {
        still::render(None, request).await
    }
}
impl ExecuteLocal<ProbeMedia<'_>> for ImageProcessor {
    async fn execute(&self, request: ProbeMedia<'_>) -> Result<MediaInfo, RathError> {
        still_codec::probe(request.input).await?.ok_or_else(|| {
            super::LocalMediaDiagnostic::new(
                super::LocalStage::Probe,
                super::LocalIssue::InvalidMedia,
            )
            .error("probe_media", "expected PNG, JPEG, or WebP content")
        })
    }
}
impl ExecuteLocal<ValidateMedia<'_>> for ImageProcessor {
    async fn execute(&self, request: ValidateMedia<'_>) -> Result<(), RathError> {
        if !matches!(request.expected, MediaProfile::Image | MediaProfile::Png) {
            return Err(invalid(
                "validate_media",
                "ImageProcessor accepts Image and Png profiles",
            ));
        }
        still_codec::validate("validate_media", request.input, request.expected).await
    }
}
