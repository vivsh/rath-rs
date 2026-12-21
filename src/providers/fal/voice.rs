//! Fal voice design, cloning and synthesis identity mapping.
use crate::audio::voice_clone::VoiceCloneBackend;
use crate::audio::voice_design::VoiceDesignBackend;

use base64::{Engine as _, engine::general_purpose::STANDARD};

use super::{FalClient, queue};
use crate::audio::{
    voice::{Voice, VoiceData, VoiceSample, invalid},
    voice_clone::{VoiceCloneClient, VoiceCloneOptions, VoiceCloneRequest},
    voice_design::{
        VoiceDesignClient, VoiceDesignOptions, VoiceDesignRequest, VoiceDesignResponse,
        VoicePreview,
    },
};
use crate::core::{Provider, RathError, error::http};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};
use serde_json::Value;

#[cfg(test)]
pub(super) const SPEECH: &str = "fal-voice/speech";

use crate::catalog::{
    VoiceCloneMapping, VoiceCloneResult, VoiceDesignMapping, VoiceDesignResult, VoiceSampleEncoding,
};
use crate::core::media::File;

/// Opens a configured queued voice design endpoint.
pub(crate) fn new_design(
    url: &crate::core::ModelUrl,
    options: VoiceDesignOptions,
) -> Result<VoiceDesignClient, RathError> {
    let binding = url
        .protocol_binding()
        .ok_or_else(|| RathError::unsupported(Provider::Fal, "voice design mapping"))?;
    let mapping = binding.voice_design()?;
    if !matches!(mapping.result, VoiceDesignResult::File { .. }) {
        return Err(RathError::unsupported(
            Provider::Fal,
            "native voice registration previews",
        ));
    }
    Ok(VoiceDesignClient::from_backend(super::audio::audio_client(
        url,
        options.provider_config,
    )?))
}

/// Opens a configured queued voice clone endpoint.
pub(crate) fn new_clone(
    url: &crate::core::ModelUrl,
    options: VoiceCloneOptions,
) -> Result<VoiceCloneClient, RathError> {
    let binding = url
        .protocol_binding()
        .ok_or_else(|| RathError::unsupported(Provider::Fal, "voice clone mapping"))?;
    let mapping = binding.voice_clone()?;
    if mapping.sample_encoding == VoiceSampleEncoding::Multipart
        || mapping
            .preview
            .as_ref()
            .is_some_and(|p| p.renderer.is_some())
    {
        return Err(RathError::unsupported(
            Provider::Fal,
            "selected clone input protocol",
        ));
    }
    Ok(VoiceCloneClient::from_backend(super::audio::audio_client(
        url,
        options.provider_config,
    )?))
}

impl FalClient<()> {
    fn voice_design_mapping(&self) -> Result<&VoiceDesignMapping, RathError> {
        self.protocol_binding
            .as_ref()
            .ok_or_else(|| invalid("missing voice design mapping"))?
            .voice_design()
    }

    fn voice_clone_mapping(&self) -> Result<&VoiceCloneMapping, RathError> {
        self.protocol_binding
            .as_ref()
            .ok_or_else(|| invalid("missing voice clone mapping"))?
            .voice_clone()
    }
}

impl VoiceDesignBackend for FalClient<()> {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        self.voice_design_mapping()?.validate_request(request)
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        VoiceDesignBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }

    async fn submit_with_headers(
        &self,
        request: &VoiceDesignRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        let payload = self
            .voice_design_mapping()?
            .fields(self.provider_config.as_ref(), request)?;
        queue::submit(
            self,
            headers,
            JobOperation::VoiceDesign {
                transcript: Some(request.text.clone()),
            },
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }

    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        VoiceDesignBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }

    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        let JobOperation::VoiceDesign {
            transcript: Some(text),
            ..
        } = &job.operation
        else {
            return Err(invalid("missing design transcript"));
        };
        let mapping = self.voice_design_mapping()?;
        let VoiceDesignResult::File { file: projection } = &mapping.result else {
            return Err(invalid("invalid queued voice design result mapping"));
        };
        queue::poll(self, headers, job, &job.operation, Ok)
            .await?
            .finish(|raw| async move {
                let files = projection
                    .project(&raw, "audio/", "audio/mpeg", &self.api_key)?
                    .ok_or_else(|| {
                        RathError::invalid("missing voice design file projection", &raw)
                    })?;
                let mut previews = Vec::with_capacity(files.len());
                for file in files {
                    let (mime_type, data) = match file {
                        File::Url(url) => {
                            super::audio::download_url(
                                self,
                                url,
                                projection
                                    .hosted_metadata(&raw, url)
                                    .unwrap_or(&Value::Null),
                                &raw,
                            )
                            .await?
                        }
                        File::Inline { mime, data } => (
                            mime.to_owned(),
                            STANDARD.decode(data).map_err(|e| {
                                RathError::invalid("invalid design preview base64", &raw)
                                    .with_source(RathError::from_native_error(
                                        crate::ErrorKind::Deserialize,
                                        &e,
                                    ))
                            })?,
                        ),
                    };
                    previews.push(VoicePreview {
                        sample: VoiceSample::new(crate::audio::generation::AudioData::Bytes {
                            mime_type,
                            data,
                        })
                        .with_transcript(text.clone()),
                        scope: mapping.scope.clone(),
                        registration_token: None,
                    });
                }
                Ok(VoiceDesignResponse::new(previews)
                    .with_provider(Provider::Fal)
                    .with_provider_request_id(&job.id)
                    .with_raw_metadata(raw))
            })
            .await
    }
}

impl VoiceCloneBackend for FalClient<()> {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        self.voice_clone_mapping()?
            .validate_request(self.provider_config.as_ref(), request)
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &VoiceCloneRequest) -> Result<Submission<Voice>, RathError> {
        VoiceCloneBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }

    async fn submit_with_headers(
        &self,
        request: &VoiceCloneRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<Voice>, RathError> {
        let mapping = self.voice_clone_mapping()?;
        let (payload, name) = mapping.fields(self.provider_config.as_ref(), request)?;
        let voice_id = if matches!(mapping.result, VoiceCloneResult::CallerId { .. }) {
            name
        } else {
            None
        };
        if voice_id
            .as_ref()
            .is_some_and(|id| id.contains(&self.api_key))
        {
            return Err(invalid("voice ID contains a credential"));
        }
        queue::submit(
            self,
            headers,
            JobOperation::VoiceClone {
                transcript: request
                    .samples
                    .first()
                    .and_then(|sample| sample.transcript.clone()),
                voice_id,
            },
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }

    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        VoiceCloneBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }

    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<Voice>, RathError> {
        let JobOperation::VoiceClone {
            transcript,
            voice_id,
        } = &job.operation
        else {
            return Err(invalid("expected voice clone receipt"));
        };
        let mapping = self.voice_clone_mapping()?;
        match &mapping.result {
            VoiceCloneResult::Id { field } => {
                queue::poll(self, headers, job, &job.operation, |raw| {
                    let id = field
                        .read(&raw)
                        .and_then(Value::as_str)
                        .filter(|id| !id.trim().is_empty() && !id.contains(&self.api_key))
                        .ok_or_else(|| {
                            RathError::invalid("missing or invalid returned voice ID", &raw)
                        })?;
                    Ok(Voice::id(&mapping.scope, id))
                })
                .await
            }
            VoiceCloneResult::Embedding { url, format } => {
                if mapping.transcript_field.is_some() && transcript.is_none() {
                    return Err(invalid("missing clone transcript"));
                }
                queue::poll(self, headers, job, &job.operation, |raw| {
                    let url = url
                        .read(&raw)
                        .and_then(Value::as_str)
                        .filter(|url| !url.contains(&self.api_key))
                        .ok_or_else(|| RathError::invalid("missing speaker embedding URL", &raw))?;
                    queue::parse_url(url, "speaker embedding URL")
                })
                .await?
                .finish(|url| async move {
                    Ok(Voice {
                        scope: mapping.scope.clone(),
                        data: VoiceData::Embedding {
                            format: format.clone(),
                            data: download(self, url).await?,
                            reference_text: transcript.clone(),
                        },
                    })
                })
                .await
            }
            VoiceCloneResult::CallerId { preview, echo } => {
                let id = voice_id
                    .as_deref()
                    .filter(|id| {
                        mapping.name.as_ref().is_some_and(|n| n.accepts(id))
                            && !id.contains(&self.api_key)
                    })
                    .ok_or_else(|| invalid("missing or invalid saved clone identity"))?;
                queue::poll(self, headers, job, &job.operation, |raw| {
                    let files = preview
                        .project(&raw, "audio/", "audio/mpeg", &self.api_key)?
                        .ok_or_else(|| RathError::invalid("missing clone preview", &raw))?;
                    if files.len() != 1
                        || echo
                            .as_ref()
                            .and_then(|field| field.read(&raw))
                            .is_some_and(|v| v.as_str() != Some(id))
                    {
                        return Err(RathError::invalid(
                            "clone did not confirm the requested voice",
                            &raw,
                        ));
                    }
                    Ok(Voice::id(&mapping.scope, id))
                })
                .await
            }
        }
    }
}

/// Downloads opaque model data without credentials, rejecting empty or non-binary responses.
async fn download(client: &FalClient<()>, url: reqwest::Url) -> Result<Vec<u8>, RathError> {
    let response = http::send(
        client.http.get(url),
        Provider::Fal,
        "embedding download",
        &[&client.api_key],
    )
    .await?;
    let mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .split(';')
        .next()
        .unwrap_or_default()
        .to_owned();
    http::read_checked(
        response,
        Provider::Fal,
        "embedding download",
        &[&client.api_key],
        |bytes| {
            if bytes.is_empty()
                || !matches!(
                    mime.as_str(),
                    "application/octet-stream" | "application/x-safetensors"
                )
            {
                return Err(queue::failed("speaker embedding bytes"));
            }
            Ok(())
        },
    )
    .await
}
