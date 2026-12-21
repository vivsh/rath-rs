//! Configurable voice registration through WaveSpeed's ordinary queued transport.
use super::{Backend, request};
use crate::audio::{
    voice::Voice,
    voice_clone::{VoiceCloneBackend, VoiceCloneClient, VoiceCloneOptions, VoiceCloneRequest},
};
use crate::catalog::{VoiceCloneMapping, VoiceCloneResult, VoiceSampleEncoding};
use crate::{JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError, Submission};
use ::http::HeaderMap;
use serde_json::{Value, json};
use std::sync::Arc;

const CLONE: &str = "voice cloning";

pub(in crate::providers) fn clone_voice(
    url: &ModelUrl,
    options: VoiceCloneOptions,
) -> Result<VoiceCloneClient, RathError> {
    let binding = url
        .protocol_binding()
        .ok_or_else(|| RathError::unsupported(Provider::WaveSpeed, CLONE))?;
    let mapping = binding.voice_clone()?;
    if mapping.sample_encoding != VoiceSampleEncoding::Https
        || matches!(mapping.result, VoiceCloneResult::Embedding { .. })
    {
        return Err(RathError::unsupported(
            Provider::WaveSpeed,
            "selected voice clone transport contract",
        ));
    }
    Ok(VoiceCloneClient::from_backend(Backend::new(
        url,
        options.provider_config,
        Arc::new(()),
        CLONE,
    )?))
}

impl Backend<()> {
    fn clone_mapping(&self) -> Result<&VoiceCloneMapping, RathError> {
        self.protocol_binding
            .as_ref()
            .ok_or_else(|| request::invalid("missing clone mapping"))?
            .voice_clone()
    }

    fn clone_fields(
        &self,
        request: &VoiceCloneRequest,
    ) -> Result<(Value, Option<String>), RathError> {
        let mapping = self.clone_mapping()?;
        let (mut payload, name) = mapping.fields(self.defaults.as_ref(), request)?;
        if name.as_ref().is_some_and(|id| id.contains(&self.key)) {
            return Err(request::invalid("clone identity contains a credential"));
        }
        if let Some(renderer) = mapping.preview.as_ref().and_then(|p| p.renderer.as_deref()) {
            payload.insert("model".into(), json!(renderer));
        }
        Ok((Value::Object(payload), name))
    }
}

impl VoiceCloneBackend for Backend<()> {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        self.clone_fields(request)
            .map(drop)
            .map_err(|error| self.error(CLONE, error))
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &VoiceCloneRequest) -> Result<Submission<Voice>, RathError> {
        self.submit_with_headers(request, &HeaderMap::new()).await
    }

    async fn submit_with_headers(
        &self,
        request: &VoiceCloneRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<Voice>, RathError> {
        let (fields, name) = self
            .clone_fields(request)
            .map_err(|error| self.error(CLONE, error))?;
        let voice_id = if matches!(
            self.clone_mapping()?.result,
            VoiceCloneResult::CallerId { .. }
        ) {
            name
        } else {
            None
        };
        let (id, _) = self
            .submit_job(fields, request.webhook_url.as_deref(), headers, CLONE)
            .await?;
        self.receipt(
            id,
            JobOperation::VoiceClone {
                transcript: None,
                voice_id,
            },
        )
        .map(Submission::Queued)
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        self.poll_with_headers(receipt, &HeaderMap::new()).await
    }

    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<Voice>, RathError> {
        self.validate_receipt(
            receipt,
            &JobOperation::VoiceClone {
                transcript: None,
                voice_id: None,
            },
            CLONE,
        )?;
        let mapping = self.clone_mapping()?;
        let JobOperation::VoiceClone { voice_id, .. } = &receipt.operation else {
            return Err(request::invalid("invalid saved clone receipt"));
        };
        let id = if matches!(mapping.result, VoiceCloneResult::CallerId { .. }) {
            Some(
                voice_id
                    .as_deref()
                    .filter(|id| {
                        mapping.name.as_ref().is_some_and(|n| n.accepts(id))
                            && !id.contains(&self.key)
                    })
                    .ok_or_else(|| {
                        self.error(
                            CLONE,
                            request::invalid("missing or invalid saved clone identity"),
                        )
                    })?,
            )
        } else {
            None
        };
        self.read_decoded(&receipt.id, headers, CLONE, |raw| {
            let voice_id = match &mapping.result {
                VoiceCloneResult::Id { field } => field
                    .read(raw)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty() && !s.contains(&self.key))
                    .ok_or_else(|| {
                        RathError::invalid("missing or invalid returned voice ID", raw)
                    })?,
                VoiceCloneResult::CallerId { preview, echo } => {
                    let id = id.ok_or_else(|| request::invalid("missing saved clone identity"))?;
                    let output = preview
                        .project(raw, "audio/", "audio/mpeg", &self.key)?
                        .ok_or_else(|| {
                            RathError::invalid("missing clone preview projection", raw)
                        })?;
                    if output.len() != 1
                        || echo
                            .as_ref()
                            .and_then(|field| field.read(raw))
                            .is_some_and(|v| v.as_str() != Some(id))
                    {
                        return Err(RathError::invalid(
                            "clone did not confirm one matching preview",
                            raw,
                        ));
                    }
                    id
                }
                VoiceCloneResult::Embedding { .. } => {
                    return Err(RathError::unsupported(
                        Provider::WaveSpeed,
                        "embedding clone result",
                    ));
                }
            };
            Ok(Voice::id(&mapping.scope, voice_id))
        })
        .await
    }
}
