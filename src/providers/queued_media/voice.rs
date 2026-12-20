//! MiniMax voice registration through WaveSpeed's ordinary queued media transport.
use super::{Backend, request, response};
use crate::audio::{
    generation::AudioData,
    voice::Voice,
    voice_clone::{VoiceCloneBackend, VoiceCloneClient, VoiceCloneOptions, VoiceCloneRequest},
};
use crate::registry::InputFields;
use crate::{
    ErrorKind, JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError, Submission,
};
use ::http::HeaderMap;
use serde_json::{Value, json};
use std::sync::Arc;

const CLONE: &str = "voice cloning";
const SCOPE: &str = "wavespeed/minimax";

pub(in crate::providers) fn clone_voice(
    url: &ModelUrl,
    options: VoiceCloneOptions,
) -> Result<VoiceCloneClient, RathError> {
    if url.model != "minimax/voice-clone" {
        return Err(RathError::unsupported(Provider::WaveSpeed, CLONE));
    }
    Ok(VoiceCloneClient::from_backend(Backend::new(
        url,
        options.provider_config,
        Arc::new(()),
        CLONE,
    )?))
}

fn valid_voice_id(id: &str) -> bool {
    id.len() >= 8
        && id.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        && id.bytes().any(|byte| byte.is_ascii_digit())
}

impl Backend<()> {
    fn clone_fields(&self, request: &VoiceCloneRequest) -> Result<(Value, String), RathError> {
        let [sample] = request.samples.as_slice() else {
            return Err(request::invalid(
                "WaveSpeed MiniMax cloning requires exactly one recording",
            ));
        };
        crate::audio::voice::validate_samples(&request.samples)?;
        let AudioData::Url { url } = sample.audio() else {
            return Err(RathError::unsupported(
                Provider::WaveSpeed,
                "inline voice-clone audio; use rath::wavespeed::upload",
            ));
        };
        if crate::core::media::url(url)?.scheme() != "https" {
            return Err(request::invalid(
                "WaveSpeed cloning requires an HTTPS audio URL",
            ));
        }
        let mut fields =
            InputFields::new(self.defaults.as_ref(), request.provider_config.as_ref())?;
        if let Some(name) = request.name.as_ref() {
            fields.insert("custom_voice_id", json!(name))?;
        }
        let id = fields.get_native("custom_voice_id").and_then(Value::as_str)
            .or(request.name.as_deref())
            .filter(|id| valid_voice_id(id) && !id.contains(&self.key))
            .ok_or_else(|| request::invalid("MiniMax voice ID must have at least eight ASCII letters, digits or hyphens, start with a letter and contain a digit"))?
            .to_owned();
        fields.insert("audio", json!(url))?;
        // Ask for the documented preview, included in the cloning request. It gives the
        // completion decoder a concrete result to check before returning the saved voice ID.
        match fields.get_native("text") {
            Some(value)
                if !value.as_str().is_some_and(|text| {
                    !text.trim().is_empty() && text.chars().count() <= 2000
                }) =>
            {
                return Err(request::invalid(
                    "MiniMax clone preview text must contain 1–2000 characters",
                ));
            }
            Some(_) => {}
            None => fields.insert("text", json!("This is a preview of the cloned voice."))?,
        }

        if let Some(enabled) = request.settings().noise_reduction() {
            request.check_noise_reduction(self.defaults.as_ref(), "need_noise_reduction")?;
            fields.insert("need_noise_reduction", json!(enabled))?;
        }
        // This field selects only the provider's preview renderer. The clone route remains bound
        // by the model URL and native overrides cannot change either role.
        let mut payload = fields.finish()?;
        payload.insert("model".into(), json!("speech-02-hd"));
        Ok((Value::Object(payload), id))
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
        let (fields, voice_id) = self
            .clone_fields(request)
            .map_err(|error| self.error(CLONE, error))?;
        let (id, _) = self
            .submit_job(fields, request.webhook_url.as_deref(), headers, CLONE)
            .await?;
        self.receipt(
            id,
            JobOperation::VoiceClone {
                transcript: None,
                voice_id: Some(voice_id),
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
        let JobOperation::VoiceClone {
            voice_id: Some(id), ..
        } = &receipt.operation
        else {
            return Err(self.error(
                CLONE,
                request::invalid("missing MiniMax custom voice ID in saved clone receipt"),
            ));
        };
        if !valid_voice_id(id) || id.contains(&self.key) {
            return Err(self.error(
                CLONE,
                request::invalid("invalid MiniMax custom voice ID in saved clone receipt"),
            ));
        }
        self.read_decoded(&receipt.id, headers, CLONE, |job| {
            let preview = response::outputs(&job["outputs"], &[&self.key])?;
            if preview.len() != 1
                || job
                    .get("custom_voice_id")
                    .is_some_and(|value| value.as_str() != Some(id))
            {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "MiniMax clone did not confirm one matching preview",
                ));
            }
            Ok(Voice::id(SCOPE, id))
        })
        .await
    }
}
