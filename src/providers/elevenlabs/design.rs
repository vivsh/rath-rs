//! Explicit preview generation and registration; previews are never auto-registered.
use super::*;
use crate::audio::voice::VoiceSample;
use base64::{Engine as _, engine::general_purpose::STANDARD};

/// Generates all native previews and preserves the provider's exact transcript.
pub(super) async fn generate(
    client: &ElevenLabsClient,
    request: &VoiceDesignRequest,
    headers: &::http::HeaderMap,
) -> Result<VoiceDesignResponse, RathError> {
    let mapping = client.design_mapping()?;
    let mut payload = mapping.fields(client.provider_config.as_ref(), request)?;
    payload.insert("model_id".into(), json!(client.url.model()));
    payload.insert("auto_generate_text".into(), json!(false));
    payload.insert("stream_previews".into(), json!(false));
    http::mapped_generation(
        crate::provider_call::attach(client.post("text-to-voice/design").json(&payload), headers)?,
        Provider::ElevenLabs,
        "voice design",
        &[client.api_key()],
        |raw| decode_previews(raw, mapping),
    )
    .await
}

/// Registers only on an explicit call, requiring the provider's description through native config.
pub(super) async fn register(
    client: &ElevenLabsClient,
    preview: &VoicePreview,
    name: &str,
    config: Option<&Value>,
    headers: &::http::HeaderMap,
) -> Result<Voice, RathError> {
    let mapping = client.design_mapping()?;
    let VoiceDesignResult::Previews {
        registered_scope,
        registered_id,
        ..
    } = &mapping.result
    else {
        return Err(unsupported("registration previews"));
    };
    if preview.scope != mapping.scope || name.trim().is_empty() {
        return Err(invalid("incompatible preview or empty registration name"));
    }
    let token = preview
        .registration_token
        .as_deref()
        .ok_or_else(|| invalid("preview has no native registration token"))?;
    validate_id(token)?;
    let mut payload = client.config(config)?;
    let description = payload
        .get(&mapping.description_field)
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("registration requires provider_config.voice_description"))?;
    if description.trim().is_empty()
        || mapping
            .description_length
            .as_ref()
            .is_some_and(|limit| !limit.contains(&description.chars().count()))
    {
        return Err(invalid("registration description outside declared bounds"));
    }
    payload.insert("voice_name".into(), json!(name));
    payload.insert("generated_voice_id".into(), json!(token));
    http::mapped(
        crate::provider_call::attach(client.post("text-to-voice").json(&payload), headers)?,
        Provider::ElevenLabs,
        "voice registration; remote resource may be created",
        &[client.api_key()],
        |raw| decode_registered(raw, registered_scope, registered_id),
    )
    .await
}

/// Does not expose verification-gated remote resources as ready voices.
fn decode_registered(
    raw: Value,
    scope: &str,
    field: &crate::registry::FieldPath,
) -> Result<Voice, RathError> {
    if raw["voice_verification"]["requires_verification"].as_bool() == Some(true)
        && raw["voice_verification"]["is_verified"].as_bool() != Some(true)
    {
        return Err(RathError::new(
            ErrorKind::Provider,
            "registered voice requires verification; remote resource retained",
        )
        .with_response(&raw));
    }
    decode_voice(&raw, field, scope)
}

/// Decodes all candidates before publishing any, retaining response evidence for malformed audio.
fn decode_previews(
    raw: Value,
    mapping: &VoiceDesignMapping,
) -> Result<VoiceDesignResponse, RathError> {
    let VoiceDesignResult::Previews {
        array,
        transcript,
        token,
        mime,
        audio,
        ..
    } = &mapping.result
    else {
        return Err(unsupported("design preview result"));
    };
    let transcript = transcript
        .read(&raw)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| RathError::invalid("missing design transcript", &raw))?;
    let candidates = array
        .read(&raw)
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| RathError::invalid("missing voice previews", &raw))?;
    let previews = candidates
        .iter()
        .map(|candidate| {
            decode_preview(
                candidate,
                transcript,
                &raw,
                token,
                mime,
                audio,
                &mapping.scope,
            )
        })
        .collect::<Result<_, _>>()?;
    Ok(VoiceDesignResponse::new(previews)
        .with_provider(crate::Provider::ElevenLabs)
        .with_raw_metadata(raw))
}

/// Validates a preview token and encoded audio without confusing it with a registered voice.
fn decode_preview(
    candidate: &Value,
    transcript: &str,
    raw: &Value,
    token: &crate::registry::FieldPath,
    mime: &crate::registry::FieldPath,
    audio: &crate::registry::FieldPath,
    scope: &str,
) -> Result<VoicePreview, RathError> {
    let token = token
        .read(candidate)
        .and_then(Value::as_str)
        .ok_or_else(|| RathError::invalid("missing generated_voice_id", raw))?;
    validate_id(token).map_err(|_| RathError::invalid("invalid generated_voice_id", raw))?;
    let mime = mime
        .read(candidate)
        .and_then(Value::as_str)
        .ok_or_else(|| RathError::invalid("missing preview media_type", raw))?;
    let encoded = audio
        .read(candidate)
        .and_then(Value::as_str)
        .ok_or_else(|| RathError::invalid("missing preview audio_base_64", raw))?;
    let data = STANDARD.decode(encoded).map_err(|error| {
        RathError::invalid("invalid preview base64", raw)
            .with_source(RathError::from_native_error(ErrorKind::Deserialize, &error))
    })?;
    let sample = VoiceSample::new(crate::audio::generation::AudioData::Bytes {
        mime_type: mime.into(),
        data,
    })
    .with_transcript(transcript);
    validate_samples(std::slice::from_ref(&sample))
        .map_err(|_| RathError::invalid("invalid preview audio", raw))?;
    Ok(VoicePreview {
        sample,
        scope: scope.into(),
        registration_token: Some(token.into()),
    })
}
