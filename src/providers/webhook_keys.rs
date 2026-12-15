//! Shared decoding for Ed25519 webhook signatures and rotating public keys.
use crate::RathError;
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use ed25519_dalek::{Signature, VerifyingKey};
use serde_json::Value;

/// Decodes an exact-length hexadecimal Ed25519 signature.
pub(super) fn hex_signature(encoded: &str) -> Option<Signature> {
    if encoded.len() != 128 || !encoded.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let mut bytes = [0u8; 64];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&encoded[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(Signature::from_bytes(&bytes))
}

/// Retains usable signing keys from a JWKS, including overlapping keys during rotation.
pub(super) fn decode_keys(raw: Value) -> Result<Vec<VerifyingKey>, RathError> {
    let entries = raw
        .get("keys")
        .and_then(Value::as_array)
        .ok_or_else(|| RathError::invalid("JWKS is missing keys", &raw))?;
    let keys: Vec<_> = entries.iter().filter_map(decode_key).collect();
    if keys.is_empty() {
        return Err(RathError::invalid(
            "JWKS contains no usable Ed25519 signing keys",
            &raw,
        ));
    }
    Ok(keys)
}

fn decode_key(raw: &Value) -> Option<VerifyingKey> {
    for (field, expected) in [("kty", "OKP"), ("crv", "Ed25519"), ("use", "sig")] {
        if raw
            .get(field)
            .is_some_and(|value| value.as_str() != Some(expected))
        {
            return None;
        }
    }
    let data = URL_SAFE_NO_PAD.decode(raw.get("x")?.as_str()?).ok()?;
    VerifyingKey::from_bytes(&data.try_into().ok()?).ok()
}
