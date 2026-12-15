use super::{krea_message, now, verify_krea_at};
use crate::providers::fal::tests::http as http_fixture;
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use ed25519_dalek::{Signer, SigningKey};
use http::HeaderMap;
use serde_json::json;
use sha2::{Digest, Sha256};

const CALLBACK: &str = "https://app.example/rath/krea";
const BODY: &[u8] = br#"{ "job_id": "krea-job", "status": "completed" }"#;

/// Signs the fixture exactly as Krea signs the raw delivery, omitting empty metadata.
fn signed_headers(timestamp: u64, key: &SigningKey) -> HeaderMap {
    let mut message = format!("{timestamp}\n{CALLBACK}\n\n").into_bytes();
    message.extend(BODY);
    let digest = format!("{:x}", Sha256::digest(message));
    let signature = key.sign(digest.as_bytes());
    let signature: String = signature
        .to_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let mut headers = HeaderMap::new();
    headers.insert("x-krea-webhook-url", CALLBACK.parse().unwrap());
    headers.insert(
        "x-krea-webhook-timestamp",
        timestamp.to_string().parse().unwrap(),
    );
    headers.insert("x-krea-webhook-signature", signature.parse().unwrap());
    headers
}

/// Accepts a correct mock JWKS signature, rejects reserialized JSON, and never trusts a delivery URL for keys.
#[tokio::test]
async fn krea_verifies_raw_payload_against_jwks() {
    let key = SigningKey::from_bytes(&[21; 32]);
    let headers = signed_headers(now().unwrap(), &key);
    let reply = http_fixture::json(json!({"keys":[{
        "kty":"OKP","crv":"Ed25519","x":URL_SAFE_NO_PAD.encode(key.verifying_key().as_bytes())
    }]}));
    let (base, requests) = http_fixture::serve(vec![reply.clone(), reply]);
    let endpoint = format!("{base}/.well-known/jwks.json");
    assert_eq!(
        verify_krea_at(&endpoint, CALLBACK, &headers, BODY)
            .await
            .unwrap(),
        "krea-job"
    );
    let reserialized = br#"{"job_id":"krea-job","status":"completed"}"#;
    assert!(
        verify_krea_at(&endpoint, CALLBACK, &headers, reserialized)
            .await
            .is_err()
    );
    let requests: Vec<_> = requests.try_iter().collect();
    assert_eq!(requests.len(), 2);
    assert!(
        requests
            .iter()
            .all(|wire| wire.starts_with("GET /.well-known/jwks.json "))
    );
}

/// Rejects stale and duplicate timestamps and a destination other than the registered one.
#[test]
fn krea_rejects_wrong_destination_stale_and_duplicate_headers() {
    let key = SigningKey::from_bytes(&[21; 32]);
    let mut headers = signed_headers(1000, &key);
    assert!(krea_message(CALLBACK, &headers, BODY, 1301).is_err());
    assert!(krea_message("https://app.example/other", &headers, BODY, 1000).is_err());
    headers.append("x-krea-webhook-timestamp", "1000".parse().unwrap());
    assert!(krea_message(CALLBACK, &headers, BODY, 1000).is_err());
}
