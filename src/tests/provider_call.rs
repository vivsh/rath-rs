use super::*;

/// An adapter-owned field is protected even if its name is outside the shared reserved list.
#[test]
fn rejects_operation_specific_collisions() {
    let call = ProviderCall::new(&())
        .with_provider_header("x-example", "private-value")
        .unwrap();
    let request = reqwest::Client::new()
        .post("http://localhost/")
        .header("X-Example", "adapter-value");
    let error = attach(request, &call.headers).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(!error.to_string().contains("private-value"));
}

/// Both raw bytes and escaped diagnostic representations are redacted recursively.
#[test]
fn opaque_values_remain_private() {
    let bytes = b"private-\xff";
    let call = ProviderCall::new(&())
        .with_provider_header("x-opaque", bytes)
        .unwrap();
    assert_eq!(call.headers["X-Opaque"].as_bytes(), bytes);
    assert!(call.headers["X-Opaque"].is_sensitive());
    let source = RathError::new(ErrorKind::Provider, "echo")
        .with_body(crate::ErrorBody::Incomplete(bytes.to_vec()), &[]);
    let error = RathError::new(ErrorKind::Http, "server failure")
        .with_request_id(&bytes.escape_ascii().to_string(), &[])
        .with_body(crate::ErrorBody::Complete(bytes.to_vec()), &[])
        .with_source(source);
    let error = sanitize(error, &call.headers);
    assert!(!format!("{error:?} {error}").contains("private-"));
    assert_eq!(error.response_body().unwrap().bytes(), b"[REDACTED]");
    assert_eq!(error.request_id(), Some("[REDACTED]"));
}
