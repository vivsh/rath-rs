use super::*;
use serde_json::json;

#[test]
fn local_execution_configuration_is_checked() {
    assert!(threads(None).unwrap() > 0);
    assert_eq!(threads(Some(&json!({"threads":1}))).unwrap(), 1);
    for config in [
        json!({"threads":0}),
        json!({"threads":-1}),
        json!({"threads":1.5}),
        json!({"threads": 4294967296u64}),
        json!({"gpu":true}),
        json!(1),
    ] {
        assert!(threads(Some(&config)).is_err());
    }
    assert!(no_request_config(Some(&json!({}))).is_ok());
}
