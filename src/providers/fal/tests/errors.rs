use super::super::*;
use super::http::{json as reply, serve};
use crate::core::ErrorKind;
use crate::{JobOperation, JobReceipt, JobStatus};
fn job(id: &str) -> JobReceipt {
    JobReceipt::new(
        id.into(),
        Provider::Fal,
        "fal-ai/video-model".into(),
        JobOperation::Video,
    )
}
use serde_json::json;

/// Uses explicit credentials and isolated queue endpoints for failed-job checks.
fn client<R: ?Sized>(base: String) -> FalClient<R> {
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/video-model").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("SECRET-KEY".into());
    FalClient::new(&url, None, "video").unwrap()
}

/// A confirmed queue failure retains its provider message and metadata.
#[tokio::test]
async fn video_wait_preserves_failure_and_never_fetches_failed_result() {
    for body in [
        json!({"status":"COMPLETED", "error":{"code":"bad_video", "message":"unsupported duration SECRET-KEY"}, "request_id":"job-42", "private":"PRIVATE-PROSE"}),
    ] {
        let (base, requests) = serve(vec![reply(body.clone())]);
        let JobStatus::Failed(error) =
            client::<dyn crate::registry::Translator<crate::video::VideoRequest>>(base)
                .poll(&job("job-42"))
                .await
                .unwrap()
        else {
            panic!("expected terminal failure")
        };
        assert_eq!(error.kind(), ErrorKind::Provider);
        assert_eq!(error.http_status(), Some(200));
        assert_eq!(error.request_id(), Some("job-42"));
        let text = format!("{error} {error:?}");
        assert!(text.contains("unsupported duration"));
        assert!(!text.contains("SECRET-KEY"));
        assert!(!text.contains("PRIVATE-PROSE"));
        let raw = String::from_utf8_lossy(error.response_body().unwrap().bytes());
        assert!(raw.contains("PRIVATE-PROSE"));
        assert!(!raw.contains("SECRET-KEY"));
        assert_eq!(requests.try_iter().count(), 1);
    }
}

/// Failed result envelopes stay Failed in get_video and cannot become empty successful output.
#[tokio::test]
async fn failed_video_result_keeps_public_shape() {
    let (base, requests) = serve(vec![
        reply(json!({"status":"COMPLETED", "response_url":"BASE/result"})),
        reply(json!({"error":"generation failed", "private":"PRIVATE-PROSE"})),
    ]);
    let JobStatus::Failed(error) =
        client::<dyn crate::registry::Translator<crate::video::VideoRequest>>(base)
            .poll(&job("job"))
            .await
            .unwrap()
    else {
        panic!("expected terminal failure")
    };
    assert_eq!(error.message(), "generation failed");
    assert!(
        String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains("PRIVATE-PROSE")
    );
    assert_eq!(requests.try_iter().count(), 2);
}

/// A failed HTTP check and a declared queue failure retain different typed causes.
#[tokio::test]
async fn single_video_poll_distinguishes_check_failure_from_job_failure() {
    let (base, calls) = serve(vec![
        (
            503,
            "application/json",
            json!({"detail":"busy"}).to_string(),
        ),
        reply(
            json!({"status":"COMPLETED","error":"private detail SECRET-KEY",
            "error_type":"startup_timeout","request_id":"job"}),
        ),
    ]);
    let client = client::<dyn crate::registry::Translator<crate::video::VideoRequest>>(base);
    let Err(check) = client.poll(&job("job")).await else {
        panic!("expected failed status check");
    };
    assert_eq!(check.http_status(), Some(503));
    assert_eq!(check.operation(), Some("video status"));
    let Ok(JobStatus::Failed(failure)) = client.poll(&job("job")).await else {
        panic!("expected provider-declared terminal failure");
    };
    assert_eq!(failure.http_status(), Some(200));
    assert_eq!(failure.provider_code(), Some("startup_timeout"));
    assert_eq!(failure.request_id(), Some("job"));
    assert!(failure.message().contains("private detail"));
    assert!(!failure.message().contains("SECRET-KEY"));
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 2);
    assert!(
        calls
            .iter()
            .all(|call| call.starts_with("GET /fal-ai/video-model/requests/job/status "))
    );
}

/// Invalid image shapes retain provider JSON and never become an empty successful image list.
#[tokio::test]
async fn image_missing_required_output_is_invalid_response() {
    let (base, requests) = serve(vec![reply(json!({"other":"PRIVATE-PROSE"}))]);
    let mut backend = client::<crate::registry::translation::ImageMapping>(base);
    backend.translator = Some(std::sync::Arc::new(
        |_: &str,
         plan: &crate::images::ImagePlan<'_>,
         fields: &mut crate::registry::InputFields| image::translate(None, plan, fields),
    ));
    let error = backend
        .generate_image(&ImageRequest::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(error.http_status(), Some(200));
    assert!(
        String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains("PRIVATE-PROSE")
    );
    assert!(!error.to_string().contains("PRIVATE-PROSE"));
    assert_eq!(requests.try_iter().count(), 1);
}

use crate::video::VideoBackend;

/// Unknown or absent video status is an invalid response for both read and wait.
#[tokio::test]
async fn video_unknown_status_is_not_remote_failure() {
    for body in [
        json!({"status":"ALIEN","private":"SECRET-KEY"}),
        json!({"private":"SECRET-KEY"}),
    ] {
        {
            let (base, calls) = serve(vec![reply(body)]);
            let error = client::<dyn crate::registry::Translator<crate::video::VideoRequest>>(base)
                .poll(&job("job"))
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidResponse);
            assert_eq!(error.http_status(), Some(200));
            assert!(
                !String::from_utf8_lossy(error.response_body().unwrap().bytes())
                    .contains("SECRET-KEY")
            );
            assert_eq!(calls.try_iter().count(), 1);
        }
    }
}
