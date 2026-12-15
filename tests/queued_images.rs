//! Recovery across process boundaries using only saved receipts and local mock HTTP servers.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use http::{json as reply, serve};
use rath::images::{
    ImageBackend, ImageClient, ImageData, ImageFormat, ImageOptions, ImageRequest, ImageResponse,
    ImageSettings,
};
use rath::{
    ErrorKind, GenerationMetadata, JobOperation, JobReceipt, JobStatus, Provider, ProviderCost,
    RathError, Submission,
};
use serde_json::{Value, json};

const OUTPUT: &str = "https://media.example/result.png";
const FLUX: &str = "replicate:///black-forest-labs/flux-schnell";

async fn open(model: &str, base: &str) -> ImageClient {
    ImageOptions::default()
        .create(&format!(
            "{model}?base_url={base}&api_key_env=CARGO_PKG_VERSION"
        ))
        .await
        .unwrap()
}

/// Save only the serializable receipt, dropping the client, prompt, and in-memory acknowledgement.
async fn save(model: &str, base: &str, settings: ImageSettings) -> String {
    let client = open(model, base).await;
    let request = ImageRequest::new("private drawing prompt".into()).with_settings(settings);
    let Submission::Queued(job) = client
        .with_provider_header("X-Task", "private-post")
        .unwrap()
        .submit(&request)
        .await
        .unwrap()
    else {
        panic!("expected a queued image")
    };
    let saved = serde_json::to_string(&job).unwrap();
    for secret in [
        "private drawing prompt",
        "private-post",
        env!("CARGO_PKG_VERSION"),
        "private metadata",
    ] {
        assert!(!saved.contains(secret));
    }
    saved
}

/// Each transport resumes the acknowledged job with the original account, origin and model.
async fn restart(model: &str, route: &str, ack: Value, pending: Value, result: Value) {
    let (base, wires) = serve(vec![
        reply(ack),
        (
            200,
            "application/json\r\nRetry-After: 7",
            pending.to_string(),
        ),
        reply(result),
    ]);
    let saved = save(model, &base, ImageSettings::default().with_count(1)).await;
    let post = wires.try_recv().unwrap();
    assert!(post.starts_with("POST ") && post.contains("x-task: private-post"));
    assert!(wires.try_recv().is_err());

    let job: JobReceipt = serde_json::from_str(&saved).unwrap();
    assert_eq!(job.id, "pic");
    assert_eq!(job.provider_model, model.split_once(":///").unwrap().1);
    assert_eq!(job.provider.as_str(), model.split_once(":///").unwrap().0);
    assert_eq!(job.status_url, Some(format!("{base}{route}")));
    assert!(
        job.operation
            == JobOperation::Image {
                count: Some(1),
                format: None
            }
    );
    assert!(job.raw_metadata.is_none());
    let client = open(model, &base).await;
    let status = client
        .with_provider_header("X-Task", "one-read")
        .unwrap()
        .poll(&job)
        .await
        .unwrap();
    assert!(matches!(status, JobStatus::Running { retry_after: Some(ref hint) } if hint == "7"));
    let first = wires.try_recv().unwrap();
    assert!(first.contains("x-task: one-read"));
    assert!(wires.try_recv().is_err());
    let JobStatus::Succeeded(output) = client.poll(&job).await.unwrap() else {
        panic!("expected completion")
    };
    assert_eq!(output.provider(), Some(&job.provider));
    assert_eq!(output.provider_model(), Some(job.provider_model.as_str()));
    assert_eq!(output.provider_request_id(), Some("pic"));
    assert!(output.provider_cost().is_none());
    assert!(matches!(&output.images[..], [ImageData::Url { url }] if url == OUTPUT));
    let last = wires.try_recv().unwrap();
    assert!(!last.contains("x-task"));
    for read in [&first, &last] {
        assert!(read.starts_with(&format!("GET {route} ")));
        assert!(read.contains(&format!(
            "authorization: Bearer {}",
            env!("CARGO_PKG_VERSION")
        )));
    }
    assert!(wires.try_recv().is_err());
}

/// Recovery needs no live client, original prompt or resubmission on any queued provider.
#[tokio::test]
async fn image_jobs_survive_restart_on_all_three_transports() {
    restart(
        "wavespeed:///wavespeed-ai/z-image/turbo",
        "/predictions/pic/result",
        json!({"code":200, "data":{"id":"pic","status":"created","extra":"private metadata"}}),
        json!({"code":200,"data":{"id":"pic","status":"processing"}}),
        json!({"code":200,"data":{"id":"pic","status":"completed","outputs":[OUTPUT]}}),
    )
    .await;
    restart(
        "krea:///image/krea/krea-3",
        "/jobs/pic",
        json!({"job_id":"pic","status":"backlogged"}),
        json!({"job_id":"pic","status":"sampling"}),
        json!({"job_id":"pic","status":"completed","result":{"urls":[OUTPUT]}}),
    )
    .await;
    restart(
        FLUX,
        "/predictions/pic",
        json!({"id":"pic","status":"starting"}),
        json!({"id":"pic","status":"processing"}),
        json!({"id":"pic","status":"succeeded","output":OUTPUT}),
    )
    .await;
}

/// Changed routing or invalid decoding context cannot redirect a credential or issue a read.
#[tokio::test]
async fn restored_binding_is_checked_before_transport() {
    let (base, wires) = serve(vec![
        reply(json!({"id":"pic","status":"starting"})),
        reply(json!({"id":"pic","status":"starting"})),
    ]);
    let saved = save(FLUX, &base, ImageSettings::default()).await;
    let job: JobReceipt = serde_json::from_str(&saved).unwrap();
    let client = open(FLUX, &base).await;
    let other = open(FLUX, &format!("{base}/different-account")).await;
    assert_eq!(
        other.poll(&job).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    for field in [
        "provider",
        "model",
        "operation",
        "count",
        "id",
        "status",
        "response",
        "cancel",
    ] {
        let mut wrong = job.clone();
        match field {
            "provider" => wrong.provider = Provider::WaveSpeed,
            "model" => wrong.provider_model.push_str(":another-version"),
            "operation" => wrong.operation = JobOperation::Video,
            "count" => {
                wrong.operation = JobOperation::Image {
                    count: Some(0),
                    format: None,
                }
            }
            "id" => {
                wrong.id = "..".into();
                wrong.status_url = Some(format!("{base}/predictions/.."));
            }
            "status" => wrong.status_url = Some(format!("{base}/predictions/other")),
            "response" => wrong.response_url = Some(OUTPUT.into()),
            "cancel" => wrong.cancel_url = Some(OUTPUT.into()),
            _ => panic!("unknown fixture"),
        }
        assert_eq!(
            client.poll(&wrong).await.unwrap_err().kind(),
            ErrorKind::Validation,
            "{field}"
        );
    }
    assert_eq!(wires.try_iter().count(), 1);
    assert!(matches!(
        client.poll(&job).await.unwrap(),
        JobStatus::Queued { .. }
    ));
    assert!(
        wires
            .try_recv()
            .unwrap()
            .starts_with("GET /predictions/pic ")
    );
}

/// Failed reads leave the receipt reusable. Only an observed terminal failure becomes Failed.
#[tokio::test]
async fn poll_distinguishes_read_errors_from_job_failures() {
    let (base, wires) = serve(vec![
        reply(json!({"id":"pic","status":"starting"})),
        (
            429,
            "application/json\r\nRetry-After: 12",
            json!({"error":"retry later"}).to_string(),
        ),
        reply(json!({"id":"wrong","status":"succeeded","output":OUTPUT})),
        reply(json!({"id":"pic","status":"failed","error":"private-echo"})),
    ]);
    let saved = save(FLUX, &base, ImageSettings::default()).await;
    let job = serde_json::from_str(&saved).unwrap();
    let client = open(FLUX, &base).await;
    let error = client.poll(&job).await.unwrap_err();
    assert_eq!(error.http_status(), Some(429));
    assert_eq!(error.retry_after(), Some("12"));
    assert_eq!(error.request_id(), Some("pic"));
    assert_eq!(
        client.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let status = client
        .with_provider_header("X-Task", "private-echo")
        .unwrap()
        .poll(&job)
        .await
        .unwrap();
    let JobStatus::Failed(error) = status else {
        panic!("expected confirmed failure")
    };
    assert_eq!(error.request_id(), Some("pic"));
    assert!(!format!("{error:?}").contains("private-echo"));
    assert_eq!(
        wires
            .try_iter()
            .filter(|wire| wire.starts_with("POST "))
            .count(),
        1
    );
}

/// A malformed acknowledgement cannot trigger another POST. Preflight failures send nothing.
#[tokio::test]
async fn invalid_requests_and_uncertain_acceptance_are_distinct() {
    let (base, wires) = serve(vec![reply(json!({"status":"starting"}))]);
    let client = open(FLUX, &base).await;
    let invalid =
        ImageRequest::new("invalid".into()).with_settings(ImageSettings::default().with_count(0));
    assert_eq!(
        client.submit(&invalid).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    assert!(wires.try_recv().is_err());
    let error = client
        .submit(&ImageRequest::new("draw".into()))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::AcceptanceUnknown);
    assert_eq!(wires.try_iter().count(), 1);
}

/// The saved portable count applies even when the application no longer has its original request.
#[tokio::test]
async fn image_receipt_preserves_output_requirements() {
    let (base, wires) = serve(vec![
        reply(json!({"id":"pic","status":"starting"})),
        reply(json!({"id":"pic","status":"succeeded","output":[OUTPUT]})),
    ]);
    let settings = ImageSettings::default()
        .with_count(2)
        .with_format(ImageFormat::WebP);
    let saved = save(FLUX, &base, settings).await;
    let job: JobReceipt = serde_json::from_str(&saved).unwrap();
    assert!(
        job.operation
            == JobOperation::Image {
                count: Some(2),
                format: Some(ImageFormat::WebP)
            }
    );
    let error = open(FLUX, &base).await.poll(&job).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(error.request_id(), Some("pic"));
    assert!(error.message().contains("requested 2 images"));
    assert_eq!(error.http_status(), Some(200));
    assert!(error.response_body().is_some());
    assert_eq!(wires.try_iter().count(), 2);
}

/// Direct providers still finish in one POST, including one-use headers and exact inline charges.
#[tokio::test]
async fn direct_submission_preserves_the_original_image_result() {
    let raw = r#"{"data":[{"url":"https://media.example/result.png"}],"usage":{"cost":0.1234567890123456789}}"#;
    let (base, wires) = serve(vec![(200, "application/json", raw.to_owned())]);
    let client = open("openrouter:///qwen/qwen-image-3-pro", &base).await;
    let request = ImageRequest::new("a drawing".into());
    let Submission::Complete(output) = client
        .with_provider_header("X-Task", "direct")
        .unwrap()
        .submit(&request)
        .await
        .unwrap()
    else {
        panic!("expected a direct image")
    };
    assert_eq!(
        output.provider_cost(),
        Some(&ProviderCost::new("0.1234567890123456789", "USD").unwrap())
    );
    assert_eq!(output.images.len(), 1);
    let receipt = JobReceipt::new(
        "pic".into(),
        Provider::OpenRouter,
        "qwen/qwen-image-3-pro".into(),
        JobOperation::Image {
            count: None,
            format: None,
        },
    );
    assert_eq!(
        client.poll(&receipt).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(wires.try_recv().unwrap().contains("x-task: direct"));
    assert!(wires.try_recv().is_err());
}

/// A custom backend returning inline data must satisfy the restored MIME requirement.
#[tokio::test]
async fn restored_encoding_is_checked_for_custom_inline_results() {
    struct Inline;
    impl ImageBackend for Inline {
        async fn generate_image(&self, _: &ImageRequest) -> Result<ImageResponse, RathError> {
            panic!("a poll cannot submit a job")
        }
        async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<ImageResponse>, RathError> {
            Ok(JobStatus::Succeeded(
                ImageResponse::new(vec![ImageData::Base64 {
                    mime_type: "image/jpeg".into(),
                    data: "YQ==".into(),
                }])
                .with_provider_request_id(&job.id),
            ))
        }
    }
    let client = ImageClient::from_backend(Inline);
    let receipt = JobReceipt::new(
        "pic".into(),
        Provider::External("studio".into()),
        "paint".into(),
        JobOperation::Image {
            count: Some(1),
            format: Some(ImageFormat::Png),
        },
    );
    let restored = serde_json::from_str(&serde_json::to_string(&receipt).unwrap()).unwrap();
    let error = ImageBackend::poll(&client, &restored).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(error.request_id(), Some("pic"));
    assert!(error.message().contains("image/png"));
}
