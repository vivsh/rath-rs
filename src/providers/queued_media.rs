//! Model-bound image and video adapters for queued media APIs.
mod audio;
pub(crate) mod billing;
pub(super) use audio::{music, sound, speech, stt};
mod request;
mod response;
pub(crate) mod upload;
mod voice;
pub(super) use voice::clone_voice;
pub(crate) mod webhook;

use crate::core::error::http;
use crate::images::{
    ImageBackend, ImageClient, ImageData, ImageOptions, ImageRequest, ImageResponse,
};
use crate::llm::{configured_base_url, required_api_key};
use crate::video::{
    VideoBackend, VideoClient, VideoData, VideoOptions, VideoRequest, VideoResponse,
};
use crate::{
    ErrorKind, JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError, Submission,
};
use ::http::HeaderMap;
use reqwest::{RequestBuilder, Url};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};

const IMAGE: &str = "image generation";
const IMAGE_POLL: &str = "image status";
const SUBMIT: &str = "video submit";
const POLL: &str = "video status";
const IMAGE_WAIT: Duration = Duration::from_secs(120);

struct Backend<M: ?Sized> {
    translator: Arc<M>,
    http: reqwest::Client,
    provider: Provider,
    base: Url,
    key: String,
    model: String,
    defaults: Option<Value>,
    protocol_binding: Option<Arc<crate::catalog::ProtocolBinding>>,
}

/// Constructs the image backend without contacting the provider.
pub(super) fn image(url: &ModelUrl, options: ImageOptions) -> Result<ImageClient, RathError> {
    let translator: Arc<crate::registry::translation::ImageMapping> = match options.translator {
        Some(selected) => selected,
        None => {
            request::supported(url, IMAGE)?;
            request::config(options.provider_config.as_ref())?;
            let binding = url
                .protocol_binding
                .clone()
                .ok_or_else(|| RathError::unsupported(url.provider.clone(), "image mapping"))?;
            let provider = url.provider.clone();
            Arc::new(
                move |_: &str,
                      plan: &crate::images::ImagePlan<'_>,
                      fields: &mut crate::registry::InputFields| {
                    let profile = binding
                        .parameters
                        .image
                        .as_ref()
                        .ok_or_else(|| request::invalid("missing image mapping"))?;
                    request::image(profile, &provider, plan, fields)
                },
            )
        }
    };
    Ok(ImageClient::from_backend(Backend::new(
        url,
        options.provider_config,
        translator,
        IMAGE,
    )?))
}

/// Constructs the video backend without contacting the provider.
pub(super) fn video(url: &ModelUrl, options: VideoOptions) -> Result<VideoClient, RathError> {
    let translator: Arc<dyn crate::registry::Translator<VideoRequest>> = match options.translator {
        Some(selected) => selected,
        None => {
            request::supported(url, SUBMIT)?;
            request::config(options.provider_config.as_ref())?;
            let binding = url
                .protocol_binding
                .clone()
                .ok_or_else(|| RathError::unsupported(url.provider.clone(), "video mapping"))?;
            Arc::new(
                move |_: &str, input: &VideoRequest, fields: &mut crate::registry::InputFields| {
                    let profile = binding
                        .parameters
                        .video
                        .as_ref()
                        .ok_or_else(|| request::invalid("missing video mapping"))?;
                    request::video(profile, input, fields)
                },
            )
        }
    };
    Ok(VideoClient::from_backend(Backend::new(
        url,
        options.provider_config,
        translator,
        SUBMIT,
    )?))
}

impl<M: ?Sized> Backend<M> {
    /// Validates a supported model and retains only immutable client setup.
    fn new(
        url: &ModelUrl,
        defaults: Option<Value>,
        translator: Arc<M>,
        operation: &'static str,
    ) -> Result<Self, RathError> {
        if url.provider == Provider::Krea && matches!(operation, IMAGE | SUBMIT) {
            let prefix = if operation == IMAGE {
                "image/"
            } else {
                "video/"
            };
            if !url.model.starts_with(prefix) || url.model.len() == prefix.len() {
                return Err(request::invalid(
                    "Krea model locator must include the matching capability and model",
                ));
            }
        }
        if url.provider == Provider::Replicate {
            let (model, version) = request::replicate_model(&url.model);
            if model.split('/').count() != 2
                || version
                    .is_some_and(|v| v.len() != 64 || !v.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                return Err(request::invalid(
                    "Replicate requires owner/model with an optional 64-digit version hash",
                ));
            }
        }
        crate::registry::prepare::native(defaults.as_ref())?;
        let (endpoint, key_env) = match url.provider {
            Provider::WaveSpeed => ("https://api.wavespeed.ai/api/v3", "WAVESPEED_API_KEY"),
            Provider::Krea => ("https://api.krea.ai", "KREA_API_KEY"),
            Provider::Replicate => ("https://api.replicate.com/v1", "REPLICATE_API_TOKEN"),
            _ => return Err(RathError::unsupported(url.provider.clone(), operation)),
        };
        let invalid_base = || RathError::new(ErrorKind::InvalidUrl, "invalid media API base_url");
        let base = Url::parse(&configured_base_url(url, endpoint)).map_err(|_| invalid_base())?;
        if base.query().is_some() || base.cannot_be_a_base() {
            return Err(invalid_base());
        }
        let key = required_api_key(url, key_env)?;
        if key.trim().is_empty() || !key.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
            return Err(request::invalid(
                "expected a nonempty bearer credential without whitespace",
            ));
        }
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|cause| http::transport(url.provider.clone(), operation, cause, &[&key]))?;
        Ok(Self {
            http,
            provider: url.provider.clone(),
            base,
            key,
            model: url.model.clone(),
            defaults,
            protocol_binding: url.protocol_binding.clone(),
            translator,
        })
    }

    fn error(&self, operation: &'static str, error: RathError) -> RathError {
        error
            .with_context(self.provider.clone(), operation)
            .sanitized(&[&self.key])
    }

    fn url<'a>(&self, segments: impl IntoIterator<Item = &'a str>) -> Result<Url, RathError> {
        let mut url = self.base.clone();
        url.path_segments_mut()
            .map_err(|_| RathError::new(ErrorKind::InvalidUrl, "media API base_url has no path"))?
            .pop_if_empty()
            .extend(segments);
        Ok(url)
    }

    fn poll_url(&self, id: &str) -> Result<Url, RathError> {
        match self.provider {
            Provider::WaveSpeed => self.url(["predictions", id, "result"]),
            Provider::Krea => self.url(["jobs", id]),
            Provider::Replicate => self.url(["predictions", id]),
            _ => Err(RathError::unsupported(self.provider.clone(), POLL)),
        }
    }

    /// Adapts the callback and model locator to the provider-owned submission envelope.
    fn post(&self, fields: Value, webhook: Option<&str>) -> Result<RequestBuilder, RathError> {
        let post = match self.provider {
            Provider::WaveSpeed => {
                let mut url = self.url(self.model.split('/'))?;
                if let Some(webhook) = webhook {
                    url.query_pairs_mut()
                        .append_pair("standard_webhook", webhook);
                }
                self.http.post(url).json(&fields)
            }
            Provider::Krea => {
                let url = self.url(std::iter::once("generate").chain(self.model.split('/')))?;
                let mut request = self.http.post(url).json(&fields);
                if let Some(webhook) = webhook {
                    request = request.header("X-Webhook-URL", webhook);
                }
                request
            }
            Provider::Replicate => {
                let (model, version) = request::replicate_model(&self.model);
                let mut payload = json!({"input": fields});
                let url = if let Some(version) = version {
                    payload["version"] = json!(version);
                    self.url(["predictions"])?
                } else {
                    self.url(
                        std::iter::once("models")
                            .chain(model.split('/'))
                            .chain(["predictions"]),
                    )?
                };
                if let Some(webhook) = webhook {
                    payload["webhook"] = json!(webhook);
                    payload["webhook_events_filter"] = json!(["completed"]);
                }
                self.http.post(url).json(&payload)
            }
            _ => return Err(RathError::unsupported(self.provider.clone(), SUBMIT)),
        };
        Ok(post.bearer_auth(&self.key))
    }

    /// Submits exactly once. An unusable acknowledgement must not invite a duplicate submission.
    async fn submit_job(
        &self,
        fields: Value,
        webhook: Option<&str>,
        headers: &HeaderMap,
        operation: &'static str,
    ) -> Result<(String, Value), RathError> {
        let secrets = [self.key.as_str(), webhook.unwrap_or_default()];
        if self.provider == Provider::Krea && headers.contains_key("x-webhook-url") {
            return Err(self.error(
                operation,
                request::invalid("use the typed video webhook URL for Krea callbacks"),
            ));
        }
        let request = crate::provider_call::attach(self.post(fields, webhook)?, headers)?;
        let reply = http::send(request, self.provider.clone(), operation, &secrets)
            .await
            .map_err(crate::jobs::submit_error)?;
        http::mapped_response(reply, self.provider.clone(), operation, &secrets, |wire| {
            let job = response::job(&self.provider, wire)?;
            let id = response::check_job(&self.provider, &self.model, &job, None, &secrets)?;
            Ok((id.to_owned(), job))
        })
        .await
        .map_err(|error| match error.http_status() {
            Some(300..=399 | 499) => error.classified(ErrorKind::AcceptanceUnknown),
            _ => crate::jobs::submit_error(error),
        })
    }

    /// Derives the only allowed status URL locally, ignoring provider-supplied links.
    fn receipt(&self, id: String, operation: JobOperation) -> Result<JobReceipt, RathError> {
        let status_url = self.poll_url(&id)?;
        let mut receipt = JobReceipt::new(id, self.provider.clone(), self.model.clone(), operation);
        receipt.status_url = Some(status_url.into());
        Ok(receipt)
    }

    /// Verifies the saved binding and routes before reading from the configured API origin.
    async fn poll_job(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
        expected: &JobOperation,
        operation: &'static str,
        projection: Option<&crate::registry::FileResult>,
    ) -> Result<JobStatus<Vec<String>>, RathError> {
        self.validate_receipt(receipt, expected, operation)?;
        let image_count = match receipt.operation {
            JobOperation::Image { count, .. } => count,
            _ => None,
        };
        self.read_job(&receipt.id, headers, operation, image_count, projection)
            .await
    }

    fn validate_receipt(
        &self,
        receipt: &JobReceipt,
        expected: &JobOperation,
        operation: &'static str,
    ) -> Result<(), RathError> {
        receipt
            .validate(self.provider.clone(), &self.model, expected)
            .map_err(|error| self.error(operation, error))?;
        if !response::valid_id(&receipt.id, &[&self.key])
            || receipt.status_url.as_deref() != Some(self.poll_url(&receipt.id)?.as_str())
            || receipt.response_url.is_some()
            || receipt.cancel_url.is_some()
        {
            return Err(self.error(
                operation,
                request::invalid("receipt routes differ from the bound job"),
            ));
        }
        Ok(())
    }

    /// Reads one status from the configured API origin and attaches diagnostics to the job ID.
    async fn read_job(
        &self,
        id: &str,
        headers: &HeaderMap,
        operation: &'static str,
        image_count: Option<u32>,
        projection: Option<&crate::registry::FileResult>,
    ) -> Result<JobStatus<Vec<String>>, RathError> {
        self.read_decoded(id, headers, operation, |job| {
            let (prefix, mime) = if operation == IMAGE || operation == IMAGE_POLL {
                ("image/", "image/png")
            } else {
                ("video/", "video/mp4")
            };
            let urls =
                response::projected_urls(&self.provider, job, &self.key, projection, prefix, mime)?;
            ImageResponse::check_count(image_count, urls.len())?;
            Ok(urls)
        })
        .await
    }

    async fn read_decoded<T>(
        &self,
        id: &str,
        headers: &HeaderMap,
        operation: &'static str,
        decode: impl FnOnce(&Value) -> Result<T, RathError>,
    ) -> Result<JobStatus<T>, RathError> {
        let secrets = [self.key.as_str()];
        let request = crate::provider_call::attach(
            self.http.get(self.poll_url(id)?).bearer_auth(&self.key),
            headers,
        )?;
        let add_id = |error: RathError| error.with_request_id(id, &secrets);
        let reply = http::send(request, self.provider.clone(), operation, &secrets)
            .await
            .map_err(add_id)?;
        let meta = http::metadata(&reply);
        let hint = http::retry_hint(&reply, &secrets);
        http::mapped_response_raw(
            reply,
            self.provider.clone(),
            operation,
            &secrets,
            |wire, bytes| {
                let job = response::job(&self.provider, wire)?;
                response::check_job(&self.provider, &self.model, &job, Some(id), &secrets)?;
                let mut status = response::status_decoded(
                    &self.provider,
                    operation,
                    &job,
                    hint,
                    &secrets,
                    decode,
                )?;
                if let JobStatus::Failed(error) = &mut status {
                    *error = http::enrich(
                        add_id(error.clone()),
                        meta,
                        crate::ErrorBody::Complete(bytes.to_vec()),
                        &secrets,
                    );
                }
                Ok(status)
            },
        )
        .await
        .map_err(add_id)
    }

    /// Retains the acknowledged ID in every wait error and applies extra headers only to the POST.
    async fn wait_image(
        &self,
        id: &str,
        status: JobStatus<Vec<String>>,
        count: Option<u32>,
        projection: Option<&crate::registry::FileResult>,
    ) -> Result<Vec<String>, RathError> {
        let mut observation = Ok(status);
        let mut last_read_error = None;
        let mut backoff = 2_u64;
        let wait = async {
            loop {
                let hint = match observation {
                    Ok(JobStatus::Succeeded(urls)) => return Ok(urls),
                    Ok(
                        JobStatus::Queued { retry_after, .. } | JobStatus::Running { retry_after },
                    ) => {
                        last_read_error = None;
                        backoff = 2;
                        retry_after
                    }
                    Err(error) if retryable_read(&error) => {
                        let hint = error.retry_after().map(str::to_owned);
                        if last_read_error.replace(error).is_some() {
                            backoff = (backoff * 2).min(30);
                        }
                        hint
                    }
                    Ok(JobStatus::Failed(error)) | Err(error) => return Err(error),
                };
                let seconds = hint
                    .as_deref()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or_default()
                    .max(backoff);
                tokio::time::sleep(Duration::from_secs(seconds.min(120))).await;
                observation = self
                    .read_job(id, &HeaderMap::new(), IMAGE, count, projection)
                    .await;
            }
        };
        tokio::time::timeout(IMAGE_WAIT, wait)
            .await
            .unwrap_or_else(|_| {
                let error = RathError::new(
                    ErrorKind::Timeout,
                    "image job is still unconfirmed after the polling deadline",
                );
                Err(match last_read_error {
                    Some(cause) => error.with_source(cause),
                    None => error,
                })
            })
            .map_err(|error| self.error(IMAGE, error).with_request_id(id, &[&self.key]))
    }
}

fn retryable_read(error: &RathError) -> bool {
    matches!(error.kind(), ErrorKind::Transport | ErrorKind::Timeout)
        || matches!(error.http_status(), Some(408 | 429 | 500 | 502..=504))
}

impl Backend<crate::registry::translation::ImageMapping> {
    /// Shares the single POST between durable submission and the bounded convenience wait.
    async fn start_image(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<(String, Value), RathError> {
        let fields = self
            .image_fields(request, request.references().len(), false)
            .map_err(|error| self.error(IMAGE, error))?;
        self.submit_job(fields, None, headers, IMAGE).await
    }

    fn image_response(&self, id: String, urls: Vec<String>) -> ImageResponse {
        ImageResponse::new(urls.into_iter().map(|url| ImageData::Url { url }).collect())
            .with_provider(self.provider.clone())
            .with_provider_model(&self.model)
            .with_provider_request_id(id)
    }

    /// Runs the selected mapping on a borrowed image plan without changing the queue envelope.
    fn image_fields(
        &self,
        request: &ImageRequest,
        reference_count: usize,
        validation_only: bool,
    ) -> Result<Value, RathError> {
        crate::registry::translation::fields_with_mode(
            self.translator.as_ref(),
            &self.model,
            &crate::images::ImagePlan::new(request, reference_count),
            self.defaults.as_ref(),
            request.provider_config(),
            validation_only,
        )
        .map(Value::Object)
    }
}

impl ImageBackend for Backend<crate::registry::translation::ImageMapping> {
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        self.image_fields(request, reference_count, true)
            .map(|_| ())
            .map_err(|error| self.error(IMAGE, error))
    }

    async fn submit(&self, request: &ImageRequest) -> Result<Submission<ImageResponse>, RathError> {
        self.submit_with_headers(request, &HeaderMap::new()).await
    }

    /// Returns the accepted ID immediately, leaving every observation to the caller.
    async fn submit_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<ImageResponse>, RathError> {
        let (id, _) = self.start_image(request, headers).await?;
        let operation = JobOperation::Image {
            count: request.settings().count(),
            format: request.settings().format(),
        };
        self.receipt(id, operation).map(Submission::Queued)
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, RathError> {
        self.poll_with_headers(receipt, &HeaderMap::new()).await
    }

    /// Checks the image operation and the original route before a single status read.
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<ImageResponse>, RathError> {
        let expected = JobOperation::Image {
            count: None,
            format: None,
        };
        self.poll_job(
            receipt,
            headers,
            &expected,
            IMAGE_POLL,
            self.translator.file_result(),
        )
        .await?
        .finish(|urls| async { Ok(self.image_response(receipt.id.clone(), urls)) })
        .await
    }

    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.generate_image_with_headers(request, &HeaderMap::new())
            .await
    }

    /// Submits once, checks completion and preserves provider identity on each image result.
    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        let (id, job) = self.start_image(request, headers).await?;
        let status =
            response::status_decoded(&self.provider, IMAGE, &job, None, &[&self.key], |job| {
                response::projected_urls(
                    &self.provider,
                    job,
                    &self.key,
                    self.translator.file_result(),
                    "image/",
                    "image/png",
                )
            })
            .map_err(|error| self.error(IMAGE, error).with_request_id(&id, &[&self.key]))?;
        let urls = self
            .wait_image(
                &id,
                status,
                request.settings().count(),
                self.translator.file_result(),
            )
            .await?;
        Ok(self.image_response(id, urls))
    }
}

impl Backend<dyn crate::registry::Translator<VideoRequest>> {
    /// Native input bypasses a registered translator while preserving the queue envelope.
    fn translated(
        &self,
        request: &VideoRequest,
        validation_only: bool,
    ) -> Result<Value, RathError> {
        if self.provider == Provider::WaveSpeed
            && let crate::video::VideoInput::Native { payload } = request.input()
        {
            if !request.prompt().is_empty() || !payload.is_object() {
                return Err(request::invalid(
                    "Native video input requires an empty prompt and an object payload",
                ));
            }
            crate::registry::prepare::native(request.provider_config())?;
            let mut fields = crate::llm::native_defaults(
                request
                    .provider_config()
                    .cloned()
                    .unwrap_or_else(|| json!({})),
                self.defaults.as_ref(),
            );
            fields = crate::llm::native_defaults(payload.clone(), Some(&fields));
            if let Some(object) = fields.as_object() {
                crate::registry::translation::validate_fields(object)?;
            }
            return Ok(fields);
        }
        crate::registry::translation::fields_with_mode(
            self.translator.as_ref(),
            &self.model,
            request,
            self.defaults.as_ref(),
            request.provider_config(),
            validation_only,
        )
        .map(Value::Object)
    }
}

impl VideoBackend for Backend<dyn crate::registry::Translator<VideoRequest>> {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        self.translated(request, true)
            .map(drop)
            .map_err(|error| self.error(SUBMIT, error))
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        self.submit_with_headers(request, &HeaderMap::new()).await
    }

    /// Sends one validated payload and returns the provider-bound receipt.
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let fields = self
            .translated(request, false)
            .map_err(|error| self.error(SUBMIT, error))?;
        let (id, _) = self
            .submit_job(fields, request.webhook_url(), headers, SUBMIT)
            .await?;
        self.receipt(id, JobOperation::Video)
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        self.poll_with_headers(receipt, &HeaderMap::new()).await
    }

    /// Checks receipt identity before fetching and decoding a single job status.
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, RathError> {
        self.poll_job(
            receipt,
            headers,
            &JobOperation::Video,
            POLL,
            self.translator.file_result(),
        )
        .await?
        .finish(|urls| async {
            Ok(
                VideoResponse::new(urls.into_iter().map(|url| VideoData::Url { url }).collect())
                    .with_provider(self.provider.clone())
                    .with_provider_model(&self.model)
                    .with_provider_request_id(&receipt.id),
            )
        })
        .await
    }
}
