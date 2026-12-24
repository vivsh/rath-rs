# Rath

Rath is a Rust library for applications that use AI models from more than one provider. A voice application, for example, can transcribe a recording, send the transcript to a language model, and synthesize its reply. Each step has its own typed client. You choose the provider and model for each step, and your application decides how the outputs fit together.

Rath handles provider requests, credentials, response decoding, and job status checks. Your application owns conversation history, tool execution, media storage, and decisions about when to retry or wait. Model features, input limits, and account access still depend on the endpoint you select.

[Crate on crates.io](https://crates.io/crates/rath-rs) · [Published API reference](https://docs.rs/rath-rs) · [Examples](examples/)

## Working with clients

### Create a client for one model

Add Rath to your project. The Rust crate is imported as `rath`. When upgrading from 0.3, review the [factory changes](#migrating-factory-registrations), [local module changes](#migrating-local-callers-to-04) and [image job receipts](#wavespeedai-krea-and-replicate). Projects upgrading from 0.3.6 or earlier should also review the [queued job lifecycle](#submit-once-and-resume-a-queued-job).

```toml
[dependencies]
rath = { package = "rath-rs", version = "0.4.4" }
```

Start with the options for the capability you need. Calling `create` binds the model and prepares a reusable client. For remote providers, the first generation happens when you invoke the client.

```rust
use rath::llm::{LlmOptions, LlmOutput, Message};

async fn describe_scene() -> Result<(), rath::RathError> {
    let client = LlmOptions::default()
        .with_max_output_tokens(100)
        .create("openai:///gpt-4o")
        .await?;

    let messages = [Message::user("Describe a street market at dawn in one sentence.")];
    let response = client.execute(&messages).await?;
    if let LlmOutput::Output(value) = response.output {
        println!("{value}");
    }
    Ok(())
}
```

A model URL takes the form `provider:///model`. The scheme selects an adapter and the path identifies the model or endpoint. Keep the full path for nested names such as `fal:///fal-ai/flux/schnell` and `openrouter:///anthropic/claude-sonnet-4.5`. Use `base_url` to specify a custom server, for example `ollama:///qwen3:8b?base_url=http://localhost:11434`.

Set credentials before creating the client. The built-in adapters read `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `FAL_KEY`, `WAVESPEED_API_KEY`, `KREA_API_KEY`, `REPLICATE_API_TOKEN`, or `ELEVENLABS_API_KEY` as appropriate. Ollama can use `OLLAMA_API_KEY` for an authenticated server. Use a query such as `?api_key_env=TEAM_FAL_KEY` to select another environment variable by name.

### Read generation metadata

Import `GenerationMetadata` to read a completed response's provider, echoed model, request ID, token usage, and reported charge. The same code works with chat, embeddings, images, video, speech, transcription, generated audio, and voice previews.

```rust
use rath::GenerationMetadata;

fn print_charge(response: &impl GenerationMetadata) {
    match response.provider_cost() {
        Some(cost) => println!("{} {}", cost.amount(), cost.currency()),
        None => println!("Provider did not report a charge"),
    }
}
```

OpenRouter chat, image, transcription, and completed video responses expose `usage.cost` in USD when supplied. A reported zero is a valid amount. For streams, read the completed response. For queued jobs, read the successful result. One charge covers all artifacts in that result.

Use `fetch_provider_cost().await` for a charge that may require a lookup. It returns an existing charge immediately. For a completed fal generation with a request ID, it reads `FAL_BILLING_KEY` and makes one request to fal’s Billing Events API. Use a billing-enabled key for the account that generated the output. fal’s default search window is the past 24 hours. An empty result gives `Ok(None)`. Permission and decoding failures give `Err`. Attaching the amount to the response retains it for a later synchronous read. [fal Billing Events](https://fal.ai/docs/platform-apis/v1/models/billing-events)

For WaveSpeedAI, the same method uses `WAVESPEED_BILLING_KEY` to look up the exact prediction and returns the net USD charge, including any refund. A missing or unsettled charge gives `Ok(None)`. Krea and Replicate generation results leave the charge absent. [WaveSpeedAI Billing](https://wavespeed.ai/docs/check-billings)

```rust
use rath::{GenerationMetadata, RathError};
use rath::images::ImageResponse;

async fn record_cost(mut image: ImageResponse) -> Result<ImageResponse, RathError> {
    if let Some(cost) = image.fetch_provider_cost().await? {
        image = image.with_provider_cost(cost);
    }
    Ok(image)
}
```

Other built-in adapters return an absent charge when the provider supplies only token, character, or duration measurements.

### Choose options once and supply inputs per call

Options hold settings you want to reuse, such as an LLM's output budget. Requests hold individual inputs, such as the text to speak or the duration of a sound. Use typed fields for controls Rath models. Where exposed, `provider_config` accepts native settings for a specific adapter. Supported keys and values can differ even between models from one provider.

| Capability | Built-in adapters | Call and delivery |
| --- | --- | --- |
| [Language models](#language-models) | OpenAI, Anthropic, Gemini, OpenRouter, Ollama | `execute` or `execute_stream` |
| [Embeddings](#embeddings) | OpenAI, Gemini, Ollama, optional local FastEmbed | `embed` returns vectors |
| [Images](#images) | Fal, Gemini, OpenRouter, WaveSpeedAI, Krea, Replicate | `submit` returns images or a receipt. `generate_image` waits for images. |
| [Video](#video) | Fal, Gemini Veo, OpenRouter, WaveSpeedAI, Krea, Replicate | `submit` returns a receipt |
| [Face detection](#local-face-detection) | Local ONNX with YuNet or AnimeFace | `execute` returns face rectangles and scores |
| [Head and body pose](#local-head-and-body-pose) | Local ONNX with 6DRepNet or YOLOX-Pose-m | `execute` returns head angles or body keypoints |
| [Local media](#local-media) | Native Rust still images, FFmpeg and ffprobe for audio/video | `execute(request)` returns a verified file or a typed measurement |
| [Speech synthesis](#speech-synthesis) | OpenAI, Gemini, ElevenLabs, Fal, OpenRouter, WaveSpeedAI, optional local Supertonic and Kokoro | `submit` returns audio or a receipt |
| [Transcription](#transcription) | OpenAI, Gemini, Fal, OpenRouter, WaveSpeedAI (registered structured-result mappings), optional local Whisper | `submit` returns text or a receipt |
| [Voice design](#voice-design) and [voice cloning](#voice-cloning) | ElevenLabs, Fal | Each client's `submit` returns its typed output or a receipt |
| [Sound effects](#sound-effects) | Fal, OpenRouter, WaveSpeedAI | `submit` returns audio or a receipt |
| [Music](#music) | Fal, WaveSpeedAI | `submit` returns audio or a receipt |

### Attach an HTTP header to one call

Use `with_provider_header` on a client to correlate a request with work in your application. It returns a one-use handle. Other calls can use the same client concurrently with their own headers.

```rust
use rath::{JobReceipt, RathError, audio::music::{MusicClient, MusicRequest}};

async fn submit_music(
    music: &MusicClient,
    prompt: String,
    work_id: &str,
) -> Result<JobReceipt, RathError> {
    music.with_provider_header("X-Correlation-Id", work_id)?
        .submit(&MusicRequest::new(prompt))
        .await
}
```

The header goes on the selected HTTP request and stays out of the input JSON. To annotate a later status check, use `music.with_provider_header("X-Correlation-Id", work_id)?.poll(&receipt).await`. For LLM streaming, the header goes on the POST that opens the stream. Automatic result reads, media downloads and webhook key lookups receive no caller headers. Annotated requests stop at redirects.

Chain the builder to add distinct headers. Duplicate names are rejected case-insensitively. Invalid HTTP names or values and transport-managed fields such as `Authorization`, `Host` and `Content-Type` return a validation error before dispatch. Local FastEmbed inference and custom backends without header support return `UnsupportedCapability`.

### Submit once and resume a queued job

A queued submission returns a serializable `JobReceipt`. Save it **before the first poll**, together with the model locator and a reference to the account that submitted it. Receipts can contain private provider metadata and, for some voice operations, the original transcript. Keep them in trusted storage.

Images, sound, music, speech, transcription, voice design, and voice cloning use `Submission<T>`. For speech, `Complete` contains a ready `SpeechResponse` and `Queued` contains the receipt. Built-in music routes currently return queued receipts. Video returns a receipt directly.

These two functions can run in different processes. The first caller stores a queued receipt using Serde. After a restart, the second caller deserializes it and checks the job once using the same model, queue origin, and account.

```rust
use rath::{JobReceipt, JobStatus, RathError, Submission};
use rath::audio::speech::{SpeechOptions, SpeechRequest, SpeechResponse};

const MODEL: &str = "fal:///fal-ai/kokoro/american-english";

async fn start(text: String) -> Result<Submission<SpeechResponse>, RathError> {
    let client = SpeechOptions::default().create(MODEL).await?;
    client.submit(&SpeechRequest::new(text.into())).await
}

async fn resume(saved: &JobReceipt) -> Result<JobStatus<SpeechResponse>, RathError> {
    let client = SpeechOptions::default().create(MODEL).await?;
    client.poll(saved).await
}
```

| What the caller receives | What to do |
| --- | --- |
| `Ok(JobStatus::Queued { .. })` or `Running { .. }` | Schedule a later check. Both can carry a provider retry hint. Queued can also carry a queue position. |
| `Ok(JobStatus::Succeeded(output))` | Use or persist the typed output. A completed check may fetch a result or download media to produce it. |
| `Ok(JobStatus::Failed(error))` | Record the provider's confirmed failure of this job. |
| `Err(error)` from `poll` | Inspect the failed check. After a transient status or download failure, reuse the same receipt. |
| `ErrorKind::AcceptanceUnknown` from `submit` | The paid request may have reached the provider. Reconcile it before authorizing another submission. |

For upgrades from 0.3.6, replace capability-specific submit/get methods, one-call voice methods, and video's `wait_video` and `generate_video` helpers with the lifecycle above. Existing stored jobs need the original provider, exact model, operation, and job ID when migrating to `JobReceipt`. Third-party media backends also need the new trait signatures. [Executable restart example](tests/queued_speech.rs)

### Request a completion webhook

Fal supports per-request callbacks for Music, Sound, speech synthesis, transcription, Voice Design, Voice Clone, and Video. Set an absolute HTTPS callback URL on the request. Rath sends it in the queue submission query as `fal_webhook`. An unsupported backend returns `UnsupportedCapability` before submitting.

```rust
use http::HeaderMap;
use rath::{RathError, Submission, fal::verify_webhook};
use rath::audio::{generation::AudioResponse, music::{MusicOptions, MusicRequest}};

async fn submit_music(prompt: String, callback_url: String) -> Result<Submission<AudioResponse>, RathError> {
    let music = MusicOptions::default().create("fal:///fal-ai/elevenlabs/music").await?;
    music.submit(&MusicRequest::new(prompt).with_webhook_url(callback_url)).await
}

async fn callback_job_id(headers: &HeaderMap, raw_body: &[u8]) -> Result<String, RathError> {
    verify_webhook(headers, raw_body).await
}
```

Save the receipt contained in `Submission::Queued` returned by `submit_music`. In the callback handler, pass the original headers and exact body bytes to the verifier. It checks fal’s signature and timestamp and returns the queue ID for both success and failure, even when the payload is unavailable. Match that ID to a receipt your application owns, then call `poll` for the typed outcome. Handle repeat deliveries idempotently.

### Verify callbacks through a registry

Use named bindings when an application handles callbacks from multiple providers or projects. Choose the binding in the HTTP route and pass the original headers and body. For Gemini and OpenRouter, configure signing with the provider and supply the signing secret through the named environment variable.

```rust
use http::HeaderMap;
use rath::{RathError, registry::{ProviderRegistry, WebhookBinding}};

fn providers() -> Result<ProviderRegistry, RathError> {
    ProviderRegistry::with_builtins()
        .with_webhook_binding("fal-media", WebhookBinding::Fal)?
        .with_webhook_binding("gemini-video", WebhookBinding::GeminiVideo {
            signing_secret_env: "GEMINI_VIDEO_WEBHOOK_SECRET".into(),
        })?
        .with_webhook_binding("openrouter-video", WebhookBinding::OpenRouterVideo {
            signing_secret_env: "OPENROUTER_VIDEO_WEBHOOK_SECRET".into(),
        })
}

async fn fal_job_id(
    providers: &ProviderRegistry,
    headers: &HeaderMap,
    raw_body: &[u8],
) -> Result<String, RathError> {
    providers.verify_webhook("fal-media", headers, raw_body).await
}
```

Look up the saved receipt by binding and verified job ID. Reopen the original model-bound client and poll the receipt. Applications can implement `WebhookVerifier` to register additional providers through the same API.

For WaveSpeedAI and Replicate, use `WebhookBinding::WaveSpeed { signing_secret_env }` and `WebhookBinding::Replicate { signing_secret_env }`. Set the named environment variable to the provider's signing secret. For Krea, register `WebhookBinding::Krea { webhook_url }` with the exact URL supplied in `VideoRequest::with_webhook_url`. Rath verifies Krea signatures against its public keys.

## Client guide

### Language models

`rath::llm::LlmClient` takes a slice of messages. Pass the conversation you want the model to see on each call. `execute` returns an `LlmResponse` with either a final value or tool calls. If the model requests a tool, the application runs it and includes its result in the next conversation turn.

Use `LlmOptions` to set a preamble, tools, thinking level, response format, or output token limit. `ResponseFormat` supports text, JSON, and JSON Schema. Applications that require schema conformance should validate the returned JSON. If generation exhausts the configured output budget, Rath reports `OutputLimitReached`.

For interactive output, consume `execute_stream` with `futures_util::StreamExt`. Display `TextDelta` as it arrives and collect tool fragments by their stream index. Use the `Completed` response for final output and tool execution. A stream can fail after displaying partial text.

`estimate_tokens` estimates the full request locally. `count_tokens` asks a supported provider for its count. The corresponding `*_content_tokens` methods measure a standalone message. Estimates can differ from a model's tokenizer. [Streaming and tool-call example](examples/llm_streaming.rs)

### Embeddings

`rath::embeddings::EmbeddingClient` turns one text or an ordered batch into dense vectors. Use `EmbedRequest::new` for one input and `EmbedRequest::batch` for several. A successful batch returns one vector per input, in the same order.

```rust
use rath::embeddings::{EmbedRequest, EmbeddingOptions};

async fn embed_labels() -> Result<(), rath::RathError> {
    let client = EmbeddingOptions::default()
        .create("openai:///text-embedding-3-small").await?;
    let request = EmbedRequest::batch(["street market".into(), "train station".into()]);
    let response = client.embed(&request).await?;
    println!("{} vectors", response.embeddings.len());
    Ok(())
}
```

Dimensions, retrieval tasks, titles, and instructions depend on the adapter. For local CPU inference, enable the `fastembed` Cargo feature, supply a model cache directory through `FastEmbedOptions`, and select a `fastembed:///` model. Runtime model downloads require explicit opt-in. Building the feature can separately download ONNX Runtime binaries. [Embedding probe](examples/embedding_probe.rs)

### Images

`ImageRequest` carries a prompt, ordered reference images, and output settings. For a text-only request with provider defaults, call `generate_image(&ImageRequest::new(prompt))`. The result contains URLs or MIME-labelled base64 in `response.images`.

```rust
use rath::images::{Canvas, ImageData, ImageFormat, ImageOptions, ImageRequest, ImageSettings};

async fn compose(
    route: &str,
    subject: ImageData,
    setting: ImageData,
) -> Result<Vec<ImageData>, rath::RathError> {
    let settings = ImageSettings::default()
        .with_canvas(Canvas::aspect_ratio(4, 3))
        .with_count(2)
        .with_format(ImageFormat::Png);
    let request = ImageRequest::new("Place the subject from image 1 in the setting from image 2.".into())
        .with_references([subject, setting])
        .with_settings(settings);
    let client = ImageOptions::default().create(route).await?;
    Ok(client.generate_image(&request).await?.images)
}
```

The same request works with `fal:///blackforestlabs/flux-3/klein/edit-image`, `fal:///bytedance/seedream/v5/pro/edit`, and `openrouter:///qwen/qwen-image-3-pro`. Use `Canvas::exact(width, height)` when pixel dimensions matter, or combine a supported aspect ratio with a model-defined resolution tier. Omitted settings use provider defaults.

```rust
use rath::images::{Canvas, ImageSettings, ResolutionTier};

let settings = ImageSettings::default()
    .with_canvas(Canvas::aspect_ratio(16, 9))
    .with_resolution(ResolutionTier::new("2K")?);
```

`VideoSettings` uses the same `ResolutionTier` type (also exported from `rath::video`). A tier such as `2K` selects the model’s named pixel budget. It may combine with an aspect ratio, but conflicts with an exact canvas or a legacy image size. Case-insensitive matching preserves the provider’s spelling. Unsupported tiers fail preflight; distinct labels such as `512` and `0.5K` are matched individually.

| Model family | Portable geometry | Ordered references | Output count and encoding |
| --- | --- | --- | --- |
| fal FLUX.3 Klein and FLUX.2 Klein 9B | Exact pixels or supported ratio preset | Edit routes accept up to 10 and 4 respectively | 1–4, PNG/JPEG/WebP |
| fal Seedream 5 Pro | Exact pixels or supported ratio preset | Up to 10 on the edit route | 1–6, PNG/JPEG |
| fal GPT Image 2 | Exact pixels or supported ratio preset | Up to 16 on the edit route | 1–10, PNG/JPEG/WebP |
| fal Nano Banana 2 and Pro | Supported aspect ratios and resolution tiers (Nano Banana 2 also supports 0.5K) | Up to 14 on the edit routes | 1–4, PNG/JPEG/WebP |
| OpenRouter Qwen Image 3 Pro | Exact pixels or supported aspect ratio and 1K/2K tiers | Up to 3 | 1–6, PNG |
| Gemini native Image | Model-supported aspect ratios and resolution tiers | Inline PNG/JPEG/WebP on supported models | Single requested output, provider-selected encoding |
| WaveSpeedAI Z-Image Turbo | Exact canvas, 256–1536 pixels per axis | Text-to-image route | One, PNG/JPEG/WebP |
| Krea 3 | Supported aspect ratios and 1K/2K/4K tiers (default 1K) | Text-to-image route | One, provider-selected encoding |
| Replicate FLUX.1 Schnell | Supported aspect ratios | Text-to-image route | 1–4, PNG/JPEG/WebP |

For a masked edit, call `ImageRequest::new(prompt).with_masked_edit(source, mask)` on `fal:///openai/gpt-image-2/edit`. Supply a binary mask matching the source dimensions. White marks the region to edit and black marks the region to retain. This route accepts one source for masked editing. Rath passes the supplied images through and leaves their pixel contents and dimensions for the provider to inspect.

For planning, `client.validate_plan(&request, expected_reference_count)` checks known requirements before all guidance images exist. The count covers only the ordered references. `client.validate(&request)` checks the complete portable request locally. Generation validates automatically. Unsupported combinations fail before submission. An explicitly requested count is checked on the response. A short batch returns an error without a second generation call.

Use `ImageOptions::with_provider_config` for native defaults and `ImageRequest::with_provider_config` for per-call overrides. A native field that duplicates an explicit portable control causes a validation error. A fal Nano Banana request can use a portable aspect ratio alongside a typed or native resolution. The legacy `with_size` builder accepts provider-specific labels. Choose either that builder or portable geometry and resolution settings.

Existing serialized requests still load. Rust callers that accessed fields directly can read them with getters such as `request.prompt()` and `request.provider_config()`. Custom image backends opt into portable controls through `ImageBackend::validate_plan`. Register a compatible model to reuse an existing adapter’s rules for a new endpoint. [Gemini media example](examples/gemini_media.rs) · [OpenRouter Images API](https://openrouter.ai/docs/guides/overview/multimodal/image-generation)

### Video

Build a `VideoRequest` once and select the model when creating the client. `VideoSettings` can request a duration in whole seconds, a canvas (aspect ratio or exact pixels), and generated audio. Omit a setting to accept the model default. This example works with `fal:///fal-ai/veo3.1/fast/first-last-frame-to-video`, `openrouter:///google/veo-3.1`, and `gemini:///veo-3.1-generate-preview` when both frames are inline PNG or JPEG images.

```rust
use rath::{JobReceipt, RathError};
use rath::images::ImageData;
use rath::video::{Canvas, VideoInput, VideoOptions, VideoRequest, VideoSettings};

async fn animate(model: &str, opening: ImageData, closing: ImageData)
    -> Result<JobReceipt, RathError>
{
    let request = VideoRequest::new(
        "The boat leaves the dock and enters the fog.".into(),
        VideoInput::ImageToVideo { start_image: opening, end_image: Some(closing) },
    )
    .with_settings(VideoSettings::default()
        .with_duration_seconds(8)
        .with_canvas(Canvas::exact(1280, 720))
        .with_generate_audio(true));

    let client = VideoOptions::default().create(model).await?;
    client.submit(&request).await
}
```

Use `client.validate(&request)` to check a candidate model locally. Submission checks compatibility automatically. Unsupported roles or output settings return `UnsupportedCapability` before a generation request. Use `with_provider_config` for native options such as a seed. Specifying the same output control through both interfaces returns `Validation`. A request to generate an eight-second video sets the provider's duration control. Exact playback timing depends on the model.

| Input | How Rath uses the media |
| --- | --- |
| `TextToVideo` | Generates from a prompt. Add ordered guidance with `with_reference` for reference-to-video. |
| `ImageToVideo` | Uses the opening image and optional closing image as boundary frames. An opening-only route rejects a closing image. |
| `SpeechToVideo` | A supplied `AudioData` recording drives the performance. A portrait is optional in the request and required by some mappings. |
| `VideoToVideo` | Transforms a source `VideoData` clip. Supply a separate `AudioData` recording only on routes that accept one. |
| `ExtendVideo` | Continues the supplied clip. On compatible mappings, duration is the length of the new segment. |
| `DialogueToVideo` | Uses a still image or video and two or more positional audio tracks with explicit playback order. |
| `ReferenceToVideo` | Existing reference-only requests keep their original representation. OpenRouter Seedance 2.0 and 2.5 accept mixed lists with HTTPS video references. Fal Seedance 2.5 US accepts ordered images or ordered videos and rejects a mixed list. Gemini Veo 3.1 and Fast accept up to three inline images for eight-second clips. |
| `MotionTransfer` and `LipSync` | Keep the character image and driving video, or source video and speech track, in distinct roles on compatible fal endpoints. |
| `Native` | Supplies the full native input on supported fal, OpenRouter and WaveSpeed routes. Use native controls and references inside the payload. |

Canvas and audio support depend on the route. For example, fal Seedance image-to-video takes its aspect ratio from the opening frame. Gemini Veo always generates audio and rejects an explicit request for silent output. An application can bind another route to the same verified contract through a model catalogue. Custom backends opt into portable controls and reference guidance by implementing `VideoBackend::validate`. [fal Seedance schema](https://fal.ai/models/bytedance/seedance-2.5/us/image-to-video/api) · [Gemini Veo parameters](https://ai.google.dev/gemini-api/docs/veo#veo-model-parameters) · [OpenRouter video catalog](https://openrouter.ai/api/v1/videos/models)

`VideoRequest` fields are private. Use `new` and the consuming builders to construct a request, and `prompt()`, `input()`, `references()`, `reference_order()`, `settings()`, `webhook_url()`, and `provider_config()` to inspect it. Older saved requests deserialize with empty settings and retain the default ordered-reference behavior.

A successful poll returns a `VideoResponse` containing one or more videos. Gemini Veo returns a Google URI that requires authenticated download. Verify the destination before attaching a Google API key.

OpenRouter results prefer signed links when `raw_metadata.urls` is present and nonempty. Download those links without credentials. Otherwise, Rath returns OpenRouter's authenticated content URLs, including the output index. Use the key only on the configured OpenRouter origin and disable redirects on the authenticated download. `raw_metadata.usage` carries provider-reported cost when available. [OpenRouter downloads](https://openrouter.ai/docs/guides/overview/multimodal/video-generation#downloading-the-video)

For a typed `VideoEvent`, pass the original headers and body to `VideoClient::parse_webhook`. Gemini Veo uses a separately registered project webhook and a configured signing secret. [Veo examples](examples/gemini_video.rs)

OpenRouter accepts a per-request `.with_webhook_url(url)`. To use its typed parser, set `webhook_signing_secret_env` in the client options' `provider_config` to the environment variable that holds the workspace signing secret. A [named binding](#verify-callbacks-through-a-registry) can authenticate the job ID even when the callback omits the video. [OpenRouter webhooks](https://openrouter.ai/docs/guides/overview/multimodal/video-generation#webhooks)

#### Speech, video edits and common references

Register a mapping for each verified schema or URL family. The following examples use the [fal Kling Avatar v2 Pro](https://fal.ai/models/fal-ai/kling-video/ai-avatar/v2/pro/api) and [WaveSpeed Kling O3 edit](https://wavespeed.ai/docs/docs-api/kwaivgi/kling-video-o3-std/video-edit) field names. Use hosted media that meets each endpoint’s format, size and duration limits. The flat mappings check roles and field collisions. They do not inspect remote files or enforce provider-specific limits such as the four-image maximum on this edit route.

```rust
use rath::audio::generation::AudioData;
use rath::images::ImageData;
use rath::registry::ProviderRegistry;
use rath::video::{VideoData, VideoInput, VideoOptions, VideoReference, VideoRequest, VideoTranslator};
use rath::{JobReceipt, RathError};

fn routes() -> Result<ProviderRegistry, RathError> {
    ProviderRegistry::with_builtins()
        .with_video_translator(
            "fal:///fal-ai/kling-video/ai-avatar/v2/pro",
            VideoTranslator::speech("image_url", "audio_url"),
        )?
        .with_video_translator(
            "wavespeed:///kwaivgi/kling-video-o3-std/video-edit",
            VideoTranslator::edit("video").with_image_references("images"),
        )
}

async fn speak(registry: &ProviderRegistry, portrait: ImageData, dialogue: AudioData)
    -> Result<JobReceipt, RathError>
{
    let client = registry.video("fal:///fal-ai/kling-video/ai-avatar/v2/pro",
        VideoOptions::default()).await?;
    let request = VideoRequest::new("Speak softly.".into(), VideoInput::SpeechToVideo {
        image: Some(portrait),
        audio: dialogue,
    });
    client.submit(&request).await
}

async fn edit(registry: &ProviderRegistry, source: VideoData, scene: ImageData)
    -> Result<JobReceipt, RathError>
{
    let client = registry.video("wavespeed:///kwaivgi/kling-video-o3-std/video-edit",
        VideoOptions::default()).await?;
    let request = VideoRequest::new(
        "Match the background of <<<video_1>>> to <<<image_1>>>.".into(),
        VideoInput::VideoToVideo { video: source, audio: None },
    ).with_reference(VideoReference::Image(scene));
    client.submit(&request).await
}
```

Use `VideoTranslator::generate().with_audio("audio")` for portrait-free speech or `VideoTranslator::edit("video").with_audio("audio")` for edits with a recording. The recording is independent of `with_generate_audio`, which controls output synthesis. A speech request or edit with input audio may omit the prompt by passing an empty string when the model permits it.

Append `VideoReference::Image`, `Video` or `Audio` in prompt order. Enable the corresponding arrays with `with_image_references`, `with_video_references` or `with_audio_references`. For a prompt that requires guidance, start with `VideoTranslator::references("images")`. Only map multiple kinds to the same array when the endpoint accepts mixed URIs in that order. A request mixing kinds mapped to separate arrays fails locally. Use a custom translator for structured lists, named characters or model-specific checks. Custom translators must inspect `request.references()` and reject unsupported combinations.

Older requests load without changes. Upgrade workers before sending the new fields or variants to them. Older readers can ignore supplemental references on familiar inputs. Save the returned receipt and reopen the same model and account to poll without resubmitting.

### WaveSpeedAI, Krea, and Replicate

For restartable image jobs, call `ImageClient::submit` and save the returned `Submission::Queued(receipt)` immediately. Reopen the same provider, model and API base with the original account and call `client.poll(&receipt).await?` once per check. The application owns the account binding. Rath cannot infer it from an API key. Receipts preserve the requested count and encoding. Rath checks the count and any inline MIME types. A URL alone cannot verify the encoding.

```rust
use rath::{Submission, images::{ImageOptions, ImageRequest}};

let client = ImageOptions::default().create(model_url).await?;
match client.submit(&ImageRequest::new(prompt)).await? {
    Submission::Complete(images) => store_images(images).await?,
    Submission::Queued(receipt) => save_job(account_id, model_url, &receipt).await?,
}
```

The storage functions belong to your application. Direct fal, Gemini and OpenRouter image calls return `Complete`. The three providers below return a receipt on acknowledgement. For a single call, `generate_image` handles an immediate result or waits up to two minutes after acknowledgement and includes the job ID on timeout. Existing exhaustive matches on `JobOperation` need an `Image { count, format }` arm. [Executable restart tests](tests/queued_images.rs)

`VideoClient::submit` returns a receipt directly. Keep it for later polls or to correlate a [verified callback](#verify-callbacks-through-a-registry).

| Credential | Image model URL | Image-to-video model URL |
| --- | --- | --- |
| `WAVESPEED_API_KEY` | `wavespeed:///wavespeed-ai/z-image/turbo` | `wavespeed:///wavespeed-ai/wan-2.2/image-to-video` |
| `KREA_API_KEY` | `krea:///image/krea/krea-3` | `krea:///video/minimax/hailuo-02` |
| `REPLICATE_API_TOKEN` | `replicate:///black-forest-labs/flux-schnell` | `replicate:///minimax/video-01` |

WaveSpeed Wan accepts hosted opening and optional closing frames for 5 or 8 seconds. Krea Hailuo-02 accepts an opening and optional closing frame for 6 or 10 seconds, with 1080p limited to 6 seconds. Replicate Hailuo takes one opening frame for a six-second clip. Use the opening frame to set the aspect ratio and `VideoSettings::with_resolution(ResolutionTier::new("720p")?)` for WaveSpeed Wan or `768p`/`1080p` for Krea Hailuo-02. Native resolution settings remain supported. The three video routes are silent.

### Speech synthesis

`rath::audio::speech::SpeechClient` turns text or an existing recording and an optional `Voice` into `SpeechResponse { data, mime_type, .. }`. Store or play the returned bytes according to the MIME type. OpenAI, Gemini, native ElevenLabs, and OpenRouter deliver audio directly. Fal and WaveSpeed deliver receipts and download the audio when a poll observes completion.

For OpenAI, select `openai:///tts-1` and supply a voice such as `Voice::id("openai", "alloy")`. For Gemini speech, a preset such as `Voice::id("gemini", "Kore")` can be combined with supported language and delivery instructions. A voice belongs to a provider or model family. Use its original scope when passing it to synthesis.

For OpenRouter speech, select a catalog model such as `openrouter:///hexgrad/kokoro-82m` and supply a voice such as `Voice::id("openrouter/hexgrad/kokoro-82m", "af_alloy")`. Use `.with_format("mp3".into())` when the model supports MP3. The adapter returns buffered audio through `Submission::Complete`. [OpenRouter Kokoro API](https://openrouter.ai/hexgrad/kokoro-82m)

Use `SpeechSettings` for a speaking-rate multiplier, an explicit language tag, or an output encoding (`SpeechFormat::{Mp3, Wav, Flac}`). Each control is optional. The bound model checks explicit requirements before submission. The same saved request works with both MiniMax 2.8 routes:

```rust
use rath::{RathError, Submission};
use rath::audio::{
    speech::{SpeechFormat, SpeechOptions, SpeechRequest, SpeechResponse, SpeechSettings},
    voice::Voice,
};

async fn narrate(model_url: &str, voice: Voice) -> Result<Submission<SpeechResponse>, RathError> {
    let request = SpeechRequest::new("The last train leaves at nine.".into())
        .with_voice(voice)
        .with_settings(SpeechSettings::default().with_speed(0.9).with_format(SpeechFormat::Mp3))
        .with_provider_config(serde_json::json!({ "voice_setting": { "emotion": "sad" } }));

    let client = SpeechOptions::default().create(model_url).await?;
    client.submit(&request).await
}
```

Choose `fal:///fal-ai/minimax/speech-2.8-hd` or `fal:///fal-ai/minimax/speech-2.8-turbo` and pass the same scoped voice, such as `Voice::id("fal/minimax/speech-2.8-hd", "Wise_Woman")`. Both accept MP3 or FLAC and speeds from 0.5 to 2.0. Use `language_boost` as a native recognition hint. An explicit spoken-language requirement is unsupported on these two routes. [HD schema](https://fal.ai/models/fal-ai/minimax/speech-2.8-hd/api) · [Turbo schema](https://fal.ai/models/fal-ai/minimax/speech-2.8-turbo/api)

Other verified mappings include WAV and explicit language on direct Gemini speech, speed and all three encodings on OpenAI TTS-1, and speed and MP3 on OpenRouter Kokoro. `client.validate(&request)` checks the selected contract locally. Custom speech backends opt into portable controls through `SpeechBackend::validate`. [OpenRouter Kokoro speech contract](https://openrouter.ai/api/v1/audio/speech/models/hexgrad/kokoro-82m)

`with_provider_config` accepts per-request native options. Native request fields still override client defaults at the top level. A portable setting conflicts with the same native field in either layer, even if both give it the same value. A saved request with the older top-level `language` or string `format` retains its original mapping, including native format names. Use request builders and read accessors such as `input()`, `voice()`, and `settings()` when migrating direct field access.

The existing `audio::tts::Tts*` names and registry `tts` methods are aliases of the speech API. Saved text requests retain their original string-valued input on serialization. Conversion requests use a tagged input and require the updated reader. The constructor accepts `SpeechInput` (use `text.into()` for a string), and the accessor returns the typed input. Synthesis-only backends can use `request.text_input()?` to reject conversion explicitly.

### Local speech and transcription

Enable the optional `local-speech` feature. The ordinary speech and STT clients run CPU inference directly and return `Submission::Complete`. Provision the weights explicitly into an application-owned directory before creating a client. Construction verifies the files and loads the model once. No API keys, FFmpeg, Python runtime or network access are required for inference.

| Model | Package | Model URL | Output or input |
|---|---|---|---|
| Supertonic 3 (INT8) | `Package::Supertonic3` | `sherpa:///supertonic-3` | 44.1 kHz mono WAV, 10 voices (`F1`–`F5`, `M1`–`M5`) |
| Kokoro 82M v1.0 | `Package::Kokoro` | `sherpa:///kokoro-82m` | 24 kHz mono WAV, English and Hindi voices |
| Whisper Large V3 Turbo (Q5_0) | `Package::WhisperTurbo` | `whisper:///whisper-large-v3-turbo` | Inline recordings to multilingual text and timestamped segments |

```rust
use rath::{ErrorKind, RathError, Submission, downloads::{self, Package}};
use rath::audio::{
    speech::{SpeechOptions, SpeechRequest, SpeechSettings},
    stt::{SttOptions, SttRequest, SttSettings},
    voice::Voice,
};

async fn local_speech(model_root: &std::path::Path) -> Result<(), RathError> {
    let tts = SpeechOptions::default()
        .with_model_dir(downloads::install(Package::Kokoro, model_root).await?)
        .create(rath::local_models::KOKORO).await?;
    let request = SpeechRequest::new("आज meeting के बाद घर चलेंगे।".into())
        .with_voice(Voice::id("sherpa/kokoro-82m", "hf_alpha"))
        .with_settings(SpeechSettings::default().with_language("hi"));
    let Submission::Complete(speech) = tts.submit(&request).await? else {
        return Err(RathError::new(ErrorKind::InvalidResponse, "expected local speech"));
    };
    let stt = SttOptions::default()
        .with_model_dir(downloads::install(Package::WhisperTurbo, model_root).await?)
        .create(rath::local_models::WHISPER_TURBO).await?;
    let request = SttRequest::new(speech.mime_type, speech.data)
        .with_settings(SttSettings::default().with_language("hi"));
    let Submission::Complete(transcript) = stt.submit(&request).await? else {
        return Err(RathError::new(ErrorKind::InvalidResponse, "expected local transcript"));
    };
    println!("{}", transcript.text);
    Ok(())
}
```

For Supertonic use the corresponding package, URL and voice scope `sherpa/supertonic-3`. Both synthesizers accept speed multipliers from 0.5 to 2.0. Kokoro uses a native English and Hindi phonemizer, with voices `af_heart` (US English), `bf_emma` (UK English), `hf_alpha` and `hf_beta` (Hindi female), `hm_omega` and `hm_psi` (Hindi male). Specify `hi` for Hindi or mixed-script Hinglish and supply Hindi words in Devanagari. A voice from the wrong language, an unsupported format or instructions, and native per-request settings fail explicitly. A request without a voice uses the default appropriate for the selected language.

Whisper accepts inline WAV, MP3, FLAC, Ogg Vorbis and AAC recordings. Omit the language to use model detection. It returns the full transcription and `raw_metadata` containing the detected language and segments with `start_seconds`, `end_seconds` and `text`. The local decoder downmixes and resamples to 16 kHz, handling recordings longer than the model's individual 30-second inference window. Hosted URLs require caller-managed download. Local clients report their model and provider, with no provider-reported billing data or queued receipt.

The optional client-level `with_provider_config(serde_json::json!({ "threads": 2 }))` selects a positive CPU thread count up to the available parallelism. The default uses at most four. Native inference runs on Tokio blocking workers. Build the feature with a C/C++ compiler and CMake. Sherpa's native shared libraries are acquired during the build and must be available on the executable's dynamic-library search path when deploying outside Cargo. This permits using the local speech and FastEmbed runtimes in the same binary. When running the full suite with doctests on macOS, include the build profile directory on the library search path, for example `DYLD_LIBRARY_PATH="$PWD/target/debug${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" cargo test --all-features` after building the feature.

To run the real-model regressions against an application-owned directory (downloading any missing packages):

```sh
RATH_LOCAL_SPEECH_MODELS=/path/to/models cargo test --features local-speech --test local_speech -- --ignored --test-threads=1
```

### Speech-to-speech conversion

Submit an existing spoken recording and a scoped target voice. Fal's ElevenLabs Voice Changer accepts an audio URL or inline data. Native ElevenLabs voice changer models `eleven_multilingual_sts_v2` and `eleven_english_sts_v2` accept MIME-labelled inline audio through multipart, with scope `elevenlabs`.

```rust
use rath::{RathError, Submission};
use rath::audio::{
    generation::AudioData,
    speech::{SpeechInput, SpeechOptions, SpeechRequest, SpeechResponse},
    voice::Voice,
};

async fn dub(audio_url: String, voice_id: String) -> Result<Submission<SpeechResponse>, RathError> {
    let request = SpeechRequest::new(SpeechInput::SpeechToSpeech {
        audio: AudioData::Url { url: audio_url },
    }).with_voice(Voice::id("fal/elevenlabs", voice_id));
    let client = SpeechOptions::default()
        .create("fal:///fal-ai/elevenlabs/voice-changer").await?;
    client.submit(&request).await
}
```

Conversion uses the same speech receipt, response, and retry contract as synthesis. Unsupported input roles or controls fail preflight. [Fal voice changer schema](https://fal.ai/models/fal-ai/elevenlabs/voice-changer/api) · [ElevenLabs voice changer API](https://elevenlabs.io/docs/api-reference/speech-to-speech/convert)

WaveSpeed supports `wavespeed:///minimax/speech-2.8-hd` for synthesis with a scoped voice ID, and `wavespeed:///elevenlabs/voice-changer` for conversion from a hosted recording. Use `Voice::id("wavespeed/minimax/speech-2.8-hd", "Wise_Woman")` for the MiniMax preset. For hosted inputs, `rath::wavespeed::upload(model_url, "audio/wav", &bytes).await?` uploads the recording separately. Rath never uploads implicitly during validation or submission.

### Transcription

Use `SttSettings::with_language` when you know the language spoken on a recording. For example, this Hindi WAV request works with `fal:///fal-ai/wizper`, `fal:///fal-ai/elevenlabs/speech-to-text/scribe-v2`, or `openai:///whisper-1`. Choose the route when creating the client.

```rust
use rath::{RathError, Submission};
use rath::audio::stt::{SttOptions, SttRequest, SttResponse, SttSettings};

async fn transcribe(model_url: &str, wav: Vec<u8>) -> Result<Submission<SttResponse>, RathError> {
    let request = SttRequest::new("audio/wav".into(), wav)
        .with_settings(SttSettings::default().with_language("hi"));
    let client = SttOptions::default().create(model_url).await?;
    client.submit(&request).await
}
```

Wizper receives `language: "hi"`, Scribe receives `language_code: "hin"`, and Whisper receives the multipart form field `language=hi`. Whisper returns `Submission::Complete`. Both fal routes return `Submission::Queued`: save the receipt and poll on the original model. Read `SttResponse::text` for the transcript and `raw_metadata` for any native timing or speaker information.

Use lowercase language codes. Omission preserves the model’s default, including Wizper’s English default. For explicit automatic detection on Wizper, omit the portable language and use native `{"language": null}`. `client.validate(&request)` checks the selected model and language locally. An unsupported model or language returns `UnsupportedCapability`. Gemini supports direct original-language transcription with the portable language omitted.

Keep route-specific defaults in `SttOptions::with_provider_config`, such as Scribe’s `{"tag_audio_events": false}`. Use `SttRequest::with_provider_config` for native per-call overrides. An explicit portable language conflicts with its mapped native key in either layer, even for equal or null values. Existing saved requests keep their native behavior. [Wizper schema](https://fal.ai/models/fal-ai/wizper/api) · [Scribe v2 schema](https://fal.ai/models/fal-ai/elevenlabs/speech-to-text/scribe-v2/api) · [OpenAI transcription API](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create)

OpenRouter's transcription endpoint accepts inline WAV, MP3, FLAC, M4A, Ogg, WebM and AAC through the same `SttRequest` (Bytes or Base64). Choose `openrouter:///openai/whisper-large-v3` for example. For word timing, add native `{"response_format":"verbose_json","timestamp_granularities":["word"]}`. The direct response retains provider timing metadata, generation ID, reported token usage and exact USD cost when present. Applications can also register the reusable `SttTranslator::openrouter()` mapping. [OpenRouter transcription](https://openrouter.ai/blog/tutorials/transcription-on-openrouter/)

Use `SttRequest::from_audio(AudioData::Url { url })` for hosted routes. WaveSpeed supports `wavespeed:///wavespeed-ai/openai-whisper`, `wavespeed:///wavespeed-ai/openai-whisper-turbo`, `wavespeed:///wavespeed-ai/heartmula/transcribe-lyrics`, `wavespeed:///elevenlabs/scribe-v2` and `wavespeed:///elevenlabs/scribe-v3` directly. Both Scribe versions were verified with actual completed predictions. Scribe accepts ISO 639-1 or ISO 639-3 language hints and retains word timings and speaker labels in response metadata. Whisper uses HTTPS audio locations and explicit supported language codes. Additional registered `SttTranslator` mappings must return the structured transcript shape. Previously saved raw-byte requests continue to load as `AudioData::Bytes` and serialize in their original form. Use `request.audio()` to inspect the recording.

### Voice design

`rath::audio::voice_design::VoiceDesignClient` takes a description of the desired voice and the exact words to speak. The completed `VoiceDesignResponse` contains previews you can audition and save before choosing one.

With Fal's `fal-ai/qwen-3-tts/voice-design/1.7b`, the selected preview supplies an audio sample and transcript for cloning. Native ElevenLabs design can instead return a temporary registration token. Call `register_voice` on the designer with the selected preview, a name, and the required voice description to create a reusable ElevenLabs identity.

For example, the same design request works with `elevenlabs:///eleven_multilingual_ttv_v2` and `elevenlabs:///eleven_ttv_v3` when the description is 20–1,000 characters and the preview text is 100–1,000 characters. Both accept a native `seed`. Call `client.validate(&request)` to check the selected model's request and webhook requirements locally. Explicit design language is supported on Qwen for its supported language tags.

### Voice cloning

`rath::audio::voice_clone::VoiceCloneClient` accepts a `VoiceCloneRequest` built from reference recordings. The completed output is a scoped `Voice` that a compatible TTS client can consume with `TtsRequest::with_voice`.

Fal's `fal-ai/qwen-3-tts/clone-voice/1.7b` requires one sample and its exact transcript and returns an embedding. Native `elevenlabs:///ivc` accepts one or more samples and requires a name. It can create a remote voice that needs verification. Rath returns an error with provider evidence if verification is required. The application owns selection, storage of private recordings and identities, and cleanup of remote resources.

A single transcribed recording can also go to `fal:///fal-ai/minimax/voice-clone`, which returns a MiniMax voice ID. To switch between Qwen and MiniMax, supply a recording that meets both models’ requirements, leave the name and noise reduction unset, and change the URL passed to `VoiceCloneOptions::create`. Poll any existing receipt on its original model.

```rust
use rath::audio::{
    voice::VoiceSample,
    voice_clone::{VoiceCloneOptions, VoiceCloneRequest, VoiceCloneSettings},
};

async fn clone_on_minimax(sample: VoiceSample) -> Result<rath::Submission<rath::audio::voice::Voice>, rath::RathError> {
    let request = VoiceCloneRequest::new(vec![sample])
        .with_settings(VoiceCloneSettings::default().with_noise_reduction(true));
    let client = VoiceCloneOptions::default()
        .with_provider_config(serde_json::json!({ "need_volume_normalization": true }))
        .create("fal:///fal-ai/minimax/voice-clone").await?;
    client.validate(&request)?;
    client.submit(&request).await
}
```

MiniMax and ElevenLabs IVC accept explicit `true` and `false`. Qwen rejects either choice before submission. Omission leaves the provider default or native option in effect, including for previously saved requests. Native request options override client defaults. Combining portable noise reduction with its native key in either layer returns a validation error. The keys are `noise_reduction` on MiniMax and `remove_background_noise` on ElevenLabs. [MiniMax clone schema](https://fal.ai/models/fal-ai/minimax/voice-clone/api) · [ElevenLabs IVC schema](https://elevenlabs.io/docs/api-reference/voices/ivc/create)

WaveSpeed's MiniMax cloning route accepts one HTTPS reference recording. Set your caller-owned voice ID on `VoiceCloneRequest` with `with_name("Narrator-123".into())` and create the client with `wavespeed:///minimax/voice-clone`. Rath submits once and saves the requested identity in the queued receipt. The provider returns an audio preview on completion; the clone client validates that result and returns a reusable voice scoped to the WaveSpeed MiniMax HD/Turbo family. The request uses the provider's documented preview model and an included short preview phrase, which may be overridden with native `text`. The provider manages voice lifetime and account-specific identity. Older clone receipts retain their existing wire shape. [WaveSpeed MiniMax cloning](https://wavespeed.ai/docs/docs-api/minimax/voice-clone)

### Sound effects

A `SoundRequest` describes one effect. The same one-shot brief can run on any of the following models by changing the URL passed to `create`.

| Model URL | Target duration | Seamless looping | Delivery |
| --- | --- | --- | --- |
| `fal:///fal-ai/elevenlabs/sound-effects/v2` | 0.5–22 s | Supported | Queued |
| `fal:///elevenlabs/sound-effects/v3` | 0.5–30 s | Supported | Queued |
| `fal:///fal-ai/stable-audio-3/small/sfx/text-to-audio` | 1–120 s | Unsupported | Queued |
| `openrouter:///bytedance-seed/seed-audio-1-5` | Model chooses | Unsupported | Direct MP3 or PCM |
| `wavespeed:///elevenlabs/sound-effects-v3` | 0.5–30 s | Supported | Queued |

```rust
use rath::{RathError, Submission};
use rath::audio::generation::AudioResponse;
use rath::audio::sound::{SoundOptions, SoundRequest};

async fn station_effect(model_url: &str) -> Result<Submission<AudioResponse>, RathError> {
    let request = SoundRequest::new("A distant train whistle".into());
    SoundOptions::default().create(model_url).await?.submit(&request).await
}
```

Match `client.submit(&request).await?` on `Submission::Complete(audio)` or `Submission::Queued(receipt)`. Code that previously received a bare receipt must handle both outcomes. Custom sound backends now return `Result<Submission<AudioResponse>, RathError>` from their submission methods. Seed returns MIME-labelled base64 audio in the original call. For fal, save the receipt and poll it to obtain an audio URL or, with Stable Audio's native `sync_mode`, inline audio. Existing serialized requests and queued receipts remain usable.

Use `request.with_settings(SoundSettings::default().with_duration_seconds(8.0).with_looped(true))` for an eight-second seamless loop. Both ElevenLabs models accept it. False permits an ordinary effect. Omission defers to the model or native options. `client.validate(&request)` checks the selected route locally, and submission enforces the same checks. Unsupported durations, required loops and callbacks on direct models fail before the generation request.

Keep model-specific defaults in `SoundOptions::with_provider_config` and per-call overrides in `SoundRequest::with_provider_config`. For example, Stable Audio accepts native `seed` and `output_format`; Seed Audio accepts `response_format` and `speed`. Stable Audio maps the brief to `prompt` and the portable duration to `duration`. Seed Audio sends the brief as a bracketed sound cue in `input`. An explicit portable control conflicts with its native key in either layer. Legacy request fields keep their precedence. [Stable Audio schema](https://fal.ai/models/fal-ai/stable-audio-3/small/sfx/text-to-audio/api) · [Seed Audio API and cue examples](https://openrouter.ai/bytedance-seed/seed-audio-1-5/llms.txt)

### Music

Build a musical brief once and choose its model when creating the client. This request works with either `fal:///elevenlabs/music/v2.5` or `fal:///fal-ai/ace-step/prompt-to-audio`. Both accept the native safety-checker option.

```rust
use rath::{RathError, Submission};
use rath::audio::{generation::AudioResponse, music::{MusicDuration, MusicOptions, MusicRequest, MusicSettings}};

async fn score(model_url: &str) -> Result<Submission<AudioResponse>, RathError> {
    let request = MusicRequest::new("A quiet piano trio under the station farewell.".into())
        .with_settings(MusicSettings::default()
            .with_duration(MusicDuration::TargetSeconds(30.0))
            .with_instrumental(true))
        .with_provider_config(serde_json::json!({"enable_safety_checker": true}));

    let client = MusicOptions::default().create(model_url).await?;
    client.submit(&request).await
}
```

Choose the timing contract the score needs. `client.validate(&request)` checks it locally. Submission runs the same checks before sending the request.

| fal music model | Supported duration | Instrumental control |
| --- | --- | --- |
| Eleven Music original, v2, v2.5 | `TargetSeconds`, 3–600 s | Native instrumental flag |
| ACE-Step prompt-to-audio | `TargetSeconds`, 5–240 s | Native instrumental flag |
| MiniMax Music 3 | `MaxSeconds`, 1–300 s | Instrumental marker, or typed `with_lyrics` for vocals (native lyrics also supported) |
| Lyria 3.5 | `PromptHintSeconds`, positive seconds | The portable instrumental requirement is unsupported |

Omit either setting to use the model's defaults or native options. An explicit `false` permits vocals. A model that cannot honor the requested timing mode, range or instrumental requirement returns `UnsupportedCapability`. Save and poll a queued receipt to obtain the generated audio URL. Custom direct music backends can return `Submission::Complete`.

Native request options override model-bound defaults from `MusicOptions::with_provider_config`. Put model-specific choices, such as ACE-Step’s `number_of_steps`, in those defaults when the same request travels between models. A portable setting that duplicates a native field in either layer returns a validation error. Existing saved requests and the original `with_duration_seconds` and `with_instrumental` builders keep their endpoint-specific behavior. Custom backends opt into portable controls through `MusicBackend::validate`. [Eleven Music v2.5 API](https://fal.ai/models/elevenlabs/music/v2.5/api) · [ACE-Step API](https://fal.ai/models/fal-ai/ace-step/prompt-to-audio/api)

WaveSpeed's `minimax/music-3.0` supports lyrics and instrumental mode. Its `mureka-ai/mureka-v7.6/generate-song` route supports exact lyrics and one to three tracks with MP3, WAV or FLAC output. Use `MusicSettings::default().with_count(2).with_format(AudioFormat::Wav)` with the latter. Registered music translators can map the same settings to other providers.

Confirm the output modality when choosing audiovisual routes. Some catalogued video-to-audio models actually return a video containing generated sound. For example, WaveSpeed's MMAudio v2 public examples return MP4 output. Register a `VideoTranslator::edit("video")` mapping for this contract if your workflow needs the complete video.

Completed sound and music results expose `AudioResponse::audios()` in provider order. For a single-artifact workflow, use `single_audio()?`, which checks that exactly one artifact was returned. Count requirements survive serialization and receipt restoration. Existing single-output results and uncounted music receipts retain their legacy serialized shape. [Mureka generation](https://wavespeed.ai/docs/docs-api/mureka-ai/mureka-v7.6/generate-song)

### Audio source and references

Sound and music share `AudioInput` and `AudioData`. Their default input is `AudioInput::TextToAudio`. Use `with_input(AudioInput::AudioToAudio { audio })` to specify a primary recording, and append guidance with `with_reference(audio)` in order. Music also supports `with_lyrics` for exact lyrics, including Unicode and line breaks. Blank lyrics or an explicit instrumental-only requirement conflict with typed lyrics. Choose a compatible mapping for the supplied roles.

```rust
use rath::audio::{
    generation::{AudioData, AudioInput},
    music::{MusicOptions, MusicRequest, MusicTranslator},
};
use rath::{RathError, Submission, audio::generation::AudioResponse};
use rath::registry::ProviderRegistry;

async fn adapt(source: AudioData) -> Result<Submission<AudioResponse>, RathError> {
    let registry = ProviderRegistry::with_builtins()
        .with_music_translator(
            "fal:///fal-ai/ace-step/audio-to-audio",
            MusicTranslator::edit("tags", "audio_url").with_lyrics("lyrics"),
        )?;
    let request = MusicRequest::new("soft piano, acoustic".into())
        .with_input(AudioInput::AudioToAudio { audio: source })
        .with_lyrics("रात ढले\nहम चलें")
        .with_provider_config(serde_json::json!({"original_tags": "pop"}));
    registry.music("fal:///fal-ai/ace-step/audio-to-audio", MusicOptions::default())
        .await?.submit(&request).await
}
```

[ACE-Step edit schema](https://fal.ai/models/fal-ai/ace-step/audio-to-audio/api). For models that accept a single reference, add `with_audio_reference("audio_url")` to a compatible sound or music translator. For models that accept an ordered URI array, use `with_audio_references("audio_urls")`. Separate source and reference fields must map to distinct keys.

Register a compatible image or video translator with a shared resolution mapping, for example `CanvasMapping::default().with_aspect_ratio("aspect_ratio").with_resolution_tiers("resolution", ["480p", "720p", "1080p"])`. The application chooses the supported tier labels for the model. For an exact width-height array, use `with_exact_size("canvas_size", SizeEncoding::Array)`.

The same registry supports `SpeechTranslator::synthesize` or `SpeechTranslator::convert`, `SoundTranslator::generate` or `SoundTranslator::edit`, `MusicTranslator::generate` or `MusicTranslator::edit`, and `SttTranslator::transcribe`. Register them through `with_speech_translator`, `with_sound_translator`, `with_music_translator` or `with_stt_translator`. Built-in audio translation transports are fal and WaveSpeed for all four, and OpenRouter for speech, sound and transcription. OpenRouter’s speech endpoint accepts text input.

Music mappings declare the duration semantics with `with_duration` (target), `with_duration_milliseconds`, `with_max_duration`, or `with_prompt_duration`. Sound and music also support `AudioInput::ImageToAudio` and `AudioInput::VideoToAudio` through `from_image` and `from_video`. Speech mappings support a scoped target recording using `with_voice_reference` and an exact transcript using `with_reference_text`. Both speech and transcription translators accept explicit language vocabulary mappings with `with_language_map`. Preflight rejects unsupported roles, field collisions and incompatible duration semantics before dispatch. Existing saved sound and music requests restore with the default text input, no references and no typed lyrics. Use the updated reader for requests carrying these new fields.

## Advanced usage

### Inspect a provider failure

Every capability returns `RathError`. Branch on `error.kind()` for a portable classification. Use `http_status()`, `provider_code()`, `request_id()`, and `retry_after()` when you need provider-specific evidence. An unsupported capability can mean that a provider lacks the operation or that the selected model cannot represent a requested control.

`response_body()` gives explicit access to captured bytes, which may be incomplete or contain private prompts, transcripts, or media URLs. Keep bodies and successful `raw_metadata` in access-controlled diagnostics. Error detail depends on the transport. For example, Gemini's LLM SDK can discard raw bytes and headers before Rath receives the error.

### Choose how to add a model

| What the model needs | API |
| --- | --- |
| Existing built-in route | Use `Options::create` or load `ModelCatalog::builtin()` into your registry. |
| Same provider, verified identical request and response contract | Bind the model to the same named definition in your catalogue. |
| Different input fields, same transport and result format | Register a [translator](#register-model-input-translators) for the URL pattern. |
| Extra native settings | Use `with_provider_config` where supported. For a complete video payload, `VideoInput::Native` bypasses translation on supported routes. |
| Different authentication, execution, polling or response decoding | Register a [capability factory](#register-a-provider-factory) and return a client built with `from_backend`. |

Built-in Krea and Replicate image and video clients accept application translators with their respective transport conventions. Replicate locators may include a 64-character version hash. Native video payload support remains transport-dependent. To implement your own protocol, register an appropriate factory first and set `ACCEPTS_TRANSLATORS` only when it handles the selected mapping.

### Model catalogues

`ProviderRegistry::with_builtins()` enables built-in transports. Load the built-in catalogue for historical model contracts and an application catalogue for the models your application selects.

```rust
use rath::catalog::{ModelCatalog, ModelEntry};
use rath::registry::{CanvasMapping, ProviderRegistry};
use rath::video::{VideoOptions, VideoTranslator};
use rath::RathError;

async fn client() -> Result<rath::video::VideoClient, RathError> {
    let catalogue = ModelCatalog::new()
        .with_translator(
            "animate",
            VideoTranslator::animate("image")
                .with_canvas(CanvasMapping::default().with_aspect_ratio("aspect_ratio")),
        )?
        .with_model(ModelEntry::new("wavespeed:///studio/animate").with_translator("animate"))?;
    let providers = ProviderRegistry::with_builtins()
        .with_catalog(&ModelCatalog::builtin())?
        .with_catalog(&catalogue)?;
    providers.video("wavespeed:///studio/animate", VideoOptions::default()).await
}
```

The application can use `ModelCatalog::from_json` to load the same definitions from a versioned JSON file. `serde_json::to_string_pretty` serializes a catalogue for inspection and editing. Definition names are local to a catalogue. Metadata is available for application model selection and is independent of actual provider-reported charges. Tool and output policies are supported by `LlmTranslator`; retrieval task mappings, dimensions and truncation policies use `EmbeddingTranslator`.

A later catalogue replaces an exact binding for the same capability and canonical URL, or the same family pattern and guard. Explicit registered translators have priority over exact bindings, which have priority over family rules. Ambiguous matches and unsupported selected mappings return diagnostics before dispatch. The default-enabled `builtin-catalog` feature contains the historical model catalogue. Disable it for application-owned model bindings; transports and reusable mapping definitions remain available. Standalone `Options::create` uses applicable built-in declarations when the feature is enabled.

Native transports with specialized wire contracts use a `ProtocolBinding`. Its `ProtocolPreset` selects a provider and capability. The binding's parameters declare model-specific controls such as allowed image dimensions, video roles and duration, speech speed and encoding, transcription vocabulary, and voice identity and result layouts. The same profile can serve multiple models with different settings. General-purpose translators remain the simplest option for endpoints that accept field mappings. Local model locators are available from `rath::local_models` and selected independently of the catalogue; pinned model packages are provisioned by `rath::downloads`. Catalogue validation rejects incompatible capabilities and unsupported native role declarations before opening a client. Image mappings declare minimum and maximum standalone reference counts independently. A masked edit carries its source separately. For flat video endpoints, `VideoReferenceFields` and `MotionTransferFields` describe the input fields and required controls. `FrameInterpolation` describes optional playback-cadence controls, while inline-image profiles declare accepted MIME types and encoded size limits. `ThinkingMapping::GeminiBudgets` and `ThinkingMapping::GeminiLevels` allow each LLM catalogue binding to map portable reasoning depths to the model’s supported values.

For example, an application can declare a queued voice clone with its own identity scope, recording field and result layout:

```rust
use rath::catalog::{
    ModelCatalog, ModelEntry, ProtocolBinding, ProtocolPreset,
    VoiceCloneMapping, VoiceCloneResult,
};

fn voice_catalogue() -> Result<ModelCatalog, rath::RathError> {
    let mut binding = ProtocolBinding::new(ProtocolPreset::FalVoiceClone);
    binding.parameters.voice_clone = Some(VoiceCloneMapping::single(
        "studio/voices",
        "recording",
        VoiceCloneResult::Id { field: "voice_id".into() },
    ));
    ModelCatalog::new()
        .with_translator("studio-voice", binding)?
        .with_model(
            ModelEntry::new("fal:///studio/clone").with_translator("studio-voice"),
        )
}
```

Use `VoiceDesignMapping` for sample text, description bounds, language mappings and the preview layout. Use `VoiceCloneMapping` for sample representation, limits, name and noise-reduction fields, identity scope and returned ID, embedding or caller-selected ID. The selected transport determines whether preview registration or queued delivery is available. Set a compatible speech mapping's voice scope to use the resulting voice. Definitions are validated when registered, and saved receipts can be reopened with the same catalogue.


### Register model input translators

Register the URL pattern and the mapping together. Use the same model URLs to open clients as usual. These sample families illustrate the syntax. Choose patterns for endpoints whose inputs and response protocols you have verified.

```rust
use rath::images::ImageTranslator;
use rath::registry::ProviderRegistry;
use rath::video::{VideoClient, VideoOptions, VideoTranslator};
use rath::RathError;

async fn video(url: &str) -> Result<VideoClient, RathError> {
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator(
            "wavespeed:///**/image-to-video",
            VideoTranslator::frames("image", "last_image").with_duration("duration"),
        )?
        .with_video_translator(
            "wavespeed:///**/text-to-video",
            VideoTranslator::generate().with_duration("duration"),
        )?
        .with_video_translator("openrouter:///studio/**", VideoTranslator::openrouter())?
        .with_image_translator(
            "fal:///studio/**/edit",
            ImageTranslator::compose("image_urls").with_count("num_images"),
        )?;
    registry.video(url, VideoOptions::default()).await
}
```

Use an exact path or one `**` segment matching zero or more complete segments. Paths are case-sensitive. Leave credentials and query parameters out of registration. They belong on the client URL. A whole-provider pattern such as `fal:///**` covers every model in the registered capability.

Two ordinary rules for the same provider and capability must be disjoint. For example, `fal:///studio/**` and `fal:///**/frames` overlap at `fal:///studio/frames`. Registration reports both rules and the conflicting path. For an exception, use a guard.

```rust
use rath::registry::ProviderRegistry;
use rath::video::VideoTranslator;
use rath::RathError;

fn providers() -> Result<ProviderRegistry, RathError> {
    ProviderRegistry::with_builtins()
        .with_video_translator_if(
            "fal:///studio/**",
            |id| id != "studio/special",
            VideoTranslator::animate("image_url"),
        )?
        .with_video_translator(
            "fal:///studio/special",
            VideoTranslator::frames("opening", "closing"),
        )
}
```

Only a matching pattern applies translator path validation, which runs before any guard. Unrelated registrations leave external locators such as `studio:///org/model%2Bv2` unchanged. Two matching rules at the same priority fail at client construction. One explicit match takes precedence over a catalogue mapping. Zero matches use the selected catalogue binding or the transport’s generic behavior. The client retains only the selection and can outlive the registry. Standalone `Options::create` uses its own default registry.

| Registration (also available with the `_if` suffix) | Built-in transports |
| --- | --- |
| `with_image_translator`, `with_video_translator` | fal, OpenRouter, WaveSpeed, Krea, Replicate |
| `with_tts_translator`, `with_sound_translator` | fal, OpenRouter, WaveSpeed |
| `with_stt_translator` | fal, WaveSpeed, OpenRouter |
| `with_music_translator` | fal, WaveSpeed |

Use `VideoTranslator::animate` for one opening frame, `motion_transfer` for a character image and driving video, and `extend` for an existing clip. The duration of an extension is the length of the appended segment. `dialogue_image` and `dialogue_video` map the positional tracks and declared playback order in `VideoInput::DialogueToVideo`. They validate the track count and order. Flat presets accept controls only when explicitly bound.

For mixed video references, the default preserves the order of the entire list. Set `VideoRequest::with_reference_order(ReferenceOrder::PerKind)` when the model takes separate image, video and audio arrays and interleaving is immaterial. The singular reference builders require one item; the plural builders accept ordered arrays.

Image presets accept text alone (`generate`), one image (`edit`), an ordered list (`compose`), or the source and mask (`masked_edit`). They validate pending reference counts before media is available and encode supplied references only when constructing the actual request. Pending plans never submit a request. `ImageTranslator::openrouter()` encodes the normalized image reference envelope and supports `output_format` for routes advertising compatible encodings. `VideoTranslator::openrouter()` supports verified generation, reference, edit, extension and speech-driven routes with HTTPS video and audio references. For dedicated endpoints that infer the task and reject an explicit task field (such as Runway Aleph 2), register `VideoTranslator::openrouter_implicit_task()`. `openrouter_upscale()` accepts a promptless source-video request. Select the preset only for a compatible endpoint.

#### Shared wire encodings

```rust
use rath::registry::{CanvasMapping, DurationEncoding, DurationField, FieldPath, PromptField, SizeEncoding};
use rath::images::ImageTranslator;
use rath::video::VideoTranslator;
use rath::audio::speech::SpeechTranslator;

let video_mapper = VideoTranslator::generate()
    .with_duration(DurationField::new("duration")
        .with_encoding(DurationEncoding::SecondsWithUnit)
        .with_allowed_values([4.0, 6.0, 8.0]))
    .with_aspect_ratio("aspect_ratio");

let image_mapper = ImageTranslator::edit("image")
    .with_prompt(PromptField::Optional("prompt".into()))
    .with_canvas(CanvasMapping::default()
        .with_exact_size("size", SizeEncoding::TimesSeparated));

let speech_mapper = SpeechTranslator::synthesize("text")
    .with_voice(FieldPath::nested(["voice_setting", "voice_id"]))
    .with_speed(FieldPath::nested(["voice_setting", "speed"]));
```

The portable request still specifies seconds and `Canvas`. Duration mappings check declared values or ranges and can emit numeric seconds, strings, strings with an s suffix, or milliseconds. Canvas mappings can emit equivalent ratio labels, explicit provider presets, exact dimension strings or objects, or separate width and height fields. Exact dimensions conflict with native aspect ratios or resolution tiers, and typed ratios or tiers conflict with native exact dimensions. Ratios and resolution tiers can be combined. The checked writer merges mapped nested siblings with effective native configuration and rejects conflicting paths in either native layer, including defaults hidden by request overrides. Use `PromptField::Forbidden` for media operations which accept no prompt.

For special controls, pass a deterministic synchronous closure or implement `Translator<R>`. Validation and submission can both run the mapping. Reject unsupported roles and settings explicitly.

```rust
use rath::registry::{InputFields, ProviderRegistry, Translator};
use rath::video::{VideoRequest, VideoTranslator};
use rath::{ErrorKind, RathError};
use serde_json::json;

fn checked_video() -> Result<ProviderRegistry, RathError> {
    ProviderRegistry::with_builtins().with_video_translator(
        "fal:///studio/**/animate",
        |model: &str, request: &VideoRequest, fields: &mut InputFields| {
            if fields.get_native("tier") == Some(&json!("preview"))
                && request.settings().duration_seconds().is_some_and(|s| s > 5)
            {
                return Err(RathError::new(ErrorKind::Validation, "preview limit is five seconds"));
            }
            VideoTranslator::animate("opening")
                .with_duration("seconds")
                .translate(model, request, fields)
        },
    )
}
```

`InputFields` merges native client defaults and request overrides. Read effective controls with `get_native`. Use `take_native` only for deliberate replacement. `insert` rejects conflicting names. Rath checks transport fields before dispatch and supplies credentials and callbacks. A mapping error stops submission. `VideoInput::Native` bypasses translation. The provider still owns response decoding and job protocols. Reopen the original binding for saved jobs. Translated speech voices use the target `provider/model` scope.

### Register a provider factory

Implement `rath::registry::ProviderFactory<O>` for the capability's options type. The associated `Client` must match that capability. A factory can implement several pairs, and each pair is registered independently.

- `ProviderRegistry::new()` starts empty. Only explicitly registered pairs are enabled.
- `ProviderRegistry::with_builtins()` supplies Rath's default capability factories. An explicit factory replaces one provider and capability pair, even if Rath has no default for that pair.
- A duplicate binding fails. A rejected request never retries through a different factory. Standalone `Options::create` continues to use Rath's defaults.

| Register with | Options | Client |
| --- | --- | --- |
| `with_llm_factory` | `LlmOptions` | `LlmClient` |
| `with_embeddings_factory` | `EmbeddingOptions` | `EmbeddingClient` |
| `with_image_factory` | `ImageOptions` | `ImageClient` |
| `with_video_factory` | `VideoOptions` | `VideoClient` |
| `with_tts_factory` | `TtsOptions` | `TtsClient` |
| `with_stt_factory` | `SttOptions` | `SttClient` |
| `with_sound_factory` | `SoundOptions` | `SoundClient` |
| `with_music_factory` | `MusicOptions` | `MusicClient` |
| `with_voice_design_factory` | `VoiceDesignOptions` | `VoiceDesignClient` |
| `with_voice_clone_factory` | `VoiceCloneOptions` | `VoiceCloneClient` |
| `with_face_detection_factory` | `FaceDetectionOptions` | `FaceDetector` |
| `with_head_pose_factory` | `HeadPoseOptions` | `HeadPoseEstimator` |
| `with_body_pose_factory` | `BodyPoseOptions` | `BodyPoseDetector` |
| `with_object_detection_factory` | `ObjectDetectionOptions` | `ObjectDetector` |

The last four pairs require the corresponding [vision features](#local-vision). A custom factory can inspect the optional path with `options.model_file()` and return a client built with `from_backend`.

A decorator can change options before forwarding to `BuiltinProviderFactory.create`. This calls Rath's constructor directly, so the decorator never re-enters its own registration. URL controls still take precedence. For example, this registry supplies a seed for fal video when the caller omits native defaults.

```rust
use rath::registry::{BuiltinProviderFactory, ProviderRegistry, ProviderFactory};
use rath::video::{VideoClient, VideoOptions};
use rath::{ModelUrl, Provider, RathError};

struct Forward;

impl ProviderFactory<VideoOptions> for Forward {
    type Client = VideoClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    async fn create(&self, url: &ModelUrl, options: VideoOptions)
        -> Result<VideoClient, RathError>
    {
        let mut options = options;
        if options.provider_config.is_none() {
            options = options.with_provider_config(serde_json::json!({"seed": 42}));
        }
        BuiltinProviderFactory.create(url, options).await
    }
}

fn registry() -> Result<ProviderRegistry, RathError> {
    ProviderRegistry::with_builtins().with_video_factory(Provider::Fal, Forward)
}
```

Set `ACCEPTS_TRANSLATORS` only if the factory forwards or consumes the selected application mapper. Image, video, TTS, STT, sound and music options expose `into_parts()` for custom backends. It returns native defaults and the optional mapper. For an external scheme, bind its factory before adding URL patterns. See the [LLM decorator example](examples/factory_decorator.rs) for a factory that only changes the diagnostic name.

### Migrating factory registrations

Rath 0.4 changes how applications register factories. Applications that use standalone `Options::create` and typed client methods retain those calls. For registry-based historical model contracts, also load `ModelCatalog::builtin()`.

| Previous API | Replacement |
| --- | --- |
| One `impl ProviderFactory` with several methods | One `impl ProviderFactory<Options>` per supported capability, each with `type Client` and `create` |
| `registry.register("studio", factory)` | Bind each supported capability with `Provider::External("studio".into())`. Share a factory with `Arc` when needed. |
| `ProviderRegistry::with_builtin_factory(factory)` | Start empty and bind each supported capability across `Provider::builtins()`. This keeps omitted capabilities disabled. |
| Pilot `registry::capability::ProviderFactory` | Import `registry::ProviderFactory` directly. |
| Calling `BuiltinProviderFactory.llm(...)` or another named constructor | Call `BuiltinProviderFactory.create(url, options).await` with typed options. |
| Passing a provider to `with_*_translator` | Pass a [URL pattern](#register-model-input-translators) such as `"wavespeed:///studio/**"`. |
| `Translator::supports` or `preset.when(predicate)` | Narrow the pattern or supply the predicate to `with_*_translator_if`. |
| Returning a JSON map from `translate` | Write through the supplied `&mut InputFields` and return `Result<(), RathError>`. |
| Mapping `ImageRequest` directly | Implement `Translator<ImagePlan<'_>>`. Handle pending references or call `plan.complete()?` to require every input. |

Existing saved jobs keep their operation and model identity. Restore the original account, endpoint and registry bindings. If workers share a queue during an upgrade, route new `JobOperation::Image` receipts only to workers running 0.4 or later. Older workers cannot decode that variant.

For example, a test can intercept LLM construction on every built-in scheme, including aliases such as `claude` through `Provider::Anthropic`. No other capabilities are enabled.

```rust
use rath::{Provider, RathError};
use rath::llm::{LlmClient, LlmOptions};
use rath::registry::{ProviderFactory, ProviderRegistry};
use std::sync::Arc;

fn isolated(
    factory: impl ProviderFactory<LlmOptions, Client = LlmClient> + 'static,
) -> Result<ProviderRegistry, RathError> {
    let shared = Arc::new(factory);
    let mut registry = ProviderRegistry::new();
    for provider in Provider::builtins() {
        registry = registry.with_llm_factory(provider, shared.clone())?;
    }
    Ok(registry)
}
```

### Reuse a verified model contract

A catalogue can associate the same named translator with several compatible model URLs. For example, reuse a historical profile already declared in the built-in catalogue.

```rust
use rath::RathError;
use rath::audio::music::{MusicClient, MusicOptions};
use rath::catalog::{Capability, ModelCatalog, ModelEntry};
use rath::registry::ProviderRegistry;

async fn music_client() -> Result<MusicClient, RathError> {
    let target = "fal:///example/music/v3";
    let catalogue = ModelCatalog::builtin();
    let reference = catalogue.models(Capability::Music)
        .find(|model| model.url() == "fal:///elevenlabs/music/v2")
        .expect("built-in music contract");
    let entry = ModelEntry::new(target).with_translator(&reference.translators()[0]);
    let catalogue = catalogue.with_model(entry)?;
    let registry = ProviderRegistry::with_builtins().with_catalog(&catalogue)?;
    registry.music(target, MusicOptions::default()).await
}
```

The target URL supplies routing, credentials and receipt identity. Reusing a definition supplies the verified request and result contract. The previous `with_compatible_model` API is replaced by direct catalogue bindings. Use the same catalogue revision when restoring queued jobs.

### Supply a custom client

Each capability has a concrete client and a public backend trait. Implement the trait when you want to supply your own transport, local model, or test double. Wrap it in the corresponding client's `from_backend` constructor and pass that client to the same application code. Queued backends that honor the request’s callback URL opt in by returning `true` from `supports_webhook_url`. The default is `false`, including for custom Video backends.

```rust
use rath::{RathError, Submission};
use rath::audio::tts::{TtsBackend, TtsClient, TtsRequest, TtsResponse};

// A test backend that serves a prerecorded WAV fixture.
struct RecordedSpeech(Vec<u8>);

impl TtsBackend for RecordedSpeech {
    async fn submit(&self, _: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        let audio = TtsResponse::new("audio/wav".into(), self.0.clone());
        Ok(Submission::Complete(audio))
    }
}

fn test_client(wav: Vec<u8>) -> TtsClient {
    TtsClient::from_backend(RecordedSpeech(wav))
}
```

A direct speech backend can use the default unsupported `poll` implementation. A queued backend implements `poll`, validates that the receipt belongs to its provider, model and operation, and preserves the difference between a failed check and a confirmed job failure.

A custom HTTP backend can implement its trait’s `*_with_headers` operations to receive the validated `http::HeaderMap`. Read only the metadata for the selected outbound request, stop on redirects, and keep header values out of logs and diagnostics. The default implementation returns `UnsupportedCapability` before dispatch.

### Script an orchestration workflow

Enable the optional `testing` Cargo feature to use `rath::testing::MockScenario`. Scripted backends implement the normal registry and typed client APIs.

```rust
use rath::{JobStatus, RathError, testing::MockScenario, video::*};

async fn mock_workflow() -> Result<(), RathError> {
    const MODEL: &str = "fal:///studio/video";
    let mock = MockScenario::builder()
        .video(MODEL).job("shot-01")
        .running()
        .succeeds(VideoResponse::new(vec![
            VideoData::Url { url: "https://example.test/shot.mp4".into() },
        ]))
        .build()?;

    let providers = mock.registry()?;
    let client = providers.video(MODEL, VideoOptions::default()).await?;
    let receipt = client.submit(&VideoRequest::default()).await?;
    client.poll(&receipt).await?;
    client.poll(&receipt).await?;
    mock.verify()?;
    Ok(())
}
```

Inject `mock.registry()?` into the same application workflow used in production. The mock registry enables scripted factories without enabling built-in transports. Standalone `Options::create` uses the ordinary built-in registry, so workflow tests should construct clients through the injected registry. Script model locators are bare URLs; registry client construction continues to validate URL controls.

Pass the ordinary typed response to an operation such as `llm(MODEL).execute(response)`, `image(MODEL).generate_image(response)` or `speech(MODEL).submit(response)`. The latter scripts an immediate `Submission::Complete`. For capabilities that support both delivery forms, `submit_receipt(receipt)` scripts a concrete queued acknowledgement. Video's `submit(receipt)` scripts its usual receipt return value. Use `job(id)` for a submission with an automatically bound receipt followed by any number of status observations; `running()` emits one running status, `poll(reply)` accepts arbitrary statuses or read errors, `succeeds(output)` and `failed(error)` end the job script, and `finish()` completes it with any preceding observations. A job with no observations scripts submission only. `succeeds(output)` fills known missing provider metadata and, for fal and queued-media providers, the request ID from the scripted receipt. Queued-media responses also retain their bound model. Explicit metadata, including reported zero cost, is preserved. Individually script `poll(id, reply)` when testing an existing or restored receipt or when exact response metadata (including deliberate absence) is required. Blank job and billing identifiers and invalid external billing schemes fail during scenario construction.

Expectations execute in order by default. Use `unordered(|s| ...)` for independent calls or complete queued jobs, with `branch(|b| ...)` for an ordered chain spanning multiple operations or capabilities. A queued job is one ordered branch, so its polls become eligible only after the acknowledgement and preceding polls. Branches can contain nested unordered groups; a group completes when every branch finishes.

Wrap a response in `Reply::ok(response)` to add pure typed request predicates or timing controls. For example, `image(MODEL).generate_image(Reply::ok(response).matching("two references", |r: &ImageRequest| r.references().len() == 2))`. Use `matching_headers` for explicitly supplied headers, `Reply::error(error)` for an operation failure, `Reply::cancelled()` for an invocation expected to remain pending until dropped, and `after(Duration::from_secs(5))` to delay an asynchronous completion. Tokio's paused clock can exercise deadlines without elapsed wall time. On a job script, `matching`, `matching_headers` and `after` configure its submission; individual poll replies can have their own checks and delays. Use `matching_url(description, predicate)` on any model-bound reply to distinguish resolved endpoints or accounts. On a job script, the same locator predicate applies to the submission and every poll, including after registry reconstruction. Locator credentials are excluded from the call trace. Unexpected cancellation fails verification. Synchronous token estimates reject timing controls.

Use `open(())`, `open(Reply::ok(()).matching(...).matching_url(...))` or `open(Reply::error(error))` to expect client construction, validate resolved options and the model locator, or exercise provider fallback. Opening clients remains optional for a capability until the scenario explicitly scripts that capability's construction. Once enabled, each open must match an expectation. Model-specific `validate_with` rules are optional and do not consume scripted operations. Image validation receives an `ImagePlan` including reference counts in pending plans. Register application translators using the same registry methods as in production; the selected translator runs in pure preflight and payload modes. Explicit native video inputs bypass portable mapping.

Every scripted response is consumed once. Unexpected or ambiguous calls fail and are recorded even if the application handles the error. Call `mock.verify()` explicitly after execution. Use `mock.calls()?` to read the invocation trace without media or header contents. Reconstructing the registry retains scenario progress for receipt restoration tests, including request-derived image, music and voice recovery context.

For LLM streaming, pass `ScriptedStream::new(events)?` to `execute_stream`, with provisional events followed by one terminal event. Use `ScriptedStream::cancelled(events)?` for an expected dropped stream after specified provisional events. Use `ScriptedStream::stalled(events)?` to emit the provisional events and then wait indefinitely, allowing an application to exercise a timeout on its next event. All forms can also be wrapped in `Reply::ok` to add checks or timing at stream construction.

For billing, use `providers.fetch_provider_cost(&response).await?`. Reported costs, including zero, are returned before any lookup. Script a lookup with `billing(Provider::Fal, "request-id", None)`, an explicit charge, or a `Reply::error(error)`. Production registries can use the same registry method or register a custom `BillingBackend`. Standalone response billing retains its built-in behavior.

For explicit hosted media upload, use `providers.upload_media(model_url, mime_type, bytes).await?`. The built-in registry supports WaveSpeed, while an application may register a `MediaUploadBackend` for its own provider. Script it using `upload_media(model_url, Reply::ok(hosted_url).matching_upload(description, predicate))`. The standalone `rath::wavespeed::upload` convenience function retains its ordinary behavior. Webhook authentication can be scripted with `webhook(binding, job_id)` or a detailed reply.

`Fixture` also creates ordinary typed generation responses without FFmpeg or the local-media feature. For example, `Fixture::file("fixtures/portrait.png").image().await?`, `Fixture::file("fixtures/line.wav").speech().await?`, `Fixture::file("fixtures/score.mp3").audio().await?`, or `Fixture::file("fixtures/clip.mp4").video().await?`. File extensions and the requested media category determine MIME type (for example, an audio-only WebM or MP4 fixture uses `audio/webm` or `audio/mp4`). Use `Fixture::encoded(mime_type, bytes)` when supplying typed memory data. Unknown extensions, mismatched media categories, missing files and empty data fail explicitly. Fixtures retain the prerecorded encoded content and can be used with ordinary response metadata builders.

With `local-media` enabled, `mock.local()` implements the existing `ExecuteLocal` operations. Use `local().render_sequence(Fixture::file("fixtures/movie.mp4"))` or `Fixture::bytes(...)` for file or buffer outputs. Local measurements accept their ordinary typed result. Use `Reply::ok(result).matching_local(...)` to inspect borrowed local requests. With vision features enabled, detection and pose requests also accept direct typed results or detailed replies through the registry without opening model files.

The [compact API tests](tests/mock_compact_api.rs), [scenario tests](tests/mock_scenario.rs), [interconnected workflow tests](tests/mock_orchestration.rs) and [workflow fidelity tests](tests/mock_workflow_fidelity.rs) cover composition, concurrent work, client fallback, tool results, persisted receipts, uploads, billing, streams and valid media fixtures.

### Register a provider

To select a custom backend by URL, register its [typed factory](#register-a-provider-factory). For example, this application adds a speech endpoint without changing built-in providers.

```rust
use rath::{Provider, RathError};
use rath::audio::tts::{TtsClient, TtsOptions};
use rath::registry::{ProviderFactory, ProviderRegistry};

async fn studio_speech(
    factory: impl ProviderFactory<TtsOptions, Client = TtsClient> + 'static,
) -> Result<TtsClient, RathError> {
    let providers = ProviderRegistry::with_builtins()
        .with_tts_factory(Provider::External("studio".into()), factory)?;
    providers.tts("studio:///narrator", TtsOptions::default()).await
}
```

The registry belongs to the application. Constructed clients own their dependencies and can outlive it.

Rath is available under the [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) license.

## Package downloads

Enable `downloads` for explicit setup of the supported models and executables. Pass the package and an application-owned directory to `downloads::install`. It returns the absolute path of the verified version directory and reuses an intact installation on subsequent calls. A damaged installation produces a diagnostic naming the affected file and preserves it.

```rust
use rath::{
    downloads::{self, Package},
    vision::FaceDetectionOptions,
    processing::MediaProcessorOptions,
};

let weights = downloads::install(Package::YuNet, &data_dir).await?;
let detector = FaceDetectionOptions::default()
    .with_model_file(weights.join("yunet.onnx"))
    .create(rath::local_models::YUNET)
    .await?;

let tools = downloads::install(Package::Ffmpeg, &data_dir).await?;
let media = MediaProcessorOptions::default()
    .with_tools(tools.join("ffmpeg"), tools.join("ffprobe"))
    .create()
    .await?;
```

Rath exposes the model locator constants independently of `builtin-catalog`. Select a package to download verified weights and the corresponding constant to construct its client.

| `downloads::Package` | `local_models` constant | Runtime feature |
|---|---|---|
| `YuNet` | `YUNET` | `local-face-detection` |
| `AnimeFace` | `ANIME_FACE` | `local-face-detection` |
| `SixDRepNet` | `SIXDREPNET` | `local-pose` |
| `YoloxPose` | `YOLOX_POSE` | `local-pose` |
| `YoloxNano` | `YOLOX_NANO` | `local-object-detection` |
| `NanoDetPlusM320` | `NANODET_PLUS_M_320` | `local-object-detection` |
| `Supertonic3` | `SUPERTONIC_3` | `local-speech` |
| `Kokoro` | `KOKORO` | `local-speech` |
| `WhisperTurbo` | `WHISPER_TURBO` | `local-speech` |

The `downloads` feature can provision these files on its own. Enable the corresponding runtime feature to use them. FFmpeg packages are available for [Apple Silicon macOS](https://github.com/shaka-project/static-ffmpeg-binaries/releases/tag/n8.1.2-2) and [GNU/Linux x86-64](https://github.com/jellyfin/jellyfin-ffmpeg/releases/tag/v8.1.3-2).

To run the live download regression tests:

```sh
cargo test --features downloads --test downloads -- --ignored
```

## Local media

Enable the `local-media` Cargo feature and import the processors from `rath::processing`. Use `ImageProcessor::new()` for still images. It reads PNG, JPEG and WebP from files or encoded byte buffers and accepts either kind of destination. Text and image overlays work on stills and video. Use an image overlay for a watermark. Image processing works with an empty PATH.

```rust
use rath::{RathError, images::Canvas, processing::{
    Anchor, Framing, ImageEncoding, ImageProcessor, Overlay, RenderImage, Size,
}};

async fn watermarked_cover(photo: &[u8], logo: &[u8]) -> Result<Vec<u8>, RathError> {
    let mut output = Vec::new();
    let request = RenderImage::new(photo, &mut output)
        .with_fit(Canvas::exact(320, 180), Framing::Cover)
        .with_overlay(Overlay::text("पहला दृश्य").at(Anchor::TopCenter).offset(0, 8))
        .with_overlay(
            Overlay::image(logo)
                .at(Anchor::BottomRight)
                .offset(-8, -8)
                .with_width(Size::percent_of_width(20.0)),
        )
        .with_encoding(ImageEncoding::WebP);
    ImageProcessor::new().execute(request).await?;
    Ok(output)
}
```

Use `.with_crop(Rect::new(x, y, width, height))` to select encoded source pixels before fitting. Contain adds transparent padding and cover crops centrally. PNG is the default output. WebP is lossless. JPEG accepts quality 1–100 and composites transparency onto white. Each operation decodes the encoded result and checks its dimensions before replacing the output buffer or publishing a new file.

An anchor aligns the same point on the overlay and the finished canvas. Signed offsets move that point right and down, and the canvas clips pixels beyond its edges. Later overlays appear above earlier ones. Set the image width or font size in pixels or as a percentage of the canvas width, height, or short edge. Image overlays preserve display aspect. Text uses the bundled Noto Sans and Noto Sans Devanagari by default. Select a custom typeface using `Font::file(&path)` or `Font::bytes(data)`. A font that lacks a required glyph returns an error. [Bundled font licenses](assets/fonts)

Use the same `Overlay::image(...)` and `Overlay::text(...)` builders with `AssembleVideo`. The `.with_overlay(...)` method covers the assembled video. The `.with_overlay_during(0..48, ...)` method covers frames 0 through 47 of the assembled output, or two seconds at 24 fps.

Use `.flip_horizontal()`, `.flip_vertical()`, `.shear_degrees(horizontal, vertical)`, and `.rotate_degrees(clockwise)` on either kind of overlay. Rath sizes the layer first, then applies flips, shear, and rotation around its center in that order. The anchor aligns the transformed bounds. For example, a logo anchored at `Anchor::BottomRight` with `.offset(-24, -24)` keeps a 24-pixel inset after rotation.

To save a full-size image, pass a destination path to `RenderImage::new`. To save a thumbnail, pass the same kind of path to `ImageThumbnail::new` or `VideoThumbnail::new`. Thumbnail bounds preserve the complete picture and its aspect ratio. A smaller source keeps its size. PNG is the default regardless of the filename. Select the encoder explicitly for JPEG or WebP.

```rust
use rath::processing::{ImageEncoding, ImageProcessor, ImageThumbnail, RenderImage, VideoThumbnail};
use std::time::Duration;

let images = ImageProcessor::new();
images.execute(RenderImage::new(photo_bytes, &full_size_png)).await?;
images.execute(
    ImageThumbnail::new(photo_bytes, &preview_webp, 320, 180)
        .with_encoding(ImageEncoding::WebP),
).await?;
media.execute(
    VideoThumbnail::new(&clip, &poster_jpeg, 320, 180)
        .with_timestamp(Duration::from_secs(2))
        .with_encoding(ImageEncoding::Jpeg { quality: 85 }),
).await?;
```

A video thumbnail defaults to the first displayed picture. An explicit timestamp is relative to that picture. Rath accounts for variable frame durations and display rotation. Timestamps at or beyond the picture endpoint return an error. All three requests also accept a mutable byte vector as the destination.

Use `RenderStillClip` to hold a still or move between two `Rect` values. The frame count includes both endpoints. The output defaults to 24 fps and uses an exact even canvas. Supply two in-bounds crops matching that canvas's aspect ratio for a pan or zoom. The same overlay methods place layers on the finished moving picture.

```rust
use rath::{images::Canvas, processing::{AssembleVideo, Effect, Rect, RenderStillClip, Transition}};

media.execute(
    RenderStillClip::new(&photo, &opening, 96)
        .with_canvas(Canvas::exact(1920, 1080))
        .with_pan_zoom(
            Rect::new(0, 0, 1920, 1080),
            Rect::new(320, 180, 1280, 720),
        ),
).await?;

media.execute(
    AssembleVideo::new([opening.as_path(), closing.as_path()], &movie)
        .with_transition_after(0, Transition::dissolve(12))
        .with_effect(Effect::FadeIn { frames: 8 })
        .with_effect(Effect::FadeOut { frames: 8 }),
).await?;
```

The dissolve follows clip zero and overlaps 12 output frames. Two 96-frame clips therefore produce 180 frames. Fades apply to the final picture after overlays and preserve its frame count. A replacement soundtrack uses the edited output timeline.

For audio, video and last-frame extraction, construct a `MediaProcessor` at startup. Its options check FFmpeg and ffprobe on PATH by default and accept explicit paths with `.with_tools(...)`.

```rust
use rath::{RathError, processing::{ExtractLastFrame, MediaProcessorOptions}};
use std::path::Path;

async fn continuity_image(clip: &Path, png: &Path) -> Result<(), RathError> {
    let processor = MediaProcessorOptions::default().create().await?;
    processor.execute(ExtractLastFrame::new(clip, png)).await
}
```

Extraction decodes the primary picture through EOF and writes its final frame as an RGB PNG in display orientation. Renders stage beside the destination, verify their output, and publish with a create-new hard link. The destination directory must support hard links. An existing destination yields `LocalIssue::TargetExists`. Inspect `error.local_media()` for the stage, issue, tool, exit status and bounded stderr. Diagnostic text from the tool can contain private media details.

`RenderImage`, `MixAudio`, `TrimVideo`, `TrimVideoFrames`, `CopyVideoStream`, `AssembleVideo` and `RenderSequence` accept the same single-call execution style. `ProbeMedia`, `MeasurePictureTiming`, `AudioDuration`, `CountAudioSamples`, `DetectAudibleSpan` and `ValidateMedia` inspect existing files. Consumers can implement `ExecuteLocal<R>` for the specific request types they use in tests.

To finish a landscape clip that may have 704 or 720 lines, supply the accepted source sizes and the output canvas. This example centers the original picture on black, drops audio and verifies that the result contains exactly 24 frames.

```rust
use rath::{images::Canvas, processing::TrimVideoFrames};

let canvas = Canvas::exact(1280, 720);
let accepted = [Canvas::exact(1280, 704), canvas];
client.execute(
    TrimVideoFrames::new(&clip, &output, 24, 24)
        .with_padding(canvas)
        .with_allowed_input_sizes(&accepted),
).await?;
```

Use [package downloads](#package-downloads) to provision FFmpeg explicitly, then pass the returned executable paths to `.with_tools(...)`.

## Local vision

Enable `local-face-detection`, `local-pose`, or `local-object-detection` for the vision capabilities you use. For a known file, use the direct constructors below. For configurable model selection, pass the file to `with_model_file` and select a model URL. Both paths use the same ONNX loader. It validates the graph and tensor shapes. Use [package downloads](#package-downloads) to verify the exact weights by checksum. The ONNX backend never downloads weights or invokes FFmpeg. An unknown export, missing file or incompatible graph fails at construction. ONNX URLs reject query parameters. Registry construction alone loads no models.

Use `Options::create` for built-ins or the corresponding registry method (`face_detection`, `head_pose`, `body_pose`, `object_detection`) to include application factories. Reuse each client across requests. To mock one, implement `rath::processing::ExecuteLocal` for the borrowed request and pass the implementation to the client's `from_backend`. See the [face](tests/local_face_detection.rs), [pose](tests/local_pose.rs), and [object detection](tests/local_objects.rs) examples.

### Migrating local callers to 0.4

| Previous API | Replacement |
| --- | --- |
| `rath::local` | `rath::vision` for face and pose APIs, `rath::processing` for processors, `ImageInput`, `Rect`, diagnostics and execution traits |
| `MediaClient`, `LocalMediaOptions`, `CropRect` | `MediaProcessor`, `MediaProcessorOptions`, `Rect` |
| `FaceDetector::human`, `FaceDetector::anime` | Keep the calls under `rath::vision`. Model URLs are `onnx:///yunet` and `onnx:///animeface`. |
| `HeadPoseEstimator::load`, `BodyPoseDetector::load` | Keep the calls under `rath::vision`. Model URLs are `onnx:///6drepnet` and `onnx:///yolox-pose-m`. |

The `onnx` scheme is reserved in every build. Applications that used that external name must choose a new scheme and migrate any stored bindings before upgrading. Existing image inputs, source rectangles, request builders and `execute` calls keep the same behavior.

### Local face detection

Enable the `local-face-detection` feature. Use [package downloads](#package-downloads) for verified provisioning, or download the ONNX files into an application-owned directory and verify the SHA-256 values.

| Detector | Model file | SHA-256 |
| --- | --- | --- |
| Human | [YuNet March 2023](https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx), save as `yunet.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| Anime | [DeepGHS v1.4 nano](https://huggingface.co/deepghs/anime_face_detection/resolve/784dc4c0bb692351ddcdbe6131a050b17d3025d5/face_detect_v1.4_n/model.onnx?download=true), save as `anime-face.onnx` | `fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9` |

Load the selected model once and reuse it. The detector reads local weights and runs on the CPU offline, including on systems without FFmpeg.

```rust
use rath::vision::{DetectFaces, FaceDetector};

let human = FaceDetector::human(model_dir.join("yunet.onnx")).await?;
let anime = FaceDetector::anime(model_dir.join("anime-face.onnx")).await?;

let faces = human.execute(DetectFaces::new(&photo)).await?;
let drawn_faces = anime.execute(DetectFaces::new(&encoded_illustration)).await?;
```

Inputs are paths or encoded PNG, JPEG, and WebP bytes. Each detection contains a confidence score and a clipped `Rect` in the original encoded raster. Reuse that rectangle for a still crop or a pan/zoom endpoint. Results appear highest confidence first. An empty list is a successful scan with zero detections. Use `.with_min_score(...)` to override the detector's default confidence threshold.

To run the real-model tests, place both model files and the [NASA astronaut fixture](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png) as `astronaut.png` and the [CC0 anime portrait](https://commons.wikimedia.org/wiki/File:Anime_girl_portrait.jpg) as `anime-portrait.jpg` in one directory.

```sh
RATH_FACE_TEST_DIR=/path/to/fixtures cargo test --features local-face-detection --test local_face_detection -- --include-ignored
```

### Local head and body pose

Enable `local-pose` and provision the weights with `downloads`. Each estimator compiles its local model once and reuses it across calls. Both accept image paths or encoded PNG, JPEG, and WebP bytes and run offline on the CPU without FFmpeg.

```rust
use rath::{
    downloads::{self, Package},
    vision::{BodyJoint, BodyPoseDetector, DetectBodyPoses, EstimateHeadPose, HeadPoseEstimator},
};

let head_dir = downloads::install(Package::SixDRepNet, &data_dir).await?;
let body_dir = downloads::install(Package::YoloxPose, &data_dir).await?;
let head = HeadPoseEstimator::load(head_dir.join("sixdrepnet.onnx")).await?;
let body = BodyPoseDetector::load(body_dir.join("yolox-pose.onnx")).await?;

// Use a face detector's bounds or supply your own face rectangle.
let orientation = head.execute(EstimateHeadPose::new(&photo, &face.bounds)).await?;
let people = body.execute(DetectBodyPoses::new(&photo).with_min_score(0.5)).await?;
if let Some(person) = people.first() {
    let wrist = person.joint(BodyJoint::LeftWrist);
}
```

Head pose returns camera-relative yaw, pitch, and roll in degrees for one in-bounds `Rect`. Body pose returns one result per detected person, sorted by person confidence. Each result includes a clipped `Rect` and 17 named COCO keypoints in source-image pixels. Each keypoint includes a visibility score. An empty list is a successful body scan. Tests exercise both models on a photo and an anime illustration. The models were trained on photographs, and accuracy on stylized images can vary.

| Package | Installed file | License |
| --- | --- | --- |
| `SixDRepNet` | `sixdrepnet.onnx` | [MIT](https://huggingface.co/mlboydaisuke/6DRepNet-HeadPose-OpenVINO) |
| `YoloxPose` | `yolox-pose.onnx` | [Apache 2.0](https://huggingface.co/Advantech-EIOT/AMD_yolox-pose-m_640x640_FP32) |

To run the real-model tests, place the two installed ONNX files or symlinks to them in one directory. Also add the [NASA astronaut](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png) as `astronaut.png`, the [MMPose skier](https://raw.githubusercontent.com/open-mmlab/mmpose/v1.3.2/tests/data/coco/000000000785.jpg) as `skier.jpg`, the [CC0 anime portrait](https://commons.wikimedia.org/wiki/File:Anime_girl_portrait.jpg) as `anime-portrait.jpg`, and [Kasuga's Wikipe-tan full length](https://commons.wikimedia.org/wiki/File:Wikipe-tan_full_length.png) as `wikipe-tan.png`. Use the original-size images.

```sh
RATH_POSE_TEST_DIR=/path/to/fixtures cargo test --features local-pose --test local_pose -- --include-ignored
```

### Local object detection and tracking

Enable `local-object-detection` for CPU inference in Tract and `downloads` to provision the models. Both exports recognize the 80 COCO classes and use exact labels such as `"person"` and `"backpack"`.

| Package | Installed file | Locator |
| --- | --- | --- |
| `YoloxNano` | `yolox-nano.onnx` | `local_models::YOLOX_NANO` |
| `NanoDetPlusM320` | `nanodet-plus-m-320.onnx` | `local_models::NANODET_PLUS_M_320` |

```rust
use rath::{
    downloads::{self, Package},
    local_models,
    vision::{DetectObjects, ObjectDetector, ObjectTracker},
};

let dir = downloads::install(Package::NanoDetPlusM320, &data_dir).await?;
let detector = ObjectDetector::load(
    local_models::NANODET_PLUS_M_320,
    dir.join("nanodet-plus-m-320.onnx"),
).await?;

let photo_objects = detector.execute(
    DetectObjects::new(&photo).with_classes(&["person", "backpack"]),
).await?;

let mut tracker = ObjectTracker::for_model(local_models::NANODET_PLUS_M_320)?;
for (timestamp, width, height, rgb) in frames {
    let detections = detector.execute(
        DetectObjects::from_rgb8(width, height, &rgb)
            .with_classes(&["backpack"])
            .with_min_score(tracker.detection_min_score()),
    ).await?;
    let tracks = tracker.update(timestamp, &detections)?;
    // Use each track's ID and detection bounds for the current frame.
}
```

Use `DetectObjects::new` with an encoded PNG, JPEG or WebP path or buffer. For decoded video frames use `from_rgb8` or `from_rgba8` with tightly packed rows. A backend can inspect either source through `ObjectImage`. Omit `with_classes` to search all 80 classes. An empty filter or an unsupported label fails validation. Results are sorted by confidence and capped at 300 after per-class overlap suppression. Each `Rect` is clipped to the encoded raster. An empty result means no qualifying objects.

The application owns video decoding and supplies strictly increasing `Duration` timestamps for each stream. Submit an empty detection list for missed frames. For the built-in models, `ObjectTracker::for_model` selects a start score of 0.02 for YOLOX-Nano or 0.20 for NanoDet. Pair it with `detection_min_score()` on the detector request so weaker detections can continue existing tracks. Still-image detection defaults to 0.10, and `ObjectTracker::new()` uses a generic start score of 0.20. Use `ObjectTracker::with_min_score` for a custom score.

Track IDs are scoped to one tracker. The tracker associates detections of each class one-to-one and can retry against the last observation after a missed frame. It returns observed boxes for the current frame. The default maximum time since the last observation is 600 ms. Use `with_max_gap` to cover a slower sampling interval. Long occlusions and ambiguous crossings may change IDs.

With the `testing` feature, `MockScenario::builder().object_detection(locator)` scripts detection without loading weights.

To run the real-model checks, set `RATH_OBJECT_TEST_DIR` to a directory with both weights using the installed filenames above. Set `RATH_OBJECT_CLIP_DIR` to the root of the backpack benchmark fixtures. Its `fixtures/frames.json` file lists sampled frames with `clip` (`crossing` or `occlusion`), `time` in seconds, a root-relative PNG `path`, and `objects` with an instance `label`, `box` in xyxy pixels, and visible fraction `visibility`. The integration test uses the red and blue instance labels only to score associations.

```sh
cargo test --features local-object-detection --test local_objects -- --include-ignored
cargo test --features downloads --test downloads downloads_yolox_nano -- --ignored
cargo test --features downloads --test downloads downloads_nanodet_plus_m_320 -- --ignored
```
