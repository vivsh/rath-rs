# Rath

Rath is a Rust library for applications that use AI models from more than one provider. A voice application, for example, can transcribe a recording, send the transcript to a language model, and synthesize its reply. Each step has its own typed client. You choose the provider and model for each step, and your application decides how the outputs fit together.

Rath handles provider requests, credentials, response decoding, and job status checks. Your application owns conversation history, tool execution, media storage, and decisions about when to retry or wait. Model features, input limits, and account access still depend on the endpoint you select.

[Crate on crates.io](https://crates.io/crates/rath-rs) · [Published API reference](https://docs.rs/rath-rs) · [Examples](examples/)

## Working with clients

### Create a client for one model

Add Rath to your project. The Rust crate is imported as `rath`. Projects upgrading from 0.3.6 or earlier should review the queued job lifecycle below.

```toml
[dependencies]
rath = { package = "rath-rs", version = "0.3.12" }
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

Set credentials before creating the client. The built-in adapters read `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `FAL_KEY`, or `ELEVENLABS_API_KEY` as appropriate. Ollama can use `OLLAMA_API_KEY` for an authenticated server. Use a query such as `?api_key_env=TEAM_FAL_KEY` to select another environment variable by name.

### Choose options once and supply inputs per call

Options hold settings you want to reuse, such as an LLM's output budget. Requests hold individual inputs, such as the text to speak or the duration of a sound. Use typed fields for controls Rath models. Where exposed, `provider_config` accepts native settings for a specific adapter. Supported keys and values can differ even between models from one provider.

| Capability | Built-in adapters | Call and delivery |
| --- | --- | --- |
| [Language models](#language-models) | OpenAI, Anthropic, Gemini, OpenRouter, Ollama | `execute` or `execute_stream` |
| [Embeddings](#embeddings) | OpenAI, Gemini, Ollama, optional local FastEmbed | `embed` returns vectors |
| [Images](#images) | Fal, Gemini, OpenRouter | `generate_image` returns images |
| [Video](#video) | Fal, Gemini Veo, OpenRouter | `submit` returns a receipt |
| [Speech synthesis](#speech-synthesis) | OpenAI, Gemini, ElevenLabs, Fal, OpenRouter | `submit` returns audio or a receipt |
| [Transcription](#transcription) | OpenAI, Gemini, Fal | `submit` returns text or a receipt |
| [Voice design](#voice-design) and [voice cloning](#voice-cloning) | ElevenLabs, Fal | Each client's `submit` returns its typed output or a receipt |
| [Sound effects](#sound-effects) and [music](#music) | Fal | Each client's `submit` returns a receipt |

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

Speech synthesis, transcription, voice design, and voice cloning also support providers that finish in the original call. Their return type, `Submission<T>`, makes both outcomes explicit. For speech, `Complete` contains a ready `TtsResponse` and `Queued` contains the receipt. Music, sound, and video always return a receipt directly.

These two functions can run in different processes. The first caller stores a queued receipt using Serde. After a restart, the second caller deserializes it and checks the job once using the same model, queue origin, and account.

```rust
use rath::{JobReceipt, JobStatus, RathError, Submission};
use rath::audio::tts::{TtsOptions, TtsRequest, TtsResponse};

const MODEL: &str = "fal:///fal-ai/kokoro/american-english";

async fn start(text: String) -> Result<Submission<TtsResponse>, RathError> {
    let client = TtsOptions::default().create(MODEL).await?;
    client.submit(&TtsRequest::new(text)).await
}

async fn resume(saved: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
    let client = TtsOptions::default().create(MODEL).await?;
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
use rath::{JobReceipt, RathError, fal::verify_webhook};
use rath::audio::music::{MusicOptions, MusicRequest};

async fn submit_music(prompt: String, callback_url: String) -> Result<JobReceipt, RathError> {
    let music = MusicOptions::default().create("fal:///fal-ai/elevenlabs/music").await?;
    music.submit(&MusicRequest::new(prompt).with_webhook_url(callback_url)).await
}

async fn callback_job_id(headers: &HeaderMap, raw_body: &[u8]) -> Result<String, RathError> {
    verify_webhook(headers, raw_body).await
}
```

Save the receipt returned by `submit_music`. In the callback handler, pass the original headers and exact body bytes to the verifier. It checks fal’s signature and timestamp and returns the queue ID for both success and failure, even when the payload is unavailable. Match that ID to a receipt your application owns, then call `poll` for the typed outcome. Handle repeat deliveries idempotently.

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

`rath::images::ImageClient` accepts an `ImageRequest` with a prompt, optional size, and native configuration. For example, select `fal:///fal-ai/flux/schnell` and call `generate_image(&request)`. Read `response.images` as a collection of `ImageData` values containing URLs or MIME-labelled base64. Save any remote output you need beyond its provider retention window.

Size values are endpoint-specific. Fal Flux accepts presets such as `landscape_4_3`. Supported Gemini image models use resolution labels such as `1K` and can take an aspect ratio in native configuration. [Gemini media example](examples/gemini_media.rs)

For OpenRouter, select a model on its Images API, such as `openrouter:///qwen/qwen-image-3-pro`. Supply model-supported settings like `aspect_ratio` or `input_references` through `provider_config`. Set `response_format` to `"url"` to request signed download URLs. Rath accepts inline output as well and preserves provider-reported usage and cost in `raw_metadata`. [OpenRouter Images API](https://openrouter.ai/docs/guides/overview/multimodal/image-generation)

### Video

`rath::video::VideoClient` takes a prompt and a `VideoInput`. Use `TextToVideo` for a prompt alone or `ImageToVideo` to supply a starting frame and an optional ending frame. Fal also maps motion transfer and lip sync on compatible endpoints. `VideoInput::Native` accepts a provider payload on adapters that support it.

```rust
use rath::{JobReceipt, RathError};
use rath::video::{VideoInput, VideoOptions, VideoRequest};

async fn start_video() -> Result<JobReceipt, RathError> {
    let client = VideoOptions::default()
        .create("fal:///fal-ai/wan/v2.2-a14b/text-to-video").await?;
    let request = VideoRequest::new(
        "A train pulls into an empty station.".into(),
        VideoInput::TextToVideo,
    );
    client.submit(&request).await
}
```

A successful poll returns a `VideoResponse` containing one or more videos. Veo accepts inline PNG or JPEG frames for image-to-video and returns a Google URI that requires authenticated download. Verify the destination before attaching a Google API key.

For OpenRouter, use a model URL such as `openrouter:///google/veo-3.1` with `OPENROUTER_API_KEY`. Pass generation settings such as `duration`, `resolution`, and `aspect_ratio` through `provider_config`. `ImageToVideo` accepts HTTPS image URLs or inline base64 for its first and optional last frames. Use `VideoInput::Native` for features such as reference assets. [OpenRouter video models](https://openrouter.ai/collections/video-models)

OpenRouter results prefer signed links when `raw_metadata.urls` is present and nonempty. Download those links without credentials. Otherwise, Rath returns OpenRouter's authenticated content URLs, including the output index. Use the key only on the configured OpenRouter origin and disable redirects on the authenticated download. `raw_metadata.usage` carries provider-reported cost when available. [OpenRouter downloads](https://openrouter.ai/docs/guides/overview/multimodal/video-generation#downloading-the-video)

For a typed `VideoEvent`, pass the original headers and body to `VideoClient::parse_webhook`. Gemini Veo uses a separately registered project webhook and a configured signing secret. [Veo examples](examples/gemini_video.rs)

OpenRouter accepts a per-request `.with_webhook_url(url)`. To use its typed parser, set `webhook_signing_secret_env` in the client options' `provider_config` to the environment variable that holds the workspace signing secret. A [named binding](#verify-callbacks-through-a-registry) can authenticate the job ID even when the callback omits the video. [OpenRouter webhooks](https://openrouter.ai/docs/guides/overview/multimodal/video-generation#webhooks)

### Speech synthesis

`rath::audio::tts::TtsClient` turns text and an optional `Voice` into `TtsResponse { data, mime_type, .. }`. Store or play the returned bytes according to the MIME type. OpenAI, Gemini, native ElevenLabs, and OpenRouter deliver audio directly. Fal delivers a receipt and downloads the audio when a poll observes completion.

For OpenAI, select `openai:///tts-1` and supply a voice such as `Voice::id("openai", "alloy")`. For Gemini speech, a preset such as `Voice::id("gemini", "Kore")` can be combined with supported language and delivery instructions. A voice belongs to a provider or model family. Use its original scope when passing it to synthesis.

For OpenRouter speech, select a catalog model such as `openrouter:///hexgrad/kokoro-82m` and supply a voice such as `Voice::id("openrouter/hexgrad/kokoro-82m", "af_alloy")`. Use `.with_format("mp3".into())` when the model supports MP3. The adapter returns buffered audio through `Submission::Complete`. [OpenRouter Kokoro API](https://openrouter.ai/hexgrad/kokoro-82m)

For MiniMax Speech 2.8 HD, select `fal:///fal-ai/minimax/speech-2.8-hd` and use a preset such as `Voice::id("fal/minimax/speech-2.8-hd", "Wise_Woman")`. MiniMax uses its default voice when the request omits a voice and native voice settings. Pass options such as `language_boost` and `voice_setting.speed` through `provider_config`. [MiniMax API](https://fal.ai/models/fal-ai/minimax/speech-2.8-hd/api)

### Transcription

`rath::audio::stt::SttClient` accepts encoded audio bytes and their MIME type. For example, `SttRequest::new("audio/wav".into(), bytes)` describes a WAV recording. On completion, read `SttResponse.text`. Word timing or speaker information can appear in provider metadata when the endpoint supplies it.

OpenAI and Gemini return the transcript directly. Fal endpoints such as `fal:///fal-ai/wizper` and `fal:///fal-ai/elevenlabs/speech-to-text/scribe-v2` use the queue. Accepted audio formats and size limits depend on the endpoint. [Speech and transcription examples](examples/gemini_media.rs)

### Voice design

`rath::audio::voice_design::VoiceDesignClient` takes a description of the desired voice and the exact words to speak. The completed `VoiceDesignResponse` contains previews you can audition and save before choosing one.

With Fal's `fal-ai/qwen-3-tts/voice-design/1.7b`, the selected preview supplies an audio sample and transcript for cloning. Native ElevenLabs design can instead return a temporary registration token. Call `register_voice` on the designer with the selected preview, a name, and the required voice description to create a reusable ElevenLabs identity.

### Voice cloning

`rath::audio::voice_clone::VoiceCloneClient` accepts a `VoiceCloneRequest` built from reference recordings. The completed output is a scoped `Voice` that a compatible TTS client can consume with `TtsRequest::with_voice`.

Fal's `fal-ai/qwen-3-tts/clone-voice/1.7b` requires one sample and its exact transcript and returns an embedding. Native `elevenlabs:///ivc` accepts one or more samples and requires a name. It can create a remote voice that needs verification. Rath returns an error with provider evidence if verification is required. The application owns selection, storage of private recordings and identities, and cleanup of remote resources.

### Sound effects

`rath::audio::sound::SoundClient` takes a description of a sound, an optional duration, and an optional loop flag. The built-in endpoint is `fal:///fal-ai/elevenlabs/sound-effects/v2`. For a five-second loop, build the request with `SoundRequest::new("Rain on a tin roof".into()).with_duration_seconds(5.0).with_looped(true)`.

Submit the request, save the receipt, and poll for an `AudioResponse`. This endpoint accepts durations from 0.5 through 22 seconds and returns an MP3 URL. Download the file without forwarding Fal credentials.

### Music

`rath::audio::music::MusicClient` takes a musical prompt and optional duration and instrumental controls. Select `fal:///elevenlabs/music/v2` for Eleven Music v2 or `fal:///fal-ai/elevenlabs/music` for the original endpoint. For example, `MusicRequest::new("Quiet piano trio".into()).with_duration_seconds(30.0).with_instrumental(true)` requests an instrumental track. [Eleven Music v2 API](https://fal.ai/models/elevenlabs/music/v2/api)

The Fal adapter accepts 3 through 600 seconds and returns an MP3 URL on completion. Sound and music share the same receipt, polling, and audio result types, so an application can reuse its scheduling and file-storage code.

## Advanced usage

### Inspect a provider failure

Every capability returns `RathError`. Branch on `error.kind()` for a portable classification. Use `http_status()`, `provider_code()`, `request_id()`, and `retry_after()` when you need provider-specific evidence. An unsupported capability can mean that a provider lacks the operation or that the selected model cannot represent a requested control.

`response_body()` gives explicit access to captured bytes, which may be incomplete or contain private prompts, transcripts, or media URLs. Keep bodies and successful `raw_metadata` in access-controlled diagnostics. Error detail depends on the transport. For example, Gemini's LLM SDK can discard raw bytes and headers before Rath receives the error.

### Use a compatible model endpoint

Use `with_compatible_model` when a new endpoint follows a model contract that Rath already supports for the same provider. Pass bare locators for both models, then open the target through the registry's normal client method.

```rust
use rath::RathError;
use rath::audio::music::{MusicClient, MusicOptions};
use rath::registry::ProviderRegistry;

async fn music_client() -> Result<MusicClient, RathError> {
    // An example application endpoint using the Eleven Music v2 contract.
    let target = "fal:///example/music/v3";
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(target, "fal:///elevenlabs/music/v2")?;
    registry.music(target, MusicOptions::default()).await
}
```

The target supplies routing, credentials, and receipt identity. Add `base_url` or `api_key_env` when opening the target. The reference supplies the adapter's model-specific request and response rules. `provider_config` supplies native payload options. Verify provider compatibility before registering a target and use the same binding when restoring queued work.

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

### Register a provider

Use a `ProviderFactory` when the application should select your backend by model URL. Implement the factory methods for the capabilities you support. Register the factory once, then use the registry to construct clients.

```rust
use rath::RathError;
use rath::audio::tts::{TtsClient, TtsOptions};
use rath::registry::{ProviderFactory, ProviderRegistry};

async fn studio_speech(factory: impl ProviderFactory + 'static) -> Result<TtsClient, RathError> {
    let providers = ProviderRegistry::with_builtins().register("studio", factory)?;
    providers.tts("studio:///narrator", TtsOptions::default()).await
}
```

`ProviderRegistry::new()` starts with external registrations only. `with_builtins()` includes Rath's adapters. Use `with_builtin_factory` to customize how built-in clients are constructed. A decorator forwards the capabilities it wants to retain to `BuiltinProviderFactory`. The registry belongs to the application, and each constructed client can outlive it. [Factory decorator example](examples/factory_decorator.rs)

Rath is available under the [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) license.
