use crate::audio::stt::SttBackend;
use crate::audio::tts::TtsBackend;
use crate::core::error::http;
use crate::llm::LlmBackend;
mod measurement;
mod streaming;

use reqwest::Client as HttpClient;
use reqwest::multipart::{Form, Part};
use serde_json::{Value, json};

use crate::audio::stt::{SttClient, SttOptions, SttRequest, SttResponse};
use crate::audio::tts::{TtsClient, TtsOptions, TtsRequest, TtsResponse};
use crate::embeddings::{
    EmbedRequest, EmbedResponse, EmbeddingBackend, EmbeddingClient, EmbeddingOptions,
};

use crate::llm::{
    Attachment, LlmClient, LlmOptions, LlmOutput, LlmResponse, Message, ModelUrl, Provider,
    RathError, Role, TokenUsage, ToolCall, ToolChoice, ToolDefinition, configured_base_url,
    decode_output_text, required_api_key, validate_tools,
};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

struct OpenAiClient {
    http: HttpClient,
    api_key: String,
    base_url: String,
    model: String,
    options: LlmOptions,
    url: ModelUrl,
    provider_config: Option<Value>,
    embedding_translator: Option<std::sync::Arc<crate::embeddings::EmbeddingTranslator>>,
}

pub fn new_client(url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
    crate::llm::counting::validate_options(Provider::OpenAi, &options)?;
    Ok(LlmClient::from_backend(build_client(url, options, None)?))
}

pub fn new_embedding_client(
    url: &ModelUrl,
    options: EmbeddingOptions,
) -> Result<EmbeddingClient, RathError> {
    crate::embeddings::contract::remote_options(&options, &["user"])?;
    let mut client = build_client(url, LlmOptions::default(), options.provider_config)?;
    client.embedding_translator = options.translator;
    Ok(EmbeddingClient::from_backend(client))
}

pub fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    Ok(TtsClient::from_backend(build_client(
        url,
        LlmOptions::default(),
        options.provider_config,
    )?))
}

pub fn new_stt_client(url: &ModelUrl, options: SttOptions) -> Result<SttClient, RathError> {
    Ok(SttClient::from_backend(build_client(
        url,
        LlmOptions::default(),
        options.provider_config,
    )?))
}

/// Constructs the provider client with resolved credentials and endpoint settings.
fn build_client(
    url: &ModelUrl,
    options: LlmOptions,
    provider_config: Option<Value>,
) -> Result<OpenAiClient, RathError> {
    let api_key = required_api_key(url, "OPENAI_API_KEY")?;
    Ok(OpenAiClient {
        http: HttpClient::new(),
        api_key,
        base_url: configured_base_url(url, DEFAULT_BASE_URL),
        model: url.model.clone(),
        options,
        url: url.clone(),
        provider_config,
        embedding_translator: None,
    })
}

impl LlmBackend for OpenAiClient {
    async fn execute_stream<'a>(
        &'a self,
        messages: &[Message],
    ) -> Result<crate::llm::LlmStream<'a>, RathError> {
        LlmBackend::execute_stream_with_headers(self, messages, &::http::HeaderMap::new()).await
    }
    async fn execute_stream_with_headers<'a>(
        &'a self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::LlmStream<'a>, RathError> {
        streaming::start(self, messages, headers)
            .await
            .map_err(|error| {
                error
                    .with_context(Provider::OpenAi, "streaming generation")
                    .sanitized(&[&self.api_key])
            })
    }
    fn model_url(&self) -> &ModelUrl {
        &self.url
    }

    fn options(&self) -> &LlmOptions {
        &self.options
    }

    fn estimate_tokens(&self, messages: &[Message]) -> Result<crate::llm::TokenCount, RathError> {
        self.estimate_request(&self.options, messages)
            .map_err(|error| {
                error
                    .with_context(Provider::OpenAi, "token estimation")
                    .sanitized(&[&self.api_key])
            })
    }

    async fn count_tokens(
        &self,
        messages: &[Message],
    ) -> Result<crate::llm::TokenCount, RathError> {
        LlmBackend::count_tokens_with_headers(self, messages, &::http::HeaderMap::new()).await
    }
    async fn count_tokens_with_headers(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::TokenCount, RathError> {
        self.count_request(headers, &self.options, messages)
            .await
            .map_err(|error| {
                error
                    .with_context(Provider::OpenAi, "token counting")
                    .sanitized(&[&self.api_key])
            })
    }

    fn estimate_content_tokens(&self, content: &str) -> Result<crate::llm::TokenCount, RathError> {
        self.estimate_request(&LlmOptions::default(), &[Message::user(content)])
            .map_err(|error| {
                error
                    .with_context(Provider::OpenAi, "token estimation")
                    .sanitized(&[&self.api_key])
            })
    }

    async fn count_content_tokens(
        &self,
        content: &str,
    ) -> Result<crate::llm::TokenCount, RathError> {
        LlmBackend::count_content_tokens_with_headers(self, content, &::http::HeaderMap::new())
            .await
    }
    async fn count_content_tokens_with_headers(
        &self,
        content: &str,
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::TokenCount, RathError> {
        self.count_request(headers, &LlmOptions::default(), &[Message::user(content)])
            .await
            .map_err(|error| {
                error
                    .with_context(Provider::OpenAi, "token counting")
                    .sanitized(&[&self.api_key])
            })
    }

    /// Dispatches a validated request and rejects token-limited output before interpreting it.
    async fn execute(&self, messages: &[Message]) -> Result<LlmResponse, RathError> {
        LlmBackend::execute_with_headers(self, messages, &::http::HeaderMap::new()).await
    }
    async fn execute_with_headers(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<LlmResponse, RathError> {
        crate::llm::counting::validate_options(Provider::OpenAi, &self.options).map_err(
            |error| {
                error
                    .with_context(Provider::OpenAi, "generation")
                    .sanitized(&[&self.api_key])
            },
        )?;
        validate_history(messages).map_err(|error| {
            error
                .with_context(Provider::OpenAi, "generation")
                .sanitized(&[&self.api_key])
        })?;
        validate_tools(Provider::OpenAi, &self.options.tools).map_err(|error| {
            error
                .with_context(Provider::OpenAi, "generation")
                .sanitized(&[&self.api_key])
        })?;

        let tools_enabled =
            !self.options.tools.is_empty() && self.options.tool_choice != ToolChoice::Disabled;
        let wants_json_output = self.options.wants_json_output();
        let payload = build_payload(&self.model, &self.options, messages, tools_enabled);

        http::mapped_generation(
            crate::provider_call::without_redirects(
                self.http
                    .post(responses_endpoint(&self.base_url))
                    .bearer_auth(&self.api_key)
                    .json(&payload),
                headers,
            )?,
            Provider::OpenAi,
            "generation",
            &[&self.api_key],
            |response| map_response(response, wants_json_output),
        )
        .await
    }
}

impl EmbeddingBackend for OpenAiClient {
    async fn embed(&self, request: &EmbedRequest) -> Result<EmbedResponse, RathError> {
        EmbeddingBackend::embed_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn embed_with_headers(
        &self,
        request: &EmbedRequest,
        headers: &::http::HeaderMap,
    ) -> Result<EmbedResponse, RathError> {
        use crate::embeddings::contract as embedding;
        let input = if let Some(policy) = self.embedding_translator.as_deref() {
            if request.truncate.is_some() {
                return Err(RathError::unsupported(
                    Provider::OpenAi,
                    "embedding truncation",
                ));
            }
            policy.input(Provider::OpenAi, request, false)?
        } else {
            embedding::controls(Provider::OpenAi, request, false, false)?;
            request.input.clone()
        };
        let mut payload = embedding::config(
            self.provider_config.as_ref(),
            request.provider_config.as_ref(),
            &["user"],
        )?;
        payload.insert("model".into(), json!(self.model));
        payload.insert("input".into(), json!(input));
        payload.insert("encoding_format".into(), json!("float"));
        if let Some(d) = request.output_dimensionality {
            payload.insert("dimensions".into(), json!(d));
        }
        http::mapped_generation(
            crate::provider_call::without_redirects(
                self.http
                    .post(embeddings_endpoint(&self.base_url))
                    .bearer_auth(&self.api_key)
                    .json(&payload),
                headers,
            )?,
            Provider::OpenAi,
            "embeddings",
            &[&self.api_key],
            |raw| decode_embeddings(raw, request),
        )
        .await
    }
}

impl OpenAiClient {
    /// Builds the model-bound speech payload for offline validation and submission.
    fn speech_payload(&self, request: &TtsRequest) -> Result<Value, RathError> {
        super::speech::payload(
            Provider::OpenAi,
            &self.model,
            self.url
                .protocol_binding()
                .and_then(|binding| binding.parameters.speech.as_ref()),
            self.url
                .protocol_binding()
                .and_then(|binding| binding.parameters.speech.as_ref())
                .and_then(|mapping| mapping.voice_scope.as_deref())
                .unwrap_or("openai"),
            self.provider_config.as_ref(),
            request,
        )
    }
}

impl TtsBackend for OpenAiClient {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        self.speech_payload(request).map(drop)
    }
    /// Sends speech synthesis input and returns audio bytes or a provider error.
    async fn submit(
        &self,
        request: &TtsRequest,
    ) -> Result<crate::Submission<TtsResponse>, RathError> {
        TtsBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<crate::Submission<TtsResponse>, RathError> {
        let payload = self.speech_payload(request)?;
        let response = http::send(
            crate::provider_call::without_redirects(
                self.http
                    .post(speech_endpoint(&self.base_url))
                    .bearer_auth(&self.api_key)
                    .json(&payload),
                headers,
            )?,
            Provider::OpenAi,
            super::speech::OPERATION,
            &[&self.api_key],
        )
        .await?;
        super::speech::read_audio(
            response,
            Provider::OpenAi,
            &self.api_key,
            request.settings().format().map(|f| f.as_str()),
        )
        .await
    }
}

impl OpenAiClient {
    /// Resolves the portable transcription control locally, retaining native-only access to other models.
    fn transcription_language<'a>(
        &'a self,
        request: &'a SttRequest,
    ) -> Result<Option<(&'a str, &'a str)>, RathError> {
        crate::registry::prepare::native(self.provider_config.as_ref())?;
        crate::registry::prepare::native(request.provider_config.as_ref())?;
        let Some(language) = request.settings().language() else {
            return Ok(None);
        };
        let mapping = self
            .url
            .protocol_binding()
            .and_then(|b| b.parameters.transcription.as_ref())
            .ok_or_else(|| {
                RathError::unsupported(
                    Provider::OpenAi,
                    "portable input language for selected transcription model",
                )
            })?;
        request.check_language_field(self.provider_config.as_ref(), &mapping.field)?;
        mapping
            .code(language)
            .map(|code| Some((mapping.field.as_str(), code)))
    }
}

impl SttBackend for OpenAiClient {
    fn validate(&self, request: &SttRequest) -> Result<(), RathError> {
        self.transcription_language(request)?;
        request.audio().inline_len().map(drop)
    }

    /// Uploads audio for transcription and normalizes the returned text and metadata.
    async fn submit(
        &self,
        request: &SttRequest,
    ) -> Result<crate::Submission<SttResponse>, RathError> {
        SttBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &SttRequest,
        headers: &::http::HeaderMap,
    ) -> Result<crate::Submission<SttResponse>, RathError> {
        let language = self.transcription_language(request)?;
        let mut native = json_object_from(&self.provider_config);
        merge_json_object(&mut native, &request.provider_config);
        let model = self.model.clone();
        let (mime_type, bytes) = request.audio().inline_bytes()?;
        let file = Part::bytes(bytes.into_owned())
            .file_name("audio")
            .mime_str(mime_type)
            .map_err(|e| {
                RathError::from_native_error(crate::core::ErrorKind::Validation, &e)
                    .with_context(Provider::OpenAi, "transcription input")
                    .sanitized(&[&self.api_key])
            })?;
        let form = Form::new().text("model", model).part("file", file);
        if let Some((field, code)) = language {
            native.insert(field.into(), Value::String(code.into()));
        }
        let form = add_form_fields(form, &Some(Value::Object(native)));

        http::mapped_generation(
            crate::provider_call::without_redirects(
                self.http
                    .post(transcriptions_endpoint(&self.base_url))
                    .bearer_auth(&self.api_key)
                    .multipart(form),
                headers,
            )?,
            Provider::OpenAi,
            "transcription",
            &[&self.api_key],
            |response| {
                let text = response
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| RathError::invalid("missing text", &response))?
                    .to_string();
                Ok(SttResponse::new(text)
                    .with_provider(crate::Provider::OpenAi)
                    .with_raw_metadata(response))
            },
        )
        .await
        .map(crate::Submission::Complete)
    }
}

fn responses_endpoint(base_url: &str) -> String {
    format!("{}/responses", base_url.trim_end_matches('/'))
}

fn embeddings_endpoint(base_url: &str) -> String {
    format!("{}/embeddings", base_url.trim_end_matches('/'))
}

fn speech_endpoint(base_url: &str) -> String {
    format!("{}/audio/speech", base_url.trim_end_matches('/'))
}

fn transcriptions_endpoint(base_url: &str) -> String {
    format!("{}/audio/transcriptions", base_url.trim_end_matches('/'))
}

fn json_object_from(value: &Option<Value>) -> serde_json::Map<String, Value> {
    match value {
        Some(Value::Object(map)) => map.clone(),
        _ => serde_json::Map::new(),
    }
}

fn merge_json_object(payload: &mut serde_json::Map<String, Value>, value: &Option<Value>) {
    if let Some(Value::Object(map)) = value {
        for (key, value) in map {
            payload.insert(key.clone(), value.clone());
        }
    }
}

/// Adds supported scalar provider fields to the multipart request.
fn add_form_fields(mut form: Form, value: &Option<Value>) -> Form {
    if let Some(Value::Object(map)) = value {
        for (key, value) in map {
            let field_value = value
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| value.to_string());
            form = form.text(key.clone(), field_value);
        }
    }
    form
}

/// Rejects empty history and a final assistant tool call without subsequent results.
fn validate_history(messages: &[Message]) -> Result<(), RathError> {
    if messages.is_empty() {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "messages must not be empty",
        ));
    }
    if matches!(
        messages.last().map(|m| &m.role),
        Some(Role::AssistantToolCalls { .. })
    ) {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "history ends with assistant tool calls without tool results",
        ));
    }
    Ok(())
}

/// Constructs provider wire input, including enabled tools, schemas and generation settings.
fn build_payload(
    model: &str,
    options: &LlmOptions,
    messages: &[Message],
    tools_enabled: bool,
) -> Value {
    let mut payload = json!({
        "model": model,
        "input": build_input(messages),
    });

    payload = crate::llm::native_defaults(payload, options.provider_config.as_ref());
    if let Some(cap) = options.max_output_tokens {
        payload["max_output_tokens"] = json!(cap);
    }
    if let Some(t) = options.temperature {
        payload["temperature"] = json!(t);
    }

    if let Some(preamble) = options.effective_preamble() {
        payload["instructions"] = Value::String(preamble);
    }

    if tools_enabled {
        payload["tools"] = Value::Array(build_tools(&options.tools));
        payload["tool_choice"] = match options.tool_choice {
            ToolChoice::Required => Value::String("required".to_string()),
            ToolChoice::Auto => Value::String("auto".to_string()),
            ToolChoice::Disabled => Value::String("none".to_string()),
        };
    }
    if options.wants_json_output() {
        payload["text"] = json!({
            "format": match options.output_schema() {
                Some(schema) => json!({
                    "type": "json_schema",
                    "name": "agent_output",
                    "schema": schema,
                    "strict": true
                }),
                None => json!({ "type": "json_object" }),
            }
        });
    }

    payload
}

/// Preserves history text, tool exchanges and supported images in Responses API input.
fn build_input(messages: &[Message]) -> Vec<Value> {
    let mut input = Vec::new();
    for msg in messages {
        match &msg.role {
            Role::System => input.push(json!({ "role": "system", "content": msg.content })),
            Role::User => input.push(build_user_input(msg)),
            Role::Assistant => input.push(json!({ "role": "assistant", "content": msg.content })),
            Role::AssistantToolCalls { calls } => {
                if !msg.content.is_empty() {
                    input.push(json!({ "role": "assistant", "content": msg.content }));
                }
                for call in calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.args.to_string(),
                    }));
                }
            }
            Role::Tool { call_id } => {
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": msg.content,
                }));
                push_tool_attachment_inputs(&mut input, &msg.attachments);
            }
        }
    }
    input
}

/// Serializes a user message with supported images and text.
fn build_user_input(msg: &Message) -> Value {
    if msg.attachments.is_empty() {
        return json!({ "role": "user", "content": msg.content });
    }

    let mut content = msg
        .attachments
        .iter()
        .filter_map(openai_image_content)
        .collect::<Vec<_>>();
    if !msg.content.is_empty() {
        content.push(json!({ "type": "input_text", "text": msg.content }));
    }
    json!({ "role": "user", "content": content })
}

/// Adds supported tool-produced images as user content after the tool result.
fn push_tool_attachment_inputs(input: &mut Vec<Value>, attachments: &[Attachment]) {
    for image_url in attachments.iter().filter_map(openai_image_url) {
        input.push(json!({
            "role": "user",
            "content": [{
                "type": "input_image",
                "image_url": image_url,
            }]
        }));
    }
}

fn openai_image_content(att: &Attachment) -> Option<Value> {
    openai_image_url(att).map(|image_url| {
        json!({
            "type": "input_image",
            "image_url": image_url,
        })
    })
}

/// Resolves supported image data or URLs; unsupported attachment forms are omitted.
fn openai_image_url(att: &Attachment) -> Option<String> {
    match att {
        Attachment::Inline { mime_type, data } if mime_type.starts_with("image/") => {
            Some(format!("data:{mime_type};base64,{data}"))
        }
        Attachment::Url { mime_type, url } if mime_type.starts_with("image/") => Some(url.clone()),
        Attachment::Inline { mime_type, .. } | Attachment::Url { mime_type, .. } => {
            tracing::warn!(mime_type = %mime_type, "OpenAI attachment support is image-only for this path; dropping attachment");
            None
        }
        Attachment::File { path, .. } => {
            tracing::warn!(path = %path, "file attachment was not materialized before OpenAI serialization; dropping");
            None
        }
    }
}

/// Serializes enabled tool definitions and their parameter schemas for this provider.
fn build_tools(tools: &[ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "strict": true,
            })
        })
        .collect()
}

/// Rejects token-limited output before normalizing content, calls and usage.
fn map_response(response: Value, wants_json_output: bool) -> Result<LlmResponse, RathError> {
    crate::llm::counting::check_output_limit(Provider::OpenAi, &response)?;
    let usage = response.get("usage").map(usage_from_value);
    let provider_model = response
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);
    let metadata = Some(json!({
        "id": response.get("id").cloned().unwrap_or(Value::Null),
        "status": response.get("status").cloned().unwrap_or(Value::Null),
    }));

    let calls = collect_tool_calls(&response)?;
    if !calls.is_empty() {
        return Ok(LlmResponse::new(
            Provider::OpenAi,
            LlmOutput::ToolCalls {
                text: collect_text(&response),
                calls,
            },
        )
        .with_usage(usage)
        .with_provider_model(provider_model)
        .with_raw_metadata(metadata));
    }

    let text = collect_text(&response).ok_or(RathError::new(
        crate::core::ErrorKind::InvalidResponse,
        "missing output_text or output[].content[].text",
    ))?;
    Ok(LlmResponse::new(
        Provider::OpenAi,
        LlmOutput::Output(decode_output_text(&text, wants_json_output)?),
    )
    .with_usage(usage)
    .with_provider_model(provider_model)
    .with_raw_metadata(metadata))
}

/// Parses provider function calls and rejects malformed arguments or missing identifiers.
fn collect_tool_calls(response: &Value) -> Result<Vec<ToolCall>, RathError> {
    let mut calls = Vec::new();
    if let Some(output) = response.get("output").and_then(Value::as_array) {
        for item in output {
            if item.get("type").and_then(Value::as_str) != Some("function_call") {
                continue;
            }
            let id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    RathError::new(
                        crate::core::ErrorKind::InvalidResponse,
                        "OpenAI function call missing call_id",
                    )
                })?;
            let name = item.get("name").and_then(Value::as_str).ok_or_else(|| {
                RathError::new(
                    crate::core::ErrorKind::InvalidResponse,
                    "OpenAI function call missing name",
                )
            })?;
            let raw_args = item
                .get("arguments")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    RathError::new(
                        crate::core::ErrorKind::InvalidResponse,
                        "function call missing string arguments",
                    )
                })?;
            let args =
                serde_json::from_str(raw_args).map_err(|e| RathError::deserialize(&e, raw_args))?;
            calls.push(ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                args,
                thought_signatures: None,
            });
        }
    }
    Ok(calls)
}

/// Collects text from the Responses API output blocks when present.
fn collect_text(response: &Value) -> Option<String> {
    if let Some(text) = response.get("output_text").and_then(Value::as_str) {
        return Some(text.to_string());
    }
    let mut out = String::new();
    for item in response.get("output").and_then(Value::as_array)? {
        for content in item
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if matches!(
                content.get("type").and_then(Value::as_str),
                Some("output_text" | "text")
            ) && let Some(text) = content.get("text").and_then(Value::as_str)
            {
                out.push_str(text);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Extracts provider-reported input/output usage when present.
fn usage_from_value(value: &Value) -> TokenUsage {
    TokenUsage {
        input: value
            .get("input_tokens")
            .or_else(|| value.get("prompt_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as u32),
        output: value
            .get("output_tokens")
            .or_else(|| value.get("completion_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as u32),
    }
}

#[cfg(test)]
#[path = "openai/tests/mod.rs"]
mod tests;

/// Validates unique indices and restores input order before accepting a batch.
fn decode_embeddings(raw: Value, request: &EmbedRequest) -> Result<EmbedResponse, RathError> {
    use crate::embeddings::contract as embedding;
    let data = raw["data"]
        .as_array()
        .ok_or_else(|| RathError::invalid("missing data", &raw))?;
    let mut vectors = vec![None; request.input.len()];
    for item in data {
        let index = item["index"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| RathError::invalid("invalid embedding index", &raw))?;
        let slot = vectors
            .get_mut(index)
            .ok_or_else(|| RathError::invalid("embedding index out of range", &raw))?;
        if slot.is_some() {
            return Err(RathError::invalid("duplicate embedding index", &raw));
        }
        *slot = Some(embedding::vector(&item["embedding"], &raw)?);
    }
    let vectors = vectors
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| RathError::invalid("missing embedding index", &raw))?;
    let usage = raw
        .pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .map(|input| TokenUsage {
            input: Some(input),
            output: None,
        });
    embedding::response(Provider::OpenAi, raw, vectors, request, usage)
}
