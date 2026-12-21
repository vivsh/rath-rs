#![allow(deprecated)]
use crate::llm::LlmBackend;
// Keep the existing generateContent wire contract while using the official SDK.
mod embedding;
mod image;
mod media;
pub(crate) use image::new_image_client;
mod stt;
mod tts;
mod video;
pub(crate) use stt::new_stt_client;
pub(crate) use tts::new_tts_client;
pub(crate) use video::new_video_client;
pub(crate) use video::verify_gemini_video_webhook;
mod errors;
mod measurement;
pub(crate) use embedding::new_embedding_client;
mod request;
mod streaming;

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use gemini_rust::{
    Blob, Content, FileData as GeminiFileData, FunctionCall as GeminiFunctionCall,
    FunctionCallingMode, FunctionDeclaration, FunctionResponse as GeminiFunctionResponse, Gemini,
    GenerationResponse, Message as GeminiMessage, Part, Role as GeminiRole, SafetySetting,
    Tool as GeminiTool, client::Model as GeminiModel,
};
use serde_json::Value;

use crate::llm::schema;
use crate::llm::{
    Attachment, LlmClient, LlmOptions, LlmOutput, LlmResponse, Message, ModelUrl, Provider,
    RathError, Role, TokenUsage, ToolCall, ToolChoice, ToolDefinition, decode_output_text,
    validate_tools,
};

#[cfg(test)]
use crate::llm::ThinkingLevel;

/// Constructs the provider client with resolved credentials and endpoint settings.
fn build_client(url: &ModelUrl) -> Result<Gemini, RathError> {
    if url.base_url.is_some() {
        return Err(RathError::unsupported(Provider::Gemini, "custom endpoint"));
    }
    let api_key = if let Some(key) = &url.api_key {
        key.clone()
    } else {
        std::env::var("GEMINI_API_KEY").map_err(|error| {
            RathError::new(
                crate::core::ErrorKind::Validation,
                "GEMINI_API_KEY is not set",
            )
            .with_source(crate::core::error::credential_cause(&error))
        })?
    };
    let model_id = if url.model.starts_with("models/") {
        url.model.clone()
    } else {
        format!("models/{}", url.model)
    };
    let model = GeminiModel::Custom(model_id);
    Gemini::with_model(&api_key, model)
        .map_err(|e| errors::normalize(&e, "client construction", Some(&api_key)))
}

struct GeminiClient {
    client: Gemini,
    options: LlmOptions,
    url: ModelUrl,
}

/// Builds Gemini messages from history.
fn build_gemini_messages(history: &[Message]) -> Vec<GeminiMessage> {
    let mut msgs = Vec::new();
    let mut i = 0;
    while i < history.len() {
        match &history[i].role {
            Role::System => {
                i += 1;
            }
            Role::User => {
                msgs.push(user_to_message(&history[i]));
                i += 1;
            }
            Role::Assistant => {
                msgs.push(GeminiMessage::model(&history[i].content));
                i += 1;
            }
            Role::AssistantToolCalls { calls } => {
                let mut message = tool_calls_to_message(calls);
                if !history[i].content.is_empty() {
                    message.content.parts.get_or_insert_default().insert(
                        0,
                        Part::Text {
                            text: history[i].content.clone(),
                            thought: None,
                            thought_signature: None,
                        },
                    );
                }
                msgs.push(message);
                i += 1;
            }
            Role::Tool { .. } => {
                let (msg, consumed) = tool_responses_to_message(history, i);
                msgs.push(msg);
                i += consumed;
            }
        }
    }
    msgs
}

/// Translates supported attachments into Gemini parts; unmaterialized files are omitted.
fn gemini_part_from_attachment(att: &Attachment) -> Option<Part> {
    match att {
        Attachment::Inline { mime_type, data } => Some(Part::InlineData {
            inline_data: Blob::new(mime_type, data),
            media_resolution: None,
        }),
        Attachment::Url { mime_type, url } => Some(Part::FileData {
            file_data: GeminiFileData {
                mime_type: mime_type.clone(),
                file_uri: url.clone(),
            },
        }),
        Attachment::File { path, .. } => {
            tracing::warn!(path = %path, "file attachment was not materialized before Gemini serialization; dropping");
            None
        }
    }
}

/// Preserves user text and supported attachments in a Gemini content message.
fn user_to_message(message: &Message) -> GeminiMessage {
    if message.attachments.is_empty() {
        return GeminiMessage::user(message.content.clone());
    }

    let mut parts = message
        .attachments
        .iter()
        .filter_map(gemini_part_from_attachment)
        .collect::<Vec<_>>();
    if !message.content.is_empty() {
        parts.push(Part::Text {
            text: message.content.clone(),
            thought: None,
            thought_signature: None,
        });
    }
    GeminiMessage {
        content: Content {
            parts: Some(parts),
            role: Some(GeminiRole::User),
        },
        role: GeminiRole::User,
    }
}

/// Converts enabled function definitions to the Gemini tool schema or returns an error.
fn build_tools_spec(tools: &[ToolDefinition]) -> Result<Option<GeminiTool>, RathError> {
    if tools.is_empty() {
        return Ok(None);
    }
    let fns: Vec<FunctionDeclaration> = tools
        .iter()
        .map(build_fn_decl)
        .collect::<Result<Vec<_>, _>>()?;
    if fns.is_empty() {
        Ok(None)
    } else {
        Ok(Some(GeminiTool::with_functions(fns)))
    }
}

/// Converts `AssistantToolCalls` history into a model-role message.
fn tool_calls_to_message(calls: &[ToolCall]) -> GeminiMessage {
    let parts: Vec<Part> = calls
        .iter()
        .map(|c| {
            let thought_sig = c
                .thought_signatures
                .as_ref()
                .and_then(|v| v.first())
                .cloned();
            let mut function_call = GeminiFunctionCall::new(&c.name, c.args.clone());
            function_call.id = native_tool_call_id(&c.id);
            Part::FunctionCall {
                function_call,
                thought_signature: thought_sig,
            }
        })
        .collect();
    GeminiMessage {
        content: Content {
            parts: Some(parts),
            role: Some(GeminiRole::Model),
        },
        role: GeminiRole::Model,
    }
}

/// Groups consecutive `Tool` history entries into one user-role message.
fn tool_responses_to_message(history: &[Message], start: usize) -> (GeminiMessage, usize) {
    let mut parts = Vec::new();
    let mut i = start;
    while i < history.len() {
        let Role::Tool { call_id } = &history[i].role else {
            break;
        };
        let call = resolve_tool_call(&history[..start], call_id);
        let name = call.map_or(call_id.as_str(), |call| call.name.as_str());
        let mut function_response =
            GeminiFunctionResponse::new(name, tool_response_object(&history[i].content));
        function_response.id = call.and_then(|call| native_tool_call_id(&call.id));
        parts.push(Part::FunctionResponse { function_response });
        // Append any attachments produced by this tool call as additional parts.
        for part in history[i]
            .attachments
            .iter()
            .filter_map(gemini_part_from_attachment)
        {
            parts.push(part);
        }
        i += 1;
    }
    let msg = GeminiMessage {
        content: Content {
            parts: Some(parts),
            role: Some(GeminiRole::User),
        },
        role: GeminiRole::User,
    };
    (msg, i - start)
}

/// Gemini requires object responses; preserve objects and envelope every other result.
/// This adapts provider transport only, leaving caller history and tool contracts unchanged.
fn tool_response_object(content: &str) -> Value {
    let value =
        serde_json::from_str::<Value>(content).unwrap_or_else(|_| Value::String(content.into()));
    if value.is_object() {
        value
    } else {
        serde_json::json!({"output":value})
    }
}

/// Resolves the latest matching call from the history preceding a tool result.
fn resolve_tool_call<'a>(history: &'a [Message], call_id: &str) -> Option<&'a ToolCall> {
    for msg in history.iter().rev() {
        if let Role::AssistantToolCalls { calls } = &msg.role {
            for c in calls {
                if c.id == call_id {
                    return Some(c);
                }
            }
        }
    }
    tracing::error!(
        call_id,
        "could not resolve tool call name from history; using call_id as fallback"
    );
    None
}

/// Encodes native IDs with characters safe for replay through other providers.
fn tool_call_id(native: Option<&str>, name: &str, index: usize) -> String {
    match native.filter(|id| !id.is_empty()) {
        Some(id) => format!("gemini_{}_", URL_SAFE_NO_PAD.encode(id)),
        None => format!("{name}_{index}"),
    }
}

/// Recovers a Gemini ID. Local correlation IDs end in a numeric call index.
fn native_tool_call_id(id: &str) -> Option<String> {
    let encoded = id.strip_prefix("gemini_")?.strip_suffix('_')?;
    let bytes = URL_SAFE_NO_PAD.decode(encoded).ok()?;
    String::from_utf8(bytes).ok().filter(|id| !id.is_empty())
}

/// Uses Gemini's JSON Schema field so non-string enum values retain their types.
fn build_fn_decl(tool: &ToolDefinition) -> Result<FunctionDeclaration, RathError> {
    let sanitized = schema::sanitize_strict(tool.parameters.clone())?;
    let json = serde_json::json!({
        "name": tool.name,
        "description": tool.description,
        "parametersJsonSchema": sanitized,
    });
    serde_json::from_value(json)
        .map_err(|error| RathError::from_native_error(crate::core::ErrorKind::Serialize, &error))
}

/// Maps the raw Gemini response into a [`LlmOutput`].
fn map_response(
    response: GenerationResponse,
    wants_json_output: bool,
) -> Result<LlmResponse, RathError> {
    check_generation_limit(&response)?;
    let usage = response.usage_metadata.as_ref().map(|usage| TokenUsage {
        input: usage.prompt_token_count.map(|v| v as u32),
        output: usage.candidates_token_count.map(|v| v as u32),
    });
    let provider_model = response.model_version.clone();
    let raw_metadata = Some(serde_json::json!({
        "response_id": response.response_id.clone(),
    }));
    let fcs = response.function_calls_with_thoughts();
    if !fcs.is_empty() {
        let thought_text = collect_visible_text(&response);
        let thought = (!thought_text.is_empty()).then_some(thought_text);
        let calls: Vec<ToolCall> = fcs
            .iter()
            .enumerate()
            .map(|(idx, (fc, sig))| ToolCall {
                id: tool_call_id(fc.id.as_deref(), &fc.name, idx),
                name: fc.name.clone(),
                args: fc.args.clone(),
                thought_signatures: sig
                    .or(fc.thought_signature.as_ref())
                    .map(|s| vec![s.to_string()]),
            })
            .collect();
        return Ok(LlmResponse::new(
            Provider::Gemini,
            LlmOutput::ToolCalls {
                text: thought,
                calls,
            },
        )
        .with_usage(usage)
        .with_provider_model(provider_model)
        .with_raw_metadata(raw_metadata));
    }
    let text = collect_visible_text(&response);
    Ok(LlmResponse::new(
        Provider::Gemini,
        LlmOutput::Output(decode_nonempty(&text, wants_json_output)?),
    )
    .with_usage(usage)
    .with_provider_model(provider_model)
    .with_raw_metadata(raw_metadata))
}

/// Joins visible answer parts of the selected candidate, excluding provider thought summaries.
fn collect_visible_text(response: &GenerationResponse) -> String {
    let mut text = String::new();
    for part in response
        .candidates
        .first()
        .and_then(|c| c.content.parts.as_ref())
        .into_iter()
        .flatten()
    {
        if let Part::Text {
            text: part,
            thought,
            ..
        } = part
            && *thought != Some(true)
        {
            text.push_str(part);
        }
    }
    text
}

fn wants_json_output(options: &LlmOptions) -> bool {
    options.wants_json_output()
}

fn response_schema(options: &LlmOptions) -> Result<Option<Value>, RathError> {
    if !wants_json_output(options) {
        return Ok(None);
    }
    options
        .output_schema()
        .map(|value| schema::sanitize_strict(value.clone()))
        .transpose()
}

/// Validates and decodes the Gemini safety settings supported by this adapter.
fn gemini_safety_settings_from_provider_config(
    provider_config: &Option<Value>,
) -> Result<Option<Vec<SafetySetting>>, RathError> {
    let Some(config) = provider_config else {
        return Ok(None);
    };
    let Value::Object(map) = config else {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "Gemini provider_config must be a JSON object",
        ));
    };

    if let Some(key) = map.keys().find(|key| key.as_str() != "safetySettings") {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            format!("unsupported Gemini provider_config key '{key}'"),
        ));
    }

    map.get("safetySettings")
        .map(|value| {
            serde_json::from_value::<Vec<SafetySetting>>(value.clone()).map_err(|e| {
                RathError::new(
                    crate::core::ErrorKind::Validation,
                    "invalid Gemini provider_config.safetySettings",
                )
                .with_source(RathError::from_native_error(
                    crate::core::ErrorKind::Deserialize,
                    &e,
                ))
            })
        })
        .transpose()
}

impl GeminiClient {
    /// Builds one direct request to the bound Gemini model when SDK dispatch cannot accept headers.
    fn post(
        &self,
        operation: &str,
        headers: &::http::HeaderMap,
    ) -> Result<reqwest::RequestBuilder, RathError> {
        let base = self
            .url
            .base_url
            .as_deref()
            .unwrap_or("https://generativelanguage.googleapis.com/v1beta");
        let model = self.url.model.trim_start_matches("models/");
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| RathError::from_native_error(crate::ErrorKind::Transport, &e))?;
        crate::provider_call::attach(
            http.post(format!(
                "{}/models/{model}:{operation}",
                base.trim_end_matches('/')
            ))
            .header(
                "x-goog-api-key",
                self.url.api_key.as_deref().unwrap_or_default(),
            ),
            headers,
        )
    }
}

impl LlmBackend for GeminiClient {
    async fn execute_with_headers(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<LlmResponse, RathError> {
        let body = request::build_request(
            &self.client,
            self.url.model(),
            &self.options,
            messages,
            false,
        )?
        .build();
        crate::core::error::http::mapped_generation(
            self.post("generateContent", headers)?.json(&body),
            Provider::Gemini,
            "generation",
            &[self.url.api_key.as_deref().unwrap_or_default()],
            |raw| {
                let response = serde_json::from_value(raw)
                    .map_err(|e| RathError::from_native_error(crate::ErrorKind::Deserialize, &e))?;
                crate::llm::output::finish(
                    &self.options,
                    map_response(response, wants_json_output(&self.options))?,
                )
            },
        )
        .await
    }

    async fn execute_stream_with_headers<'a>(
        &'a self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::LlmStream<'a>, RathError> {
        streaming::start_with_headers(self, messages, headers).await
    }
    async fn count_tokens_with_headers(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::TokenCount, RathError> {
        self.count_with_headers(&self.options, messages, false, headers)
            .await
    }
    async fn count_content_tokens_with_headers(
        &self,
        content: &str,
        headers: &::http::HeaderMap,
    ) -> Result<crate::llm::TokenCount, RathError> {
        self.count_with_headers(
            &LlmOptions::default(),
            &[Message::user(content)],
            true,
            headers,
        )
        .await
    }

    async fn execute_stream<'a>(
        &'a self,
        messages: &[Message],
    ) -> Result<crate::llm::LlmStream<'a>, RathError> {
        streaming::start(self, messages).await.map_err(|error| {
            errors::context(error, "streaming generation", self.url.api_key.as_deref())
        })
    }
    fn model_url(&self) -> &ModelUrl {
        &self.url
    }

    fn options(&self) -> &crate::llm::LlmOptions {
        &self.options
    }

    fn estimate_tokens(&self, messages: &[Message]) -> Result<crate::llm::TokenCount, RathError> {
        self.estimate_request(&self.options, messages, false)
            .map_err(|error| {
                errors::context(error, "token estimation", self.url.api_key.as_deref())
            })
    }

    async fn count_tokens(
        &self,
        messages: &[Message],
    ) -> Result<crate::llm::TokenCount, RathError> {
        self.count_request(&self.options, messages, false)
            .await
            .map_err(|error| errors::context(error, "token counting", self.url.api_key.as_deref()))
    }

    fn estimate_content_tokens(&self, content: &str) -> Result<crate::llm::TokenCount, RathError> {
        self.estimate_request(&LlmOptions::default(), &[Message::user(content)], true)
            .map_err(|error| {
                errors::context(error, "token estimation", self.url.api_key.as_deref())
            })
    }

    async fn count_content_tokens(
        &self,
        content: &str,
    ) -> Result<crate::llm::TokenCount, RathError> {
        self.count_request(&LlmOptions::default(), &[Message::user(content)], true)
            .await
            .map_err(|error| errors::context(error, "token counting", self.url.api_key.as_deref()))
    }

    /// Dispatches a validated request and rejects token-limited output before interpreting it.
    async fn execute(&self, messages: &[Message]) -> Result<LlmResponse, RathError> {
        let wants_json_output = wants_json_output(&self.options);
        let response = request::build_request(
            &self.client,
            self.url.model(),
            &self.options,
            messages,
            false,
        )
        .map_err(|error| errors::context(error, "generation", self.url.api_key.as_deref()))?
        .execute()
        .await
        .map_err(|e| errors::normalize(&e, "generation", self.url.api_key.as_deref()))?;
        let raw = serde_json::to_value(&response)
            .map_err(|e| RathError::from_native_error(crate::core::ErrorKind::Serialize, &e))?;
        map_response(response, wants_json_output)
            .and_then(|response| crate::llm::output::finish(&self.options, response))
            .map_err(|error| {
                errors::context(
                    errors::with_response(error, &raw),
                    "generation",
                    self.url.api_key.as_deref(),
                )
            })
    }
}

/// Creates a Gemini client.
/// Fails when the API key cannot be resolved.
pub fn new_client(url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
    crate::llm::counting::validate_options(Provider::Gemini, &options)?;
    let mut url = url.clone();
    url.api_key = Some(crate::llm::required_api_key(&url, "GEMINI_API_KEY")?);
    let client = build_client(&url)?;
    crate::llm::output::prepare(url.provider.clone(), url.model(), &options)?;
    Ok(LlmClient::from_backend(GeminiClient {
        client,
        options,
        url: url.clone(),
    }))
}

#[cfg(test)]
#[path = "gemini/tests/mod.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/gemini_final_output.rs"]
mod final_output_tests;

#[cfg(test)]
#[path = "tests/gemini_tool_results.rs"]
mod tool_result_tests;

fn check_generation_limit(response: &GenerationResponse) -> Result<(), RathError> {
    let raw = serde_json::to_value(response)
        .map_err(|error| RathError::from_native_error(crate::core::ErrorKind::Serialize, &error))?;
    crate::llm::counting::check_output_limit(Provider::Gemini, &raw)
}

/// Missing provider text is invalid before structured-output decoding.
fn decode_nonempty(text: &str, wants_json_output: bool) -> Result<Value, RathError> {
    if text.is_empty() {
        return Err(RathError::new(
            crate::core::ErrorKind::InvalidResponse,
            "missing nonempty candidates[].content.parts[].text or functionCall",
        ));
    }
    decode_output_text(text, wants_json_output)
}
