use crate::core::error::http;
use crate::llm::LlmBackend;
mod measurement;
mod media;
mod streaming;
mod usage;
mod video;
pub(crate) use media::{new_image_client, new_sound_client, new_stt_client, new_tts_client};
pub(crate) use video::{new_video_client, verify_openrouter_video_webhook};

use reqwest::Client as HttpClient;
use serde_json::{Value, json};

use crate::llm::{
    Attachment, LlmClient, LlmOptions, LlmOutput, LlmResponse, Message, ModelUrl, Provider,
    RathError, Role, ThinkingLevel, TokenUsage, ToolCall, ToolChoice, ToolDefinition,
    configured_base_url, decode_output_text, required_api_key, validate_tools,
};

const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
const DEFAULT_API_KEY_ENV: &str = "OPENROUTER_API_KEY";

struct OpenRouterClient {
    http: HttpClient,
    api_key: String,
    base_url: String,
    model: String,
    options: LlmOptions,
    url: ModelUrl,
}

/// Creates an LLM client after validating output caps and resolving credentials.
pub fn new_client(url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
    crate::llm::counting::validate_options(Provider::OpenRouter, &options)?;
    let api_key = required_api_key(url, DEFAULT_API_KEY_ENV)?;
    Ok(LlmClient::from_backend(OpenRouterClient {
        http: HttpClient::new(),
        api_key,
        base_url: configured_base_url(url, DEFAULT_BASE_URL),
        model: url.model.clone(),
        options,
        url: url.clone(),
    }))
}

impl LlmBackend for OpenRouterClient {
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
                    .with_context(Provider::OpenRouter, "streaming generation")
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
                    .with_context(Provider::OpenRouter, "token estimation")
                    .sanitized(&[&self.api_key])
            })
    }

    fn estimate_content_tokens(&self, content: &str) -> Result<crate::llm::TokenCount, RathError> {
        self.estimate_request(&LlmOptions::default(), &[Message::user(content)])
            .map_err(|error| {
                error
                    .with_context(Provider::OpenRouter, "token estimation")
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
        crate::llm::counting::validate_options(Provider::OpenRouter, &self.options).map_err(
            |error| {
                error
                    .with_context(Provider::OpenRouter, "generation")
                    .sanitized(&[&self.api_key])
            },
        )?;
        validate_history(messages).map_err(|error| {
            error
                .with_context(Provider::OpenRouter, "generation")
                .sanitized(&[&self.api_key])
        })?;
        validate_tools(Provider::OpenRouter, &self.options.tools).map_err(|error| {
            error
                .with_context(Provider::OpenRouter, "generation")
                .sanitized(&[&self.api_key])
        })?;

        let tools_enabled =
            !self.options.tools.is_empty() && self.options.tool_choice != ToolChoice::Disabled;
        let wants_json_output = self.options.wants_json_output();
        let payload = build_payload(&self.model, &self.options, messages, tools_enabled);

        http::mapped_generation_raw(
            crate::provider_call::without_redirects(
                self.http
                    .post(chat_completions_endpoint(&self.base_url))
                    .bearer_auth(&self.api_key)
                    .json(&payload),
                headers,
            )?,
            Provider::OpenRouter,
            "generation",
            &[&self.api_key],
            |response, wire| {
                let mut result = map_response(response, wants_json_output)?;
                result.provider_cost = usage::cost(wire)?;
                Ok(result)
            },
        )
        .await
    }
}

fn chat_completions_endpoint(base_url: &str) -> String {
    format!("{}/chat/completions", base_url.trim_end_matches('/'))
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
        "messages": build_messages(messages, options.effective_preamble().as_deref()),
        "stream": false,
    });

    payload = crate::llm::native_defaults(payload, options.provider_config.as_ref());
    if let Some(cap) = options.max_output_tokens {
        payload["max_tokens"] = json!(cap);
    }
    if let Some(t) = options.temperature {
        payload["temperature"] = json!(t);
    }
    if let Some(level) = &options.thinking {
        payload["reasoning"] = json!({ "effort": reasoning_effort(level) });
    }

    if tools_enabled {
        payload["tools"] = Value::Array(build_tools(&options.tools));
        payload["tool_choice"] = match options.tool_choice {
            ToolChoice::Required => Value::String("required".into()),
            ToolChoice::Auto => Value::String("auto".into()),
            ToolChoice::Disabled => Value::String("none".into()),
        };
    }

    if options.wants_json_output() {
        payload["response_format"] = match options.output_schema() {
            Some(schema) => json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_output",
                    "strict": true,
                    "schema": schema,
                }
            }),
            None => json!({ "type": "json_object" }),
        };
    }

    payload
}

/// Maps explicit levels to OpenRouter's unified reasoning control; omission remains provider default.
fn reasoning_effort(level: &ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off => "none",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High => "high",
        ThinkingLevel::XHigh => "xhigh",
    }
}

/// Serializes retained history and adapter instructions into provider messages.
fn build_messages(history: &[Message], preamble: Option<&str>) -> Vec<Value> {
    let mut out = Vec::with_capacity(history.len() + usize::from(preamble.is_some()));
    if let Some(system) = preamble {
        out.push(json!({ "role": "system", "content": system }));
    }

    for msg in history {
        match &msg.role {
            Role::System => out.push(json!({ "role": "system", "content": msg.content })),
            Role::User => out.push(build_user_message(msg)),
            Role::Assistant => out.push(json!({ "role": "assistant", "content": msg.content })),
            Role::AssistantToolCalls { calls } => {
                let tool_calls: Vec<Value> = calls
                    .iter()
                    .map(|call| {
                        json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.args.to_string(),
                            }
                        })
                    })
                    .collect();
                out.push(json!({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": tool_calls,
                }));
            }
            Role::Tool { call_id } => {
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": msg.content,
                }));
                push_tool_attachment_messages(&mut out, &msg.attachments);
            }
        }
    }
    out
}

/// Serializes user text and supported attachments in provider content format.
fn build_user_message(message: &Message) -> Value {
    if message.attachments.is_empty() {
        return json!({ "role": "user", "content": message.content });
    }

    let mut parts = Vec::with_capacity(
        message.attachments.len() + if message.content.is_empty() { 0 } else { 1 },
    );
    parts.extend(message.attachments.iter().filter_map(openrouter_image_part));
    if !message.content.is_empty() {
        parts.push(json!({ "type": "text", "text": message.content }));
    }
    json!({ "role": "user", "content": parts })
}

fn push_tool_attachment_messages(out: &mut Vec<Value>, attachments: &[Attachment]) {
    for part in attachments.iter().filter_map(openrouter_image_part) {
        out.push(json!({
            "role": "user",
            "content": [part]
        }));
    }
}

/// Serializes supported image attachments and omits unsupported attachment forms.
fn openrouter_image_part(att: &Attachment) -> Option<Value> {
    let url = match att {
        Attachment::Inline { mime_type, data } if mime_type.starts_with("image/") => {
            Some(format!("data:{mime_type};base64,{data}"))
        }
        Attachment::Url { mime_type, url } if mime_type.starts_with("image/") => Some(url.clone()),
        Attachment::Inline { mime_type, .. } | Attachment::Url { mime_type, .. } => {
            tracing::warn!(mime_type = %mime_type, "OpenRouter attachment support is image-only for this path; dropping attachment");
            None
        }
        Attachment::File { path, .. } => {
            tracing::warn!(path = %path, "file attachment was not materialized before OpenRouter serialization; dropping");
            None
        }
    }?;
    Some(json!({
        "type": "image_url",
        "image_url": {
            "url": url,
        }
    }))
}

/// Serializes enabled tool definitions and their parameter schemas for this provider.
fn build_tools(tools: &[ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            })
        })
        .collect()
}

/// Rejects token-limited output before normalizing content, calls and usage.
fn map_response(response: Value, wants_json_output: bool) -> Result<LlmResponse, RathError> {
    crate::llm::counting::check_output_limit(Provider::OpenRouter, &response)?;
    check_response_failure(&response, "generation")?;
    let usage = reported_tokens(&response)?;
    let provider_model = response
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);
    let metadata = Some(json!({
        "id": response.get("id").cloned().unwrap_or(Value::Null),
        "object": response.get("object").cloned().unwrap_or(Value::Null),
    }));
    let message = response
        .pointer("/choices/0/message")
        .ok_or_else(|| RathError::invalid("missing choices[0].message", &response))?;

    let calls = collect_tool_calls(message)?;
    let output = if calls.is_empty() {
        let text = message
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                RathError::new(
                    crate::ErrorKind::InvalidResponse,
                    "missing choices[0].message.content or tool_calls",
                )
            })?;
        LlmOutput::Output(decode_response_text(text, wants_json_output)?)
    } else {
        LlmOutput::ToolCalls {
            text: message
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_owned),
            calls,
        }
    };
    Ok(LlmResponse::new(Provider::OpenRouter, output)
        .with_usage(usage)
        .with_provider_model(provider_model)
        .with_raw_metadata(metadata))
}

/// Distinguishes generated JSON decoding failures from malformed HTTP/SSE envelopes.
fn decode_response_text(text: &str, wants_json_output: bool) -> Result<Value, RathError> {
    decode_output_text(text, wants_json_output).map_err(|cause| {
        RathError::new(
            crate::ErrorKind::Deserialize,
            "OpenRouter returned invalid JSON output",
        )
        .with_source(cause)
    })
}

/// Preserves choice-level failures and refusals before interpreting any generated output.
pub(super) fn check_response_failure(
    response: &Value,
    operation: &'static str,
) -> Result<(), RathError> {
    let Some(choice) = response.pointer("/choices/0") else {
        return Ok(());
    };
    if let Some(error) = choice.get("error").filter(|error| !error.is_null()) {
        return Err(crate::core::error::provider_failure(
            Provider::OpenRouter,
            operation,
            error,
            &[],
        ));
    }
    let reason = choice.get("finish_reason").and_then(Value::as_str);
    let refused = choice
        .get("message")
        .or_else(|| choice.get("delta"))
        .and_then(|message| message.get("refusal"))
        .is_some_and(|refusal| !refusal.is_null() && refusal != "");
    let message = match reason {
        Some("error") => "OpenRouter generation failed",
        Some("content_filter") => "OpenRouter generation was blocked by a content filter",
        _ if refused => "OpenRouter refused to generate an answer",
        _ => return Ok(()),
    };
    Err(crate::core::error::provider_failure_message(
        Provider::OpenRouter,
        operation,
        response,
        &[],
        message,
    ))
}

/// Parses provider function calls and rejects malformed arguments or missing identifiers.
fn collect_tool_calls(message: &Value) -> Result<Vec<ToolCall>, RathError> {
    let mut calls = Vec::new();
    let Some(native_calls) = message.get("tool_calls").filter(|calls| !calls.is_null()) else {
        return Ok(calls);
    };
    let native_calls = native_calls.as_array().ok_or_else(|| {
        RathError::invalid("OpenRouter message.tool_calls must be an array", message)
    })?;
    for call in native_calls {
        calls.push(parse_tool_call(call)?);
    }
    Ok(calls)
}

/// Parses one native function call while retaining argument-decoder details.
fn parse_tool_call(call: &Value) -> Result<ToolCall, RathError> {
    let id = call.get("id").and_then(Value::as_str).ok_or_else(|| {
        RathError::new(
            crate::core::ErrorKind::InvalidResponse,
            "OpenRouter tool call missing id",
        )
    })?;
    let function = call.get("function").ok_or_else(|| {
        RathError::new(
            crate::core::ErrorKind::InvalidResponse,
            "OpenRouter tool call missing function",
        )
    })?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            RathError::new(
                crate::core::ErrorKind::InvalidResponse,
                "OpenRouter tool call missing function name",
            )
        })?;
    let raw_args = function
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            RathError::new(
                crate::core::ErrorKind::InvalidResponse,
                "function call missing string arguments",
            )
        })?;
    let args = serde_json::from_str(raw_args).map_err(|e| {
        RathError::new(
            crate::ErrorKind::Deserialize,
            "OpenRouter returned invalid JSON tool arguments",
        )
        .with_source(RathError::deserialize(&e, raw_args))
    })?;
    Ok(ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        args,
        thought_signatures: None,
    })
}

/// Reads the provider's optional counts from the decoded usage object.
fn reported_tokens(raw: &Value) -> Result<Option<TokenUsage>, RathError> {
    let Some(usage) = raw.get("usage").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if !usage.is_object() {
        return Err(RathError::invalid("invalid OpenRouter usage object", raw));
    }
    let count = |key: &str| {
        usage
            .get(key)
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| {
                        RathError::invalid(format!("invalid OpenRouter usage.{key}"), raw)
                    })
            })
            .transpose()
    };
    let tokens = TokenUsage {
        input: count("prompt_tokens")?,
        output: count("completion_tokens")?,
    };
    Ok((tokens.input.is_some() || tokens.output.is_some()).then_some(tokens))
}

#[cfg(test)]
#[path = "openrouter/tests/mod.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/openrouter_thinking.rs"]
mod thinking_tests;

#[cfg(test)]
#[path = "tests/openrouter_parsing.rs"]
mod parsing_tests;
