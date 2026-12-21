use super::*;
use crate::llm::counting;
use gemini_rust::ContentBuilder;

/// Builds the same provider request for generation, estimation, and native counting.
pub(super) fn build_request(
    client: &Gemini,
    model: &str,
    options: &LlmOptions,
    messages: &[Message],
    minimal: bool,
) -> Result<ContentBuilder, RathError> {
    let prepared = crate::llm::output::prepare(Provider::Gemini, model, options)?;
    let options = &prepared;
    validate_request(options, messages)?;
    let mut builder = generation_options(client.generate_content(), model, options, minimal);
    let mut system = options.effective_preamble().into_iter().collect::<Vec<_>>();
    system.extend(
        messages
            .iter()
            .filter(|m| matches!(m.role, Role::System))
            .map(|m| m.content.clone()),
    );
    if !system.is_empty() {
        builder = builder.with_system_prompt(system.join("\n\n"));
    }
    if let Some(settings) = gemini_safety_settings_from_provider_config(&options.provider_config)? {
        builder = builder.with_safety_settings(settings);
    }
    builder = builder.with_messages(build_gemini_messages(messages));
    if options.tool_choice != ToolChoice::Disabled
        && let Some(tools) = build_tools_spec(&options.tools)?
    {
        let mode = if options.tool_choice == ToolChoice::Required {
            FunctionCallingMode::Any
        } else {
            FunctionCallingMode::Auto
        };
        builder = builder.with_tool(tools).with_function_calling_mode(mode);
    }
    if wants_json_output(options) {
        builder = builder.with_response_mime_type("application/json");
        if let Some(schema) = response_schema(options)? {
            builder = builder.with_response_schema(schema);
        }
    }
    Ok(builder)
}

/// Retains generation defaults while omitting thinking entirely for standalone content.
fn generation_options(
    mut builder: ContentBuilder,
    _model: &str,
    options: &LlmOptions,
    minimal: bool,
) -> ContentBuilder {
    if !minimal {
        use crate::llm::GeminiThinkingLevel;
        let mapping = options
            .translator()
            .map(|policy| policy.thinking())
            .unwrap_or_default();
        if let Some(level) = mapping.gemini_level(options.thinking.as_ref()) {
            let level = match level {
                GeminiThinkingLevel::Minimal => gemini_rust::ThinkingLevel::Minimal,
                GeminiThinkingLevel::Low => gemini_rust::ThinkingLevel::Low,
                GeminiThinkingLevel::Medium => gemini_rust::ThinkingLevel::Medium,
                GeminiThinkingLevel::High => gemini_rust::ThinkingLevel::High,
            };
            builder = builder.with_thinking_level(level);
        } else {
            builder =
                builder.with_thinking_budget(mapping.gemini_budget(options.thinking.as_ref()));
        }
    }
    if let Some(t) = options.temperature {
        builder = builder.with_temperature(t);
    }
    if let Some(cap) = options.max_output_tokens {
        builder = builder.with_max_output_tokens(cap as i32);
    }
    builder
}

/// Validates the same options and message boundary before all Gemini request paths.
fn validate_request(options: &LlmOptions, messages: &[Message]) -> Result<(), RathError> {
    counting::validate_options(Provider::Gemini, options)?;
    validate_tools(Provider::Gemini, &options.tools)?;
    if messages.is_empty()
        || matches!(
            messages.last().map(|m| &m.role),
            Some(Role::AssistantToolCalls { .. })
        )
    {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "messages must be nonempty and end without unresolved tool calls",
        ));
    }
    Ok(())
}
