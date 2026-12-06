use super::*;
use crate::llm::{TokenCount, TokenCountSource, counting};

impl GeminiClient {
    /// Mirrors the SDK countTokens envelope and classifies unavailable endpoints consistently.
    pub(super) async fn count_with_headers(
        &self,
        options: &LlmOptions,
        messages: &[Message],
        minimal: bool,
        headers: &::http::HeaderMap,
    ) -> Result<TokenCount, RathError> {
        counting::validate_measurement(Provider::Gemini, options, messages, true)?;
        let input = request::build_request(
            &self.client,
            self.url.contract_model(),
            options,
            messages,
            minimal,
        )?
        .build();
        let body = serde_json::json!({"generateContentRequest":{
            "model":format!("models/{}",self.url.model.trim_start_matches("models/")), "contents":input.contents,
            "generationConfig":input.generation_config, "safetySettings":input.safety_settings,
            "tools":input.tools, "toolConfig":input.tool_config, "systemInstruction":input.system_instruction, "cachedContent":input.cached_content
        }});
        crate::core::error::http::mapped(
            self.post("countTokens", headers)?.json(&body),
            Provider::Gemini,
            "token counting",
            &[self.url.api_key.as_deref().unwrap_or_default()],
            |raw| {
                let count: gemini_rust::generation::CountTokensResponse =
                    serde_json::from_value(raw).map_err(|e| {
                        RathError::from_native_error(crate::ErrorKind::Deserialize, &e)
                    })?;
                Ok(TokenCount {
                    input_tokens: u64::from(count.total_tokens),
                    source: TokenCountSource::ProviderReported,
                })
            },
        )
        .await
        .map_err(|e| {
            let missing_model = e.http_status() == Some(404)
                && e.response_body()
                    .is_some_and(|b| counting::missing_model(&String::from_utf8_lossy(b.bytes())));
            if matches!(e.http_status(), Some(404 | 405 | 501)) && !missing_model {
                e.classified(crate::ErrorKind::UnsupportedCapability)
            } else {
                e
            }
        })
    }

    /// Estimates the prompt projection of the same request builder used for generation.
    pub(super) fn estimate_request(
        &self,
        options: &LlmOptions,
        messages: &[Message],
        minimal: bool,
    ) -> Result<TokenCount, RathError> {
        counting::validate_measurement(Provider::Gemini, options, messages, false)?;
        let request = request::build_request(
            &self.client,
            self.url.contract_model(),
            options,
            messages,
            minimal,
        )?
        .build();
        let payload = serde_json::to_value(request).map_err(|error| {
            RathError::from_native_error(crate::core::ErrorKind::Serialize, &error)
        })?;
        let mut prompt = counting::project(
            &payload,
            &["contents", "systemInstruction", "tools", "toolConfig"],
        );
        if let Some(config) = payload.get("generationConfig") {
            prompt["generationConfig"] = counting::project(
                config,
                &["responseMimeType", "responseSchema", "responseJsonSchema"],
            );
        }
        // An absent generation configuration and an empty projection have identical prompt meaning.
        if prompt
            .get("generationConfig")
            .is_some_and(|v| v.as_object().is_some_and(|m| m.is_empty()))
        {
            prompt.as_object_mut().map(|m| m.remove("generationConfig"));
        }
        let tools = payload["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| t["functionDeclarations"].as_array().map_or(0, Vec::len))
            .sum();
        counting::estimate(
            &prompt,
            payload["contents"].as_array().map_or(0, Vec::len),
            tools,
        )
    }

    /// Counts the complete supported request at the configured endpoint without fallback.
    pub(super) async fn count_request(
        &self,
        options: &LlmOptions,
        messages: &[Message],
        minimal: bool,
    ) -> Result<TokenCount, RathError> {
        counting::validate_measurement(Provider::Gemini, options, messages, true)?;
        let result = request::build_request(
            &self.client,
            self.url.contract_model(),
            options,
            messages,
            minimal,
        )?
        .count_tokens()
        .await
        .map_err(|error| count_error(error, self.url.api_key.as_deref()))?;
        Ok(TokenCount {
            input_tokens: u64::from(result.total_tokens),
            source: TokenCountSource::ProviderReported,
        })
    }
}

/// Distinguishes unavailable counting endpoints from other Gemini provider errors.
fn count_error(error: gemini_rust::client::Error, credential: Option<&str>) -> RathError {
    if let gemini_rust::client::Error::BadResponse { code, description } = &error {
        let model_error =
            *code == 404 && description.as_deref().is_some_and(counting::missing_model);
        if matches!(code, 404 | 405 | 501) && !model_error {
            return errors::normalize(&error, "token counting", credential)
                .classified(crate::core::ErrorKind::UnsupportedCapability);
        }
    }
    errors::normalize(&error, "token counting", credential)
}
