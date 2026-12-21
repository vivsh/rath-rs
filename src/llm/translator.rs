//! Model-specific LLM policies selected by the application catalogue.
use super::LlmOptions;
use crate::{ErrorKind, Provider, RathError};
use serde::{Deserialize, Serialize};

/// How the provider represents the portable reasoning level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingMapping {
    /// The transport's standard reasoning convention.
    #[default]
    ProviderDefault,
    /// Explicit numeric budgets for Gemini's thinking-budget transport.
    GeminiBudgets {
        /// Budget for off or unspecified depth.
        off: i32,
        /// Budget for low depth.
        low: i32,
        /// Budget for medium depth.
        medium: i32,
        /// Budget for high depth.
        high: i32,
        /// Budget for maximum depth.
        xhigh: i32,
    },
    /// Explicit wire levels for Gemini's thinking-level transport.
    GeminiLevels {
        /// Wire level for off or unspecified depth.
        off: GeminiThinkingLevel,
        /// Wire level for low depth.
        low: GeminiThinkingLevel,
        /// Wire level for medium depth.
        medium: GeminiThinkingLevel,
        /// Wire level for high depth.
        high: GeminiThinkingLevel,
        /// Wire level for maximum depth.
        xhigh: GeminiThinkingLevel,
    },
}

/// Levels in the Gemini thinking-level wire protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeminiThinkingLevel {
    /// Minimum reasoning level.
    Minimal,
    /// Low reasoning level.
    Low,
    /// Medium reasoning level.
    Medium,
    /// High reasoning level.
    High,
}

impl ThinkingMapping {
    pub(crate) fn gemini_budget(self, depth: Option<&crate::core::ThinkingLevel>) -> i32 {
        use crate::core::ThinkingLevel::*;
        let (off, low, medium, high, xhigh) = match self {
            Self::GeminiBudgets {
                off,
                low,
                medium,
                high,
                xhigh,
            } => (off, low, medium, high, xhigh),
            _ => (0, 512, 4096, 16384, i32::MAX),
        };
        match depth {
            None | Some(Off) => off,
            Some(Low) => low,
            Some(Medium) => medium,
            Some(High) => high,
            Some(XHigh) => xhigh,
        }
    }

    pub(crate) fn gemini_level(
        self,
        depth: Option<&crate::core::ThinkingLevel>,
    ) -> Option<GeminiThinkingLevel> {
        use crate::core::ThinkingLevel::*;
        let Self::GeminiLevels {
            off,
            low,
            medium,
            high,
            xhigh,
        } = self
        else {
            return None;
        };
        Some(match depth {
            None | Some(Off) => off,
            Some(Low) => low,
            Some(Medium) => medium,
            Some(High) => high,
            Some(XHigh) => xhigh,
        })
    }
}
/// How structured output is obtained when model tools are enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructuredOutputStrategy {
    /// The transport's standard behavior.
    #[default]
    ProviderDefault,
    /// Native structured output.
    Native,
    /// Use an exclusive final-output tool when a schema and tools are enabled.
    FinalToolWhenToolsEnabled,
}
/// Optional declared model limits and capabilities.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LlmCapabilities {
    /// Whether model tools are supported, if known.
    pub tools: Option<bool>,
    /// Whether structured JSON Schema is supported, if known.
    pub json_schema: Option<bool>,
    /// Declared context size for model selection.
    pub context_window: Option<u32>,
    /// Declared permitted generation-token cap.
    pub max_output_tokens: Option<u32>,
}
/// Immutable model-specific LLM settings, separate from the provider wire protocol.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LlmTranslator {
    thinking: ThinkingMapping,
    structured_output: StructuredOutputStrategy,
    capabilities: LlmCapabilities,
}
impl LlmTranslator {
    /// Selects the model's reasoning representation.
    pub fn with_thinking(mut self, value: ThinkingMapping) -> Self {
        self.thinking = value;
        self
    }
    /// Selects the model's structured output representation.
    pub fn with_structured_output(mut self, value: StructuredOutputStrategy) -> Self {
        self.structured_output = value;
        self
    }
    /// Supplies optional verified capability constraints.
    pub fn with_capabilities(mut self, value: LlmCapabilities) -> Self {
        self.capabilities = value;
        self
    }
    /// The declared reasoning representation.
    pub fn thinking(&self) -> ThinkingMapping {
        self.thinking
    }
    /// The declared structured output representation.
    pub fn structured_output(&self) -> StructuredOutputStrategy {
        self.structured_output
    }
    /// The declared model capabilities.
    pub fn capabilities(&self) -> &LlmCapabilities {
        &self.capabilities
    }
    pub(crate) fn validate(
        &self,
        provider: &Provider,
        options: &LlmOptions,
    ) -> Result<(), RathError> {
        if self.capabilities.context_window == Some(0)
            || self.capabilities.max_output_tokens == Some(0)
        {
            return Err(RathError::new(
                ErrorKind::Validation,
                "model token limits must be positive",
            ));
        }
        if self.thinking != ThinkingMapping::ProviderDefault && *provider != Provider::Gemini {
            return Err(RathError::unsupported(
                provider.clone(),
                "selected thinking mapping",
            ));
        }
        if self.capabilities.tools == Some(false)
            && !options.tools.is_empty()
            && options.tool_choice != super::ToolChoice::Disabled
        {
            return Err(RathError::unsupported(
                provider.clone(),
                "tools for selected model",
            ));
        }
        if self.capabilities.json_schema == Some(false) && options.output_schema().is_some() {
            return Err(RathError::unsupported(
                provider.clone(),
                "JSON schema for selected model",
            ));
        }
        if let (Some(max), Some(requested)) = (
            self.capabilities.max_output_tokens,
            options.max_output_tokens,
        ) && requested > max
        {
            return Err(RathError::unsupported(
                provider.clone(),
                "requested output token limit",
            ));
        }
        Ok(())
    }
}
