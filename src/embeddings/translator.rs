//! Model-independent embedding task and retrieval text mappings.
use super::{EmbedRequest, EmbedTaskType, contract};
use crate::{Provider, RathError};
use serde::{Deserialize, Serialize};

/// Representation of text for a retrieval task.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalFormat {
    /// Supply the original text.
    Unchanged,
    /// Prepend a fixed literal prefix.
    Prefix(String),
    /// Compose explicit instructions and text using literal separators.
    InstructionThenText {
        default_instruction: Option<String>,
        instruction_prefix: String,
        separator: String,
        text_prefix: String,
    },
}
/// Task convention supported by an embedding model.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingTaskMapping {
    /// Use the provider's native task contract.
    #[default]
    ProviderDefault,
    /// Only unqualified text is supported.
    TextOnly,
    /// Translate retrieval documents and queries to input text.
    Retrieval {
        document: RetrievalFormat,
        query: RetrievalFormat,
    },
}
/// Model-specific embedding controls and retrieval conventions.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddingTranslator {
    task: EmbeddingTaskMapping,
    dimensions: Option<Vec<u32>>,
    truncate: Option<bool>,
}
impl EmbeddingTranslator {
    /// Declares native or text-based task handling.
    pub fn with_task(mut self, value: EmbeddingTaskMapping) -> Self {
        self.task = value;
        self
    }
    /// Declares the document/query text formats.
    pub fn with_retrieval(self, document: RetrievalFormat, query: RetrievalFormat) -> Self {
        self.with_task(EmbeddingTaskMapping::Retrieval { document, query })
    }
    /// Declares explicitly supported requested dimensions.
    pub fn with_dimensions(mut self, values: impl IntoIterator<Item = u32>) -> Self {
        self.dimensions = Some(values.into_iter().collect());
        self
    }
    /// Declares whether explicit truncation control is supported.
    pub fn with_truncation(mut self, supported: bool) -> Self {
        self.truncate = Some(supported);
        self
    }
    pub(crate) fn validate(
        &self,
        provider: &Provider,
        request: &EmbedRequest,
    ) -> Result<(), RathError> {
        contract::validate(request)?;
        if let Some(dimensions) = &self.dimensions {
            if dimensions.is_empty() || dimensions.contains(&0) {
                return Err(contract::invalid("invalid embedding dimension mapping"));
            }
            if request
                .output_dimensionality
                .is_some_and(|d| !dimensions.contains(&d))
            {
                return Err(RathError::unsupported(
                    provider.clone(),
                    "requested embedding dimensions",
                ));
            }
        }
        if self.truncate == Some(false) && request.truncate.is_some() {
            return Err(RathError::unsupported(
                provider.clone(),
                "embedding truncation control",
            ));
        }
        Ok(())
    }
    pub(crate) fn input(
        &self,
        provider: Provider,
        request: &EmbedRequest,
        native_tasks: bool,
    ) -> Result<Vec<String>, RathError> {
        self.validate(&provider, request)?;
        let unsupported =
            || RathError::unsupported(provider.clone(), "embedding task/title for selected model");
        if request.task_type.is_none() {
            return Ok(request.input.clone());
        }
        let format = match (&self.task, &request.task_type) {
            (EmbeddingTaskMapping::ProviderDefault, _) if native_tasks => {
                return Ok(request.input.clone());
            }
            (
                EmbeddingTaskMapping::Retrieval { document, .. },
                Some(EmbedTaskType::RetrievalDocument),
            ) if request.title.is_none() => document,
            (
                EmbeddingTaskMapping::Retrieval { query, .. },
                Some(EmbedTaskType::RetrievalQuery),
            ) => query,
            _ => return Err(unsupported()),
        };
        match format {
            RetrievalFormat::Unchanged if request.instructions.is_none() => {
                Ok(request.input.clone())
            }
            RetrievalFormat::Prefix(prefix) if request.instructions.is_none() => Ok(request
                .input
                .iter()
                .map(|text| format!("{prefix}{text}"))
                .collect()),
            RetrievalFormat::InstructionThenText {
                default_instruction,
                instruction_prefix,
                separator,
                text_prefix,
            } => {
                let instruction = request
                    .instructions
                    .as_deref()
                    .or(default_instruction.as_deref())
                    .ok_or_else(|| {
                        contract::invalid("retrieval queries require explicit instructions")
                    })?;
                Ok(request
                    .input
                    .iter()
                    .map(|text| {
                        format!("{instruction_prefix}{instruction}{separator}{text_prefix}{text}")
                    })
                    .collect())
            }
            _ => Err(unsupported()),
        }
    }
    pub(crate) fn uses_native_tasks(&self) -> bool {
        matches!(self.task, EmbeddingTaskMapping::ProviderDefault)
    }
}
