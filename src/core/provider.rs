/// Supported provider backends.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum Provider {
    /// Google Gemini.
    Gemini,
    /// Ollama local runtime.
    Ollama,
    /// OpenAI-compatible endpoint.
    OpenAi,
    /// OpenRouter gateway.
    OpenRouter,
    /// fal model APIs.
    Fal,
    /// WaveSpeedAI media APIs.
    WaveSpeed,
    /// Krea AI media APIs.
    Krea,
    /// Replicate model inference.
    Replicate,
    /// Anthropic Claude.
    Anthropic,
    /// ElevenLabs native voice and speech APIs.
    ElevenLabs,
    /// Optional local CPU ONNX embeddings.
    FastEmbed,
    /// Local ONNX vision models. The scheme is reserved even without vision features.
    Onnx,
    /// Local Sherpa-ONNX speech synthesis.
    Sherpa,
    /// Local whisper.cpp speech recognition.
    Whisper,
    /// An application-registered provider; the owned name is its URL scheme.
    External(String),
}

/// Keep canonical URL spelling, iteration and aliases in one declaration. An exhaustive
/// match makes adding a provider without registering its scheme a compile-time error.
macro_rules! provider_schemes {
    ($($variant:ident => $scheme:literal $(| $alias:literal)*),+ $(,)?) => {
        impl Provider {
            /// Iterates canonical built-ins once, including feature-gated providers and excluding aliases.
            pub fn builtins() -> impl Iterator<Item = Self> {
                [$(Self::$variant),+].into_iter()
            }

            /// Borrows the canonical URL scheme or the external name owned by this value.
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $scheme,)+
                    Self::External(name) => name,
                }
            }
        }

        /// Resolves a built-in or alias without consulting any application registrations.
        pub(crate) fn builtin(scheme: &str) -> Option<Provider> {
            match scheme {
                $($scheme $(| $alias)* => Some(Provider::$variant),)+
                _ => None,
            }
        }
    };
}

provider_schemes! {
    Gemini => "gemini",
    Ollama => "ollama",
    OpenAi => "openai",
    OpenRouter => "openrouter",
    Fal => "fal",
    WaveSpeed => "wavespeed",
    Krea => "krea",
    Replicate => "replicate",
    Anthropic => "anthropic" | "claude",
    ElevenLabs => "elevenlabs",
    FastEmbed => "fastembed",
    Onnx => "onnx",
    Sherpa => "sherpa",
    Whisper => "whisper",
}

#[cfg(test)]
#[path = "tests/provider.rs"]
mod tests;
