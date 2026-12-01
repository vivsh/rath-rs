//! Caller-side completion for bounded scripted provider fixtures.
use super::rath::{
    JobStatus, RathError, Submission,
    audio::{stt::*, tts::*, voice::Voice, voice_clone::*, voice_design::*},
};

macro_rules! fixture {
    ($extension:ident,$backend:ident,$method:ident,$request:ty,$response:ty) => {
        pub(crate) trait $extension: $backend {
            /// Consumes the finite scripted status responses, propagating the original diagnostic.
            async fn $method(&self, request: &$request) -> Result<$response, RathError> {
                let receipt = match self.submit(request).await? {
                    Submission::Complete(out) => return Ok(out),
                    Submission::Queued(job) => job,
                };
                for _ in 0..8 {
                    match self.poll(&receipt).await? {
                        JobStatus::Succeeded(out) => return Ok(out),
                        JobStatus::Failed(error) => return Err(error),
                        JobStatus::Running { .. } | JobStatus::Queued { .. } => {}
                    }
                }
                panic!("fixture exceeded scripted checks")
            }
        }
        impl<T: $backend> $extension for T {}
    };
}
fixture!(
    SpeechFixture,
    TtsBackend,
    finish_speech,
    TtsRequest,
    TtsResponse
);
fixture!(
    TranscriptionFixture,
    SttBackend,
    finish_transcription,
    SttRequest,
    SttResponse
);
fixture!(
    DesignFixture,
    VoiceDesignBackend,
    finish_design,
    VoiceDesignRequest,
    VoiceDesignResponse
);
fixture!(
    CloneFixture,
    VoiceCloneBackend,
    finish_clone,
    VoiceCloneRequest,
    Voice
);
