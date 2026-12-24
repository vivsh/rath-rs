//! Operation identities shared by the script and mock backends.
use std::fmt;

macro_rules! operations {
    ($( $(#[$attr:meta])* $variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(super) enum Operation {
            $( $(#[$attr])* $variant, )+
        }

        impl Operation {
            pub(super) fn name(self) -> &'static str {
                match self {
                    $( $(#[$attr])* Self::$variant => $name, )+
                }
            }
        }
    };
}
operations!(
    LlmOpen => "llm.open",
    LlmExecute => "llm.execute",
    LlmStream => "llm.stream",
    LlmEstimateTokens => "llm.estimate_tokens",
    LlmCountTokens => "llm.count_tokens",
    LlmEstimateContentTokens => "llm.estimate_content_tokens",
    LlmCountContentTokens => "llm.count_content_tokens",
    EmbeddingsOpen => "embeddings.open",
    EmbeddingsEmbed => "embeddings.embed",
    ImageOpen => "image.open",
    ImageValidate => "image.validate",
    ImageGenerate => "image.generate",
    ImageSubmit => "image.submit",
    ImagePoll => "image.poll",
    VideoOpen => "video.open",
    VideoValidate => "video.validate",
    VideoSubmit => "video.submit",
    VideoPoll => "video.poll",
    VideoWebhook => "video.webhook",
    SpeechOpen => "speech.open",
    SpeechValidate => "speech.validate",
    SpeechSubmit => "speech.submit",
    SpeechPoll => "speech.poll",
    SttOpen => "stt.open",
    SttValidate => "stt.validate",
    SttSubmit => "stt.submit",
    SttPoll => "stt.poll",
    SoundOpen => "sound.open",
    SoundValidate => "sound.validate",
    SoundSubmit => "sound.submit",
    SoundPoll => "sound.poll",
    MusicOpen => "music.open",
    MusicValidate => "music.validate",
    MusicSubmit => "music.submit",
    MusicPoll => "music.poll",
    VoiceDesignOpen => "voice_design.open",
    VoiceDesignValidate => "voice_design.validate",
    VoiceDesignSubmit => "voice_design.submit",
    VoiceDesignPoll => "voice_design.poll",
    VoiceDesignRegister => "voice_design.register",
    VoiceCloneOpen => "voice_clone.open",
    VoiceCloneValidate => "voice_clone.validate",
    VoiceCloneSubmit => "voice_clone.submit",
    VoiceClonePoll => "voice_clone.poll",
    BillingFetch => "billing.fetch",
    WebhookVerify => "webhook.verify",
    MediaUpload => "media.upload",
    #[cfg(feature = "local-face-detection")]
    FaceDetectionOpen => "face_detection.open",
    #[cfg(feature = "local-face-detection")]
    FaceDetectionExecute => "face_detection.execute",
    #[cfg(feature = "local-pose")]
    HeadPoseOpen => "head_pose.open",
    #[cfg(feature = "local-pose")]
    HeadPoseExecute => "head_pose.execute",
    #[cfg(feature = "local-pose")]
    BodyPoseOpen => "body_pose.open",
    #[cfg(feature = "local-pose")]
    BodyPoseExecute => "body_pose.execute",
    #[cfg(feature = "local-object-detection")]
    ObjectDetectionOpen => "object_detection.open",
    #[cfg(feature = "local-object-detection")]
    ObjectDetectionExecute => "object_detection.execute",
    #[cfg(feature = "local-media")]
    LocalExtractLastFrame => "local.extract_last_frame",
    #[cfg(feature = "local-media")]
    LocalRenderImage => "local.render_image",
    #[cfg(feature = "local-media")]
    LocalRenderStillClip => "local.render_still_clip",
    #[cfg(feature = "local-media")]
    LocalVideoThumbnail => "local.video_thumbnail",
    #[cfg(feature = "local-media")]
    LocalImageThumbnail => "local.image_thumbnail",
    #[cfg(feature = "local-media")]
    LocalMixAudio => "local.mix_audio",
    #[cfg(feature = "local-media")]
    LocalTrimVideo => "local.trim_video",
    #[cfg(feature = "local-media")]
    LocalTrimVideoFrames => "local.trim_video_frames",
    #[cfg(feature = "local-media")]
    LocalCopyVideoStream => "local.copy_video_stream",
    #[cfg(feature = "local-media")]
    LocalAssembleVideo => "local.assemble_video",
    #[cfg(feature = "local-media")]
    LocalRenderSequence => "local.render_sequence",
    #[cfg(feature = "local-media")]
    LocalProbeMedia => "local.probe_media",
    #[cfg(feature = "local-media")]
    LocalAudioDuration => "local.audio_duration",
    #[cfg(feature = "local-media")]
    LocalCountAudioSamples => "local.count_audio_samples",
    #[cfg(feature = "local-media")]
    LocalMeasurePictureTiming => "local.measure_picture_timing",
    #[cfg(feature = "local-media")]
    LocalValidateMedia => "local.validate_media",
    #[cfg(feature = "local-media")]
    LocalDetectAudibleSpan => "local.detect_audible_span",
);

impl Operation {
    pub(super) fn is_synchronous(self) -> bool {
        matches!(
            self,
            Self::LlmEstimateTokens | Self::LlmEstimateContentTokens
        )
    }
}
impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
