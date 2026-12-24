//! Prerecorded artifacts and typed local-operation mock backends.
use super::{
    Fixture, MockScenario, Reply, ScenarioBuilder,
    operation::Operation,
    scenario::{Claim, mismatch},
    script::{Input, Invocation, Key},
};
use crate::{RathError, processing::*};
use std::time::Duration;

/// Borrowed local operations, for predicates that need to inspect requests.
#[non_exhaustive]
pub enum LocalCall<'a> {
    /// Extract the final video frame.
    ExtractLastFrame(&'a ExtractLastFrame<'a>),
    /// Render or transform a still image.
    RenderImage(&'a RenderImage<'a>),
    /// Render a still clip.
    RenderStillClip(&'a RenderStillClip<'a>),
    /// Render a video thumbnail.
    VideoThumbnail(&'a VideoThumbnail<'a>),
    /// Render an image thumbnail.
    ImageThumbnail(&'a ImageThumbnail<'a>),
    /// Mix audio tracks.
    MixAudio(&'a MixAudio<'a>),
    /// Trim video.
    TrimVideo(&'a TrimVideo<'a>),
    /// Trim exactly spaced frames.
    TrimVideoFrames(&'a TrimVideoFrames<'a>),
    /// Copy encoded video and optionally mux audio.
    CopyVideoStream(&'a CopyVideoStream<'a>),
    /// Assemble a video.
    AssembleVideo(&'a AssembleVideo<'a>),
    /// Render a finished sequence.
    RenderSequence(&'a RenderSequence<'a>),
    /// Read media information.
    ProbeMedia(&'a ProbeMedia<'a>),
    /// Measure audio duration.
    AudioDuration(&'a AudioDuration<'a>),
    /// Count decoded audio samples.
    CountAudioSamples(&'a CountAudioSamples<'a>),
    /// Measure picture timing.
    MeasurePictureTiming(&'a MeasurePictureTiming<'a>),
    /// Validate media.
    ValidateMedia(&'a ValidateMedia<'a>),
    /// Find audible extent.
    DetectAudibleSpan(&'a DetectAudibleSpan<'a>),
    /// Detect faces in a still image.
    #[cfg(feature = "local-face-detection")]
    DetectFaces(&'a crate::vision::DetectFaces<'a>),
    /// Estimate head pose.
    #[cfg(feature = "local-pose")]
    EstimateHeadPose(&'a crate::vision::EstimateHeadPose<'a>),
    /// Detect body poses.
    #[cfg(feature = "local-pose")]
    DetectBodyPoses(&'a crate::vision::DetectBodyPoses<'a>),
    /// Detect objects in an encoded image or decoded frame.
    #[cfg(feature = "local-object-detection")]
    DetectObjects(&'a crate::vision::DetectObjects<'a>),
}

impl<T: Send + 'static> Reply<(), T> {
    /// Checks a borrowed local operation without retaining inputs or destinations.
    pub fn matching_local(
        self,
        description: impl Into<String>,
        check: impl for<'a> Fn(&LocalCall<'a>) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.matching_invocation(description, move |invocation| match &invocation.input {
            Input::Local(request) => check(request),
            _ => false,
        })
    }
}

/// Selects an operation on the scenario's local mock processor.
pub struct LocalScript {
    builder: ScenarioBuilder,
}
impl ScenarioBuilder {
    /// Scripts local processing independent of installed tools.
    pub fn local(self) -> LocalScript {
        LocalScript { builder: self }
    }
}

macro_rules! local_method {
    ($method:ident, $operation:ident, $output:ty) => {
        #[doc = concat!("Scripts ", stringify!($method), ".")]
        pub fn $method(self, reply: impl Into<Reply<(), $output>>) -> ScenarioBuilder {
            self.builder
                .expect(Key::new("local", Operation::$operation), |_| None, reply)
        }
    };
}
impl LocalScript {
    local_method!(extract_last_frame, LocalExtractLastFrame, Fixture);
    local_method!(render_image, LocalRenderImage, Fixture);
    local_method!(render_still_clip, LocalRenderStillClip, Fixture);
    local_method!(video_thumbnail, LocalVideoThumbnail, Fixture);
    local_method!(image_thumbnail, LocalImageThumbnail, Fixture);
    local_method!(mix_audio, LocalMixAudio, Fixture);
    local_method!(trim_video, LocalTrimVideo, Fixture);
    local_method!(trim_video_frames, LocalTrimVideoFrames, Fixture);
    local_method!(copy_video_stream, LocalCopyVideoStream, Fixture);
    local_method!(assemble_video, LocalAssembleVideo, Fixture);
    local_method!(render_sequence, LocalRenderSequence, Fixture);
    local_method!(probe_media, LocalProbeMedia, MediaInfo);
    local_method!(audio_duration, LocalAudioDuration, Duration);
    local_method!(count_audio_samples, LocalCountAudioSamples, u64);
    local_method!(
        measure_picture_timing,
        LocalMeasurePictureTiming,
        PictureTiming
    );
    local_method!(validate_media, LocalValidateMedia, ());
    local_method!(detect_audible_span, LocalDetectAudibleSpan, AudibleSpan);
}

/// Local scripted processor implementing the same ExecuteLocal traits as real processors.
#[derive(Clone)]
pub struct MockLocalProcessor {
    scenario: MockScenario,
}
impl MockScenario {
    /// Opens a mock processor sharing the scenario's expectations.
    pub fn local(&self) -> MockLocalProcessor {
        MockLocalProcessor {
            scenario: self.clone(),
        }
    }
}
impl MockLocalProcessor {
    /// Executes a scripted request and publishes any fixture.
    pub async fn execute<R: LocalRequest>(&self, request: R) -> Result<R::Output, RathError>
    where
        Self: ExecuteLocal<R>,
    {
        ExecuteLocal::execute(self, request).await
    }

    fn fixture(
        &self,
        operation: Operation,
        request: &LocalCall<'_>,
    ) -> Result<Claim<Fixture>, RathError> {
        self.scenario.claim(
            &Key::new("local", operation),
            &Invocation::new(Input::Local(request), None),
        )
    }

    async fn publish(
        &self,
        operation: Operation,
        mut claim: Claim<Fixture>,
        output: ImageOutput<'_>,
    ) -> Result<(), RathError> {
        claim.wait().await;
        let result = match claim
            .result
            .take()
            .ok_or_else(|| mismatch("missing mock fixture"))?
        {
            Err(error) => Err(error),
            Ok(fixture) => {
                let result = publish(fixture, output).await;
                if let Err(error) = &result {
                    self.scenario.unexpected(
                        &Key::new("local", operation),
                        format!("fixture publication failed for {operation}: {error}"),
                    );
                }
                result
            }
        };
        claim.complete()?;
        result
    }
}

async fn publish(fixture: Fixture, output: ImageOutput<'_>) -> Result<(), RathError> {
    let io =
        |error| crate::processing::diagnostic::io_error("mock_fixture", LocalStage::Render, error);
    match output {
        ImageOutput::File(path) => {
            crate::processing::publish_fixture("mock_fixture", path, async |staged| {
                match fixture {
                    Fixture::File(source) => {
                        tokio::fs::copy(source, staged).await.map_err(io)?;
                    }
                    Fixture::Bytes(bytes) | Fixture::Encoded { bytes, .. } => {
                        tokio::fs::write(staged, bytes).await.map_err(io)?
                    }
                }
                Ok(())
            })
            .await
        }
        ImageOutput::Buffer(buffer) => {
            *buffer = fixture.load().await?;
            Ok(())
        }
    }
}

macro_rules! file_operation {
    ($method:ident, $operation:ident, $request:ident, $request_var:ident, $destination:expr) => {
        impl ExecuteLocal<$request<'_>> for MockLocalProcessor {
            async fn execute(&self, $request_var: $request<'_>) -> Result<(), RathError> {
                let operation = Operation::$operation;
                let claim = self.fixture(operation, &LocalCall::$request(&$request_var))?;
                self.publish(operation, claim, $destination).await
            }
        }
    };
}
file_operation!(
    extract_last_frame,
    LocalExtractLastFrame,
    ExtractLastFrame,
    request,
    ImageOutput::File(request.output)
);
file_operation!(
    render_image,
    LocalRenderImage,
    RenderImage,
    request,
    request.output
);
file_operation!(
    render_still_clip,
    LocalRenderStillClip,
    RenderStillClip,
    request,
    ImageOutput::File(request.output())
);
file_operation!(
    video_thumbnail,
    LocalVideoThumbnail,
    VideoThumbnail,
    request,
    request.output
);
file_operation!(
    image_thumbnail,
    LocalImageThumbnail,
    ImageThumbnail,
    request,
    request.output
);
file_operation!(
    mix_audio,
    LocalMixAudio,
    MixAudio,
    request,
    ImageOutput::File(request.output)
);
file_operation!(
    trim_video,
    LocalTrimVideo,
    TrimVideo,
    request,
    ImageOutput::File(request.output)
);
file_operation!(
    trim_video_frames,
    LocalTrimVideoFrames,
    TrimVideoFrames,
    request,
    ImageOutput::File(request.output)
);
file_operation!(
    copy_video_stream,
    LocalCopyVideoStream,
    CopyVideoStream,
    request,
    ImageOutput::File(request.output)
);
file_operation!(
    assemble_video,
    LocalAssembleVideo,
    AssembleVideo,
    request,
    ImageOutput::File(request.output)
);
file_operation!(
    render_sequence,
    LocalRenderSequence,
    RenderSequence,
    request,
    ImageOutput::File(request.output)
);

macro_rules! read_operation {
    ($method:ident, $operation:ident, $request:ident, $output:ty) => {
        impl ExecuteLocal<$request<'_>> for MockLocalProcessor {
            async fn execute(&self, request: $request<'_>) -> Result<$output, RathError> {
                self.scenario
                    .run_async(
                        &Key::new("local", Operation::$operation),
                        &Invocation::new(Input::Local(&LocalCall::$request(&request)), None),
                    )
                    .await
            }
        }
    };
}
read_operation!(probe_media, LocalProbeMedia, ProbeMedia, MediaInfo);
read_operation!(audio_duration, LocalAudioDuration, AudioDuration, Duration);
read_operation!(
    count_audio_samples,
    LocalCountAudioSamples,
    CountAudioSamples,
    u64
);
read_operation!(
    measure_picture_timing,
    LocalMeasurePictureTiming,
    MeasurePictureTiming,
    PictureTiming
);
read_operation!(validate_media, LocalValidateMedia, ValidateMedia, ());
read_operation!(
    detect_audible_span,
    LocalDetectAudibleSpan,
    DetectAudibleSpan,
    AudibleSpan
);

#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
mod vision {
    use super::*;
    use crate::testing::remote::Bound;
    use crate::vision::*;
    macro_rules! vision_operation {
        ($selector:ident, $open:ident, $operation:ident, $script:ident, $options:ty, $request:ident, $output:ty) => {
            #[doc = concat!("Model-specific ", stringify!($selector), " expectations.")]
            pub struct $script {
                builder: ScenarioBuilder,
                key: Key,
            }
            impl ScenarioBuilder {
                #[doc = concat!("Selects the model for ", stringify!($selector), ".")]
                pub fn $selector(mut self, model: &str) -> $script {
                    let target = match super::super::script::target(model) {
                        Ok(value) => value,
                        Err(error) => {
                            self.errors.push(error.to_string());
                            String::new()
                        }
                    };
                    $script {
                        builder: self,
                        key: Key::new(target, Operation::$operation),
                    }
                }
            }
            impl $script {
                /// Expects a client construction using the resolved vision options.
                pub fn open(self, reply: impl Into<Reply<$options, ()>>) -> ScenarioBuilder {
                    self.builder.expect(
                        Key::new(self.key.target, Operation::$open),
                        |input| {
                            if let Input::Open(options) = input {
                                (*options as &dyn std::any::Any).downcast_ref::<$options>()
                            } else {
                                None
                            }
                        },
                        reply,
                    )
                }
                /// Expects one local inference.
                pub fn execute(self, reply: impl Into<Reply<(), $output>>) -> ScenarioBuilder {
                    self.builder.expect(self.key, |_| None, reply)
                }
            }
            impl ExecuteLocal<$request<'_>> for Bound {
                async fn execute(&self, request: $request<'_>) -> Result<$output, RathError> {
                    self.scenario
                        .run_async(
                            &Key::new(self.target(), Operation::$operation),
                            &self.invocation(Input::Local(&LocalCall::$request(&request)), None),
                        )
                        .await
                }
            }
        };
    }
    #[cfg(feature = "local-face-detection")]
    vision_operation!(
        face_detection,
        FaceDetectionOpen,
        FaceDetectionExecute,
        FaceScript,
        FaceDetectionOptions,
        DetectFaces,
        Vec<DetectedFace>
    );
    #[cfg(feature = "local-pose")]
    vision_operation!(
        head_pose,
        HeadPoseOpen,
        HeadPoseExecute,
        HeadPoseScript,
        HeadPoseOptions,
        EstimateHeadPose,
        HeadPose
    );
    #[cfg(feature = "local-pose")]
    vision_operation!(
        body_pose,
        BodyPoseOpen,
        BodyPoseExecute,
        BodyPoseScript,
        BodyPoseOptions,
        DetectBodyPoses,
        Vec<BodyPose>
    );
    #[cfg(feature = "local-object-detection")]
    vision_operation!(
        object_detection,
        ObjectDetectionOpen,
        ObjectDetectionExecute,
        ObjectDetectionScript,
        ObjectDetectionOptions,
        DetectObjects,
        Vec<ObjectDetection>
    );
}
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
pub use vision::*;
