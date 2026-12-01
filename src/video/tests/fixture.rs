use super::*;
use crate::{JobStatus, RathError};
pub(crate) trait VideoFixture: VideoBackend {
    /// Completes one submitted fixture job using caller-owned checks.
    async fn finish_video(&self, request: &VideoRequest) -> Result<VideoResponse, RathError> {
        let job = self.submit(request).await?;
        for _ in 0..8 {
            match self.poll(&job).await? {
                JobStatus::Succeeded(out) => return Ok(out),
                JobStatus::Failed(error) => return Err(error),
                _ => (),
            }
        }
        panic!("fixture exceeded scripted checks")
    }
}
impl<T: VideoBackend> VideoFixture for T {}
