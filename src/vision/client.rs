//! The only dynamic boundary for borrowed vision requests.

/// A vision client owns exactly one backend and boxes the future only at dispatch.
macro_rules! vision_client {
    ($options:ident, $method:ident, $client:ident, $erased:ident,
     $request:ident, $output:ty, $description:literal) => {
        #[doc = concat!("Construction settings for ", $description, ". ONNX requires a local model file.")]
        #[derive(Debug, Clone, Default)]
        pub struct $options {
            pub(crate) model_file: Option<std::path::PathBuf>,
        }
        impl $options {
            /// Selects a local model. The builder does no file I/O.
            pub fn with_model_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
                self.model_file = Some(path.into());
                self
            }

            /// Borrows the selected path for an application factory.
            pub fn model_file(&self) -> Option<&std::path::Path> {
                self.model_file.as_deref()
            }

            /// Opens a built-in client. Missing or incompatible weights fail before inference.
            pub async fn create(self, url: &str) -> Result<$client, crate::RathError> {
                crate::registry::ProviderRegistry::with_builtins().$method(url, self).await
            }
        }

        #[doc = concat!("Reusable ", $description, " client. The backend outlives its registry.")]
        pub struct $client {
            inner: Box<dyn $erased>,
        }
        impl $client {
            /// Takes ownership of a backend or mock without opening a model.
            pub fn from_backend<B>(backend: B) -> Self
            where
                B: for<'a> crate::processing::ExecuteLocal<$request<'a>> + Send + 'static,
            {
                Self { inner: Box::new(backend) }
            }

            /// Executes one borrowed request. Invalid input and inference errors are returned directly.
            pub async fn execute(&self, request: $request<'_>) -> Result<$output, crate::RathError> {
                self.inner.execute(request).await
            }
        }

        impl crate::processing::ExecuteLocal<$request<'_>> for $client {
            async fn execute(&self, request: $request<'_>) -> Result<$output, crate::RathError> {
                self.execute(request).await
            }
        }

        trait $erased: Send + Sync {
            fn execute<'a>(&'a self, request: $request<'a>) -> super::client::VisionFuture<'a, $output>;
        }
        impl<B> $erased for B
        where
            B: for<'a> crate::processing::ExecuteLocal<$request<'a>> + Send,
        {
            fn execute<'a>(&'a self, request: $request<'a>) -> super::client::VisionFuture<'a, $output> {
                Box::pin(crate::processing::ExecuteLocal::execute(self, request))
            }
        }
    };
}

pub(super) use vision_client;
pub(super) type VisionFuture<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<T, crate::RathError>> + Send + 'a>>;
