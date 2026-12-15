//! Shared dispatch for audio clients with a typed submission and a single status check.

/// Generate the private dispatch boundary and typed forwarding methods in the client's module.
/// The capability supplies its backend contract, concrete handle and synchronous validator.
macro_rules! audio_job_client {
    (
        client: $client:ident, backend: $backend:ident, erased: $erased:ident,
        request: $request:ty, submitted: $submitted:ty, output: $output:ty,
        #[doc = $validate_doc:literal]
        validate: $validate:path $(,)?
    ) => {
        type ErasedFuture<'a, T> =
            ::std::pin::Pin<Box<dyn ::std::future::Future<Output = T> + Send + 'a>>;

        trait $erased: Send + Sync {
            fn validate(&self, request: &$request) -> Result<(), $crate::RathError>;
            fn supports_webhook_url(&self) -> bool;
            fn submit<'a>(
                &'a self,
                request: &'a $request,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$submitted, $crate::RathError>>;
            fn poll<'a>(
                &'a self,
                receipt: &'a $crate::JobReceipt,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$crate::JobStatus<$output>, $crate::RathError>>;
        }

        impl<B: $backend> $erased for B {
            fn validate(&self, request: &$request) -> Result<(), $crate::RathError> {
                $validate(self, request)
            }

            fn supports_webhook_url(&self) -> bool {
                $backend::supports_webhook_url(self)
            }

            /// Validate before constructing either future. A backend hook can do work immediately.
            fn submit<'a>(
                &'a self,
                request: &'a $request,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$submitted, $crate::RathError>> {
                if let Err(error) = $erased::validate(self, request) {
                    return Box::pin(async move { Err(error) });
                }
                match headers {
                    Some(h) => Box::pin($backend::submit_with_headers(self, request, h)),
                    None => Box::pin($backend::submit(self, request)),
                }
            }

            fn poll<'a>(
                &'a self,
                receipt: &'a $crate::JobReceipt,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$crate::JobStatus<$output>, $crate::RathError>> {
                match headers {
                    Some(h) => Box::pin($backend::poll_with_headers(self, receipt, h)),
                    None => Box::pin($backend::poll(self, receipt)),
                }
            }
        }

        impl $client {
            #[doc = $validate_doc]
            pub fn validate(&self, request: &$request) -> Result<(), $crate::RathError> {
                self.inner.validate(request)
            }

            /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
            pub fn with_provider_header(
                &self,
                name: &str,
                value: impl AsRef<[u8]>,
            ) -> Result<$crate::ProviderCall<'_, Self>, $crate::RathError> {
                $crate::ProviderCall::new(self).with_provider_header(name, value)
            }

            /// Wraps a prepared backend without I/O.
            pub fn from_backend<B: $backend + 'static>(backend: B) -> Self {
                Self {
                    inner: Box::new(backend),
                }
            }

            /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
            pub async fn submit(
                &self,
                request: &$request,
            ) -> Result<$submitted, $crate::RathError> {
                self.inner.submit(request, None).await
            }

            /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
            pub async fn poll(
                &self,
                receipt: &$crate::JobReceipt,
            ) -> Result<$crate::JobStatus<$output>, $crate::RathError> {
                self.inner.poll(receipt, None).await
            }
        }

        impl<'a> $crate::ProviderCall<'a, $client> {
            /// Consumes this handle and applies its headers only to the selected `submit` request.
            pub async fn submit(self, request: &$request) -> Result<$submitted, $crate::RathError> {
                self.client
                    .inner
                    .submit(request, Some(&self.headers))
                    .await
                    .map_err(|error| $crate::provider_call::sanitize(error, &self.headers))
            }

            /// Consumes this handle and applies its headers only to the selected `poll` request.
            pub async fn poll(
                self,
                receipt: &$crate::JobReceipt,
            ) -> Result<$crate::JobStatus<$output>, $crate::RathError> {
                self.client
                    .inner
                    .poll(receipt, Some(&self.headers))
                    .await
                    .map_err(|error| $crate::provider_call::sanitize(error, &self.headers))
                    .map(|result| $crate::provider_call::status(result, &self.headers))
            }
        }

        impl $backend for $client {
            fn validate(&self, request: &$request) -> Result<(), $crate::RathError> {
                $client::validate(self, request)
            }

            fn supports_webhook_url(&self) -> bool {
                self.inner.supports_webhook_url()
            }

            async fn submit_with_headers(
                &self,
                request: &$request,
                headers: &::http::HeaderMap,
            ) -> Result<$submitted, $crate::RathError> {
                $crate::ProviderCall::from_headers(self, headers)?
                    .submit(request)
                    .await
            }

            async fn poll_with_headers(
                &self,
                receipt: &$crate::JobReceipt,
                headers: &::http::HeaderMap,
            ) -> Result<$crate::JobStatus<$output>, $crate::RathError> {
                $crate::ProviderCall::from_headers(self, headers)?
                    .poll(receipt)
                    .await
            }

            async fn submit(&self, request: &$request) -> Result<$submitted, $crate::RathError> {
                $client::submit(self, request).await
            }

            async fn poll(
                &self,
                receipt: &$crate::JobReceipt,
            ) -> Result<$crate::JobStatus<$output>, $crate::RathError> {
                $client::poll(self, receipt).await
            }
        }
    };
}

pub(super) use audio_job_client;
