//! Shared ONNX loading and CPU tensor preparation for still-image models.
use crate::RathError;
#[cfg(feature = "local-pose")]
use crate::processing::still;
use crate::processing::{
    LocalIssue, LocalMediaDiagnostic, LocalStage, diagnostic::io_error, image::invalid, still_codec,
};
#[cfg(feature = "local-pose")]
use image::RgbaImage;
use image::imageops::FilterType;
#[cfg(feature = "local-object-detection")]
use image::{RgbImage, imageops};
use std::{collections::HashSet, fs::File, io::BufReader, path::Path, sync::Arc};
use tract_onnx::{
    pb::{
        tensor_proto::DataType, tensor_shape_proto::dimension::Value as DimValue, type_proto::Value,
    },
    prelude::*,
};

/// Opens and compiles one supported model on the blocking pool. The caller retains its plan.
pub(super) async fn load(
    op: &'static str,
    path: std::path::PathBuf,
    model_kind: &'static str,
    side: usize,
    input: &'static str,
    outputs: &'static [(&'static str, &'static [usize])],
) -> Result<Arc<TypedRunnableModel>, RathError> {
    tokio::task::spawn_blocking(move || load_plan(op, &path, model_kind, side, input, outputs))
        .await
        .map_err(|error| io_error(op, LocalStage::Validation, std::io::Error::other(error)))?
}

/// Verifies the graph endpoints and compiled output shapes before accepting model weights.
fn load_plan(
    op: &'static str,
    path: &Path,
    model_kind: &str,
    side: usize,
    input: &str,
    outputs: &[(&str, &[usize])],
) -> Result<Arc<TypedRunnableModel>, RathError> {
    let file = File::open(path).map_err(|error| io_error(op, LocalStage::Validation, error))?;
    let model_error =
        |error: TractError| invalid(op, &format!("Invalid {model_kind} ONNX model: {error:#}"));
    let onnx = tract_onnx::onnx().with_ignore_value_info(true);
    let proto = onnx
        .proto_model_for_read(&mut BufReader::new(file))
        .map_err(model_error)?;
    let graph = proto
        .graph
        .as_ref()
        .ok_or_else(|| invalid(op, "ONNX model has no graph"))?;
    // Older ONNX exports also list default initializer weights as graph inputs.
    let initializers: HashSet<_> = graph
        .initializer
        .iter()
        .map(|value| value.name.as_str())
        .collect();
    let mut inputs = graph
        .input
        .iter()
        .filter(|value| !initializers.contains(value.name.as_str()));
    let Some(endpoint) = inputs.next() else {
        return Err(invalid(op, "ONNX model has no runtime input"));
    };
    if inputs.next().is_some()
        || endpoint.name != input
        || !graph
            .output
            .iter()
            .map(|output| output.name.as_str())
            .eq(outputs.iter().map(|(name, _)| *name))
    {
        return Err(invalid(
            op,
            &format!("ONNX model endpoints do not match the selected {model_kind} model"),
        ));
    }
    let input_shape = [1, 3, side, side];
    let input_type = endpoint
        .r#type
        .as_ref()
        .and_then(|r#type| r#type.value.as_ref());
    let expected = input_shape.map(|dim| Some(DimValue::DimValue(dim as i64)));
    if !matches!(input_type, Some(Value::TensorType(tensor))
    if tensor.elem_type == DataType::Float as i32
        && tensor.shape.as_ref().is_some_and(|shape| {
            shape.dim.iter().map(|dim| &dim.value).eq(expected.iter())
        }))
    {
        return Err(invalid(
            op,
            &format!("ONNX input must contain f32 values with shape {input_shape:?}"),
        ));
    }
    let model = onnx
        .model_for_proto_model(&proto)
        .and_then(|model| model.into_optimized())
        .map_err(model_error)?;
    for (index, (name, shape)) in outputs.iter().enumerate() {
        let fact = model.output_fact(index).map_err(model_error)?;
        if fact.datum_type != f32::datum_type() || fact.shape.as_concrete() != Some(*shape) {
            return Err(invalid(
                op,
                &format!("ONNX output {name} must contain f32 values with shape {shape:?}"),
            ));
        }
    }
    model.into_runnable().map_err(model_error)
}

/// Input geometry and padding for a validated ONNX plan.
pub(super) struct ImageTensor {
    pub resized: (u32, u32),
    pub side: usize,
    pub background: f32,
    pub filter: FilterType,
}

/// Runs the verified model with a planar RGB or BGR tensor and caller-selected normalization.
/// Transparency is composited onto the same color used for any uncovered model input.
#[cfg(feature = "local-pose")]
pub(super) fn infer(
    op: &'static str,
    plan: &Arc<TypedRunnableModel>,
    pixels: RgbaImage,
    input: ImageTensor,
    preprocess: impl Fn([f32; 3]) -> [f32; 3],
) -> Result<TVec<TValue>, RathError> {
    let ImageTensor {
        resized: (width, height),
        background,
        filter,
        ..
    } = input;
    let pixels = still::resize_with_filter(pixels, width, height, filter)
        .map_err(|error| still_codec::failure(op, LocalStage::Render, Some(0), error))?;
    let rgb = pixels.pixels().map(|pixel| {
        let [r, g, b, alpha] = pixel.0;
        let alpha = f32::from(alpha) / 255.0;
        [r, g, b].map(|channel| f32::from(channel) * alpha + background * (1.0 - alpha))
    });
    run(op, plan, &input, rgb, preprocess)
}

/// Runs a detector on already opaque RGB pixels. Avoids a full-size floating-point alpha raster.
#[cfg(feature = "local-object-detection")]
pub(super) fn infer_rgb(
    op: &'static str,
    plan: &Arc<TypedRunnableModel>,
    pixels: RgbImage,
    input: ImageTensor,
    preprocess: impl Fn([f32; 3]) -> [f32; 3],
) -> Result<TVec<TValue>, RathError> {
    let (width, height) = input.resized;
    let pixels = if pixels.dimensions() == input.resized {
        pixels
    } else {
        still_codec::buffer_limit(pixels.width(), height, 16)
            .map_err(|error| still_codec::failure(op, LocalStage::Render, Some(0), error))?;
        imageops::resize(&pixels, width, height, input.filter)
    };
    let rgb = pixels.pixels().map(|pixel| pixel.0.map(f32::from));
    run(op, plan, &input, rgb, preprocess)
}

fn run(
    op: &'static str,
    plan: &Arc<TypedRunnableModel>,
    input: &ImageTensor,
    pixels: impl Iterator<Item = [f32; 3]>,
    preprocess: impl Fn([f32; 3]) -> [f32; 3],
) -> Result<TVec<TValue>, RathError> {
    let ImageTensor {
        resized: (width, _),
        side,
        background,
        ..
    } = *input;
    let tensor_error = |error: TractError| {
        inference_error(op, format!("Could not prepare ONNX image input: {error:#}"))
    };
    let mut tensor = Tensor::zero::<f32>(&[1, 3, side, side]).map_err(tensor_error)?;
    let plane_size = side * side;
    let mut view = tensor.try_as_plain_ram_mut().map_err(tensor_error)?;
    let pixels_out = view.as_slice_mut::<f32>().map_err(tensor_error)?;
    for (plane, color) in pixels_out
        .chunks_exact_mut(plane_size)
        .zip(preprocess([background; 3]))
    {
        if color != 0.0 {
            plane.fill(color);
        }
    }
    let width = width as usize;
    for (index, pixel) in pixels.enumerate() {
        let offset = index / width * side + index % width;
        for (plane, color) in preprocess(pixel).into_iter().enumerate() {
            pixels_out[plane * plane_size + offset] = color;
        }
    }
    plan.run(tvec!(tensor.into()))
        .map_err(|error| inference_error(op, format!("ONNX model execution failed: {error:#}")))
}

pub(super) fn output<'a>(op: &'static str, outputs: &'a [TValue]) -> Result<&'a [f32], RathError> {
    outputs
        .first()
        .ok_or_else(|| inference_error(op, "ONNX model omitted its output"))?
        .try_as_plain_ram()
        .and_then(|tensor| tensor.as_slice::<f32>())
        .map_err(|error| {
            inference_error(
                op,
                format!("ONNX output is not a CPU f32 tensor: {error:#}"),
            )
        })
}

pub(super) fn inference_error(op: &'static str, message: impl Into<String>) -> RathError {
    LocalMediaDiagnostic::new(LocalStage::Render, LocalIssue::ModelInference)
        .error(op, message)
        .with_local_input_index(0)
}
