//! Shared ONNX loading and CPU tensor preparation for the still-image pose models.
use super::{
    LocalIssue, LocalMediaDiagnostic, LocalStage, diagnostic::io_error, image::invalid, still,
    still_codec,
};
use crate::RathError;
use image::RgbaImage;
use std::{fs::File, io::BufReader, path::Path, sync::Arc};
use tract_onnx::{
    pb::{
        tensor_proto::DataType, tensor_shape_proto::dimension::Value as DimValue, type_proto::Value,
    },
    prelude::*,
};

/// Opens and compiles one supported model on the blocking pool. The caller retains its plan.
pub(super) async fn load(
    op: &'static str,
    path: &Path,
    side: usize,
    input: &'static str,
    outputs: &'static [(&'static str, &'static [usize])],
) -> Result<Arc<TypedRunnableModel>, RathError> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || load_plan(op, &path, side, input, outputs))
        .await
        .map_err(|error| io_error(op, LocalStage::Validation, std::io::Error::other(error)))?
}

/// Verifies the graph endpoints and compiled output shapes before accepting model weights.
fn load_plan(
    op: &'static str,
    path: &Path,
    side: usize,
    input: &str,
    outputs: &[(&str, &[usize])],
) -> Result<Arc<TypedRunnableModel>, RathError> {
    let file = File::open(path).map_err(|error| io_error(op, LocalStage::Validation, error))?;
    let model_error =
        |error: TractError| invalid(op, &format!("Invalid pose ONNX model: {error:#}"));
    let onnx = tract_onnx::onnx().with_ignore_value_info(true);
    let proto = onnx
        .proto_model_for_read(&mut BufReader::new(file))
        .map_err(model_error)?;
    let graph = proto
        .graph
        .as_ref()
        .ok_or_else(|| invalid(op, "Pose ONNX model has no graph"))?;
    if graph.input.len() != 1
        || graph.input[0].name != input
        || !graph
            .output
            .iter()
            .map(|output| output.name.as_str())
            .eq(outputs.iter().map(|(name, _)| *name))
    {
        return Err(invalid(
            op,
            "ONNX model endpoints do not match the selected pose estimator",
        ));
    }
    let input_shape = [1, 3, side, side];
    let input_type = graph.input[0]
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
            &format!("Pose ONNX input must contain f32 values with shape {input_shape:?}"),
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
                &format!("Pose ONNX output {name} must contain f32 values with shape {shape:?}"),
            ));
        }
    }
    model.into_runnable().map_err(model_error)
}

/// Runs the verified model with a planar RGB or BGR tensor and caller-selected normalization.
/// Transparency is composited onto the same color used for any uncovered model input.
pub(super) fn infer(
    op: &'static str,
    plan: &Arc<TypedRunnableModel>,
    pixels: RgbaImage,
    (width, height): (u32, u32),
    side: usize,
    background: f32,
    preprocess: impl Fn([f32; 3]) -> [f32; 3],
) -> Result<TVec<TValue>, RathError> {
    let pixels = still::resize(pixels, width, height)
        .map_err(|error| still_codec::failure(op, LocalStage::Render, Some(0), error))?;
    let plane_size = side * side;
    let mut input = vec![background; 3 * plane_size];
    for (plane, color) in input
        .chunks_exact_mut(plane_size)
        .zip(preprocess([background; 3]))
    {
        plane.fill(color);
    }
    for (x, y, pixel) in pixels.enumerate_pixels() {
        let alpha = f32::from(pixel[3]) / 255.0;
        let [r, g, b, _] = pixel.0;
        let rgb = [r, g, b].map(|channel| f32::from(channel) * alpha + background * (1.0 - alpha));
        let index = y as usize * side + x as usize;
        for (plane, color) in preprocess(rgb).into_iter().enumerate() {
            input[plane * plane_size + index] = color;
        }
    }
    let tensor = Tensor::from_shape(&[1, 3, side, side], &input)
        .map_err(|error| inference_error(op, format!("Could not prepare pose input: {error:#}")))?;
    plan.run(tvec!(tensor.into()))
        .map_err(|error| inference_error(op, format!("Pose model execution failed: {error:#}")))
}

pub(super) fn output<'a>(op: &'static str, outputs: &'a [TValue]) -> Result<&'a [f32], RathError> {
    outputs
        .first()
        .ok_or_else(|| inference_error(op, "Pose model omitted its output"))?
        .try_as_plain_ram()
        .and_then(|tensor| tensor.as_slice::<f32>())
        .map_err(|error| {
            inference_error(
                op,
                format!("Pose output is not a CPU f32 tensor: {error:#}"),
            )
        })
}

pub(super) fn inference_error(op: &'static str, message: impl Into<String>) -> RathError {
    LocalMediaDiagnostic::new(LocalStage::Render, LocalIssue::ModelInference)
        .error(op, message)
        .with_local_input_index(0)
}
