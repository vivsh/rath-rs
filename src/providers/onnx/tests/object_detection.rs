use super::*;

#[test]
fn yolox_decodes_grid_boxes_and_suppresses_only_the_same_class() {
    let mut output = vec![0.0; 3549 * 85];
    let backpack = 24;
    // Two cells predict the same box, and the second has a lower backpack score.
    for (cell, offset, probability) in [(53, 0.5, 0.9), (54, -0.5, 0.8)] {
        let row = &mut output[cell * 85..][..85];
        row[..5].copy_from_slice(&[offset, 0.5, 4.0_f32.ln(), 2.0_f32.ln(), 0.8]);
        row[5 + backpack] = probability;
    }
    output[53 * 85 + 5] = 0.6;
    let decoded = decode(
        Model::YoloxNano,
        &output,
        (80, 60),
        [0.5, 0.5],
        &[0, backpack],
        0.1,
    )
    .unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].label, "backpack");
    assert!((decoded[0].score - 0.72).abs() < 1e-6);
    assert_eq!(decoded[0].bounds, Rect::new(0, 8, 56, 32));
    assert_eq!(decoded[1].label, "person");
    assert_eq!(decoded[1].bounds, decoded[0].bounds);
}

#[test]
fn nanodet_decodes_the_last_stride_to_source_pixels() {
    let mut output = vec![0.0; 2125 * 112];
    let cell = 2125 - 25 + 12;
    let row = &mut output[cell * 112..][..112];
    row[24] = 0.75;
    for weights in row[80..].as_chunks_mut::<8>().0 {
        weights.fill(-30.0);
        weights[1] = 30.0;
    }
    let decoded = decode(Model::NanoDet, &output, (640, 160), [0.5, 2.0], &[24], 0.2).unwrap();
    assert_eq!(
        decoded,
        [ObjectDetection {
            label: "backpack".into(),
            score: 0.75,
            bounds: Rect::new(128, 32, 256, 64)
        }]
    );
}

#[test]
fn filter_is_exact_and_deduplicated() {
    assert_eq!(
        class_filter(Some(&["backpack", "person", "backpack"])).unwrap(),
        [0, 24]
    );
    for classes in [&[][..], &["red backpack"][..], &["Backpack"][..]] {
        let error = class_filter(Some(classes)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(matches!(
            error.local_media().unwrap().issue,
            crate::processing::LocalIssue::InvalidRequest
        ));
    }
}

#[test]
fn invalid_outputs_preserve_inference_diagnostics_even_for_unselected_classes() {
    let mut output = vec![0.0; 2125 * 112];
    output[0] = 1.1;
    for raw in [&output[..], &output[..3]] {
        let error = decode(Model::NanoDet, raw, (10, 10), [1.0; 2], &[24], 0.1).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidResponse);
        let detail = error.local_media().unwrap();
        assert_eq!(detail.input_index, Some(0));
        assert!(matches!(
            detail.issue,
            crate::processing::LocalIssue::ModelInference
        ));
    }
}

#[test]
fn decoded_rgba_composites_in_the_existing_byte_allocation() {
    let pixels = vec![255, 0, 0, 128, 7, 8, 9, 255, 30, 70, 120, 0];
    let address = pixels.as_ptr();
    let rgb = opaque_pixels(3, 1, pixels, true, 114).unwrap();
    assert_eq!(
        rgb.as_raw().as_slice(),
        &[185, 57, 57, 7, 8, 9, 114, 114, 114]
    );
    assert_eq!(rgb.as_raw().as_ptr(), address);
}

#[test]
fn decoded_inputs_require_positive_dimensions_and_exact_byte_length() {
    validate_pixels(2, 2, false, 12).unwrap();
    validate_pixels(2, 2, true, 16).unwrap();
    for (width, height, alpha, len) in [(0, 1, false, 0), (1, 1, false, 4), (1, 2, true, 7)] {
        let error = validate_pixels(width, height, alpha, len).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert_eq!(error.local_media().unwrap().input_index, Some(0));
    }
    assert!(validate_pixels(u32::MAX, u32::MAX, true, 0).is_err());
}
