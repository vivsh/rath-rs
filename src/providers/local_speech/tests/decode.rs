use super::*;
use crate::audio::generation::pcm16_wav;
use base64::{Engine, engine::general_purpose::STANDARD};

#[test]
fn stereo_is_downmixed_and_inline_encodings_are_equivalent() {
    let stereo = (0..160)
        .flat_map(|_| [0i16, 16384i16])
        .flat_map(i16::to_le_bytes)
        .collect();
    let mut wav = pcm16_wav(stereo, 16000).unwrap();
    wav[22..24].copy_from_slice(&2u16.to_le_bytes());
    wav[28..32].copy_from_slice(&64000u32.to_le_bytes());
    wav[32..34].copy_from_slice(&4u16.to_le_bytes());
    let decoded = pcm16k(AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: wav.clone(),
    })
    .unwrap();
    assert_eq!(decoded, vec![0.25; 160]);
    let base64 = pcm16k(AudioData::Base64 {
        mime_type: "audio/wav".into(),
        data: STANDARD.encode(wav),
    })
    .unwrap();
    assert_eq!(decoded, base64);
}

#[test]
fn rejects_missing_malformed_and_unsupported_audio() {
    for audio in [
        AudioData::Url {
            url: "https://example.com/test.wav".into(),
        },
        AudioData::Bytes {
            mime_type: "audio/wav".into(),
            data: vec![],
        },
        AudioData::Bytes {
            mime_type: "audio/unknown".into(),
            data: vec![1],
        },
        AudioData::Base64 {
            mime_type: "audio/wav".into(),
            data: "bad!".into(),
        },
    ] {
        assert!(validate(&audio).is_err());
        assert!(pcm16k(audio).is_err());
    }
    assert!(
        pcm16k(AudioData::Bytes {
            mime_type: "audio/wav".into(),
            data: b"broken".to_vec()
        })
        .is_err()
    );
}

#[test]
fn rejects_truncated_wav_with_valid_initial_packets() {
    let mut wav = pcm16_wav(vec![0; 32000], 16000).unwrap();
    wav.truncate(wav.len() - 4000);
    assert!(
        pcm16k(AudioData::Bytes {
            mime_type: "audio/wav".into(),
            data: wav
        })
        .is_err()
    );
}
