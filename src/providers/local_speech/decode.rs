//! Native decoding of inline audio for Whisper. No media URLs or subprocesses.
use super::{failed, invalid, unsupported};
use crate::{ErrorKind, Provider, RathError, audio::generation::AudioData};
use std::io::Cursor;
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error, formats::FormatOptions,
    io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

fn extension(mime: &str) -> Result<&'static str, RathError> {
    match mime {
        "audio/wav" | "audio/x-wav" | "audio/wave" => Ok("wav"),
        "audio/mpeg" | "audio/mp3" => Ok("mp3"),
        "audio/flac" | "audio/x-flac" => Ok("flac"),
        "audio/ogg" | "audio/vorbis" => Ok("ogg"),
        "audio/mp4" | "audio/x-m4a" | "audio/m4a" => Ok("m4a"),
        "audio/aac" => Ok("aac"),
        _ => Err(unsupported(
            Provider::Whisper,
            "local audio encoding; use WAV, MP3, FLAC, Ogg Vorbis or AAC",
        )),
    }
}

/// Checks the inline representation and supported MIME without allocating decoded audio.
pub(super) fn validate(audio: &AudioData) -> Result<(), RathError> {
    let (mime, _) = audio.inline_len()?;
    extension(mime)?;
    Ok(())
}

fn audio_error(error: Error) -> RathError {
    invalid("could not decode local audio file")
        .with_source(RathError::from_native_error(ErrorKind::Deserialize, &error))
}

/// Decodes, downmixes and resamples a complete owned recording to the Whisper input rate.
pub(super) fn pcm16k(audio: AudioData) -> Result<Vec<f32>, RathError> {
    let (extension, bytes) = match audio {
        AudioData::Bytes { mime_type, data } => (extension(&mime_type)?, data),
        other => {
            let (mime, bytes) = other.inline_bytes()?;
            (extension(mime)?, bytes.into_owned())
        }
    };
    let mut hint = Hint::new();
    hint.with_extension(extension);
    let media = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(
            &hint,
            media,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(audio_error)?
        .format;
    let track = format
        .default_track()
        .ok_or_else(|| invalid("audio file has no decodable track"))?;
    let track_id = track.id;
    let expected_wav_frames = (extension == "wav")
        .then_some(track.codec_params.n_frames)
        .flatten();
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(audio_error)?;
    let mut mono = Vec::new();
    let mut rate = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(Error::IoError(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(error) => return Err(audio_error(error)),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder.decode(&packet).map_err(audio_error)?;
        if decoded.frames() == 0 {
            continue;
        }
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if spec.rate == 0 || channels == 0 || rate.is_some_and(|value| value != spec.rate) {
            return Err(invalid("invalid or changing local audio sampling format"));
        }
        rate = Some(spec.rate);
        let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buffer.copy_interleaved_ref(decoded);
        let count = buffer.samples().len() / channels;
        if mono
            .len()
            .checked_add(count)
            .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err(invalid("local audio exceeds native sample-count limits"));
        }
        mono.try_reserve(count).map_err(|error| {
            failed("cannot allocate decoded audio")
                .with_source(RathError::from_native_error(ErrorKind::Other, &error))
        })?;
        for frame in buffer.samples().chunks_exact(channels) {
            let sample = frame.iter().map(|v| f64::from(*v)).sum::<f64>() / channels as f64;
            if !sample.is_finite() {
                return Err(invalid("audio contains non-finite samples"));
            }
            mono.push(sample.clamp(-1.0, 1.0) as f32);
        }
    }
    if expected_wav_frames.is_some_and(|expected| expected != mono.len() as u64) {
        return Err(invalid("WAV data ended before its declared sample count"));
    }
    let rate = rate
        .filter(|_| !mono.is_empty())
        .ok_or_else(|| invalid("audio contains no decoded samples"))?;
    if rate == 16000 {
        return Ok(mono);
    }
    let native_rate = i32::try_from(rate).map_err(|_| invalid("unsupported input sample rate"))?;
    let expected = (mono.len() as u64)
        .checked_mul(16000)
        .map(|n| n.div_ceil(u64::from(rate)))
        .filter(|n| *n > 0 && *n <= i32::MAX as u64)
        .ok_or_else(|| invalid("resampled audio exceeds native sample-count limits"))?;
    let resampler = sherpa_onnx::LinearResampler::create(native_rate, 16000)
        .ok_or_else(|| failed("failed to initialize local audio resampler"))?;
    let output = resampler.resample(&mono, true);
    if output.is_empty()
        || (output.len() as u64).abs_diff(expected) > 1
        || output.iter().any(|s| !s.is_finite())
    {
        return Err(failed(
            "local audio resampling returned invalid or incomplete samples",
        ));
    }
    Ok(output)
}

#[cfg(test)]
#[path = "tests/decode.rs"]
mod tests;
