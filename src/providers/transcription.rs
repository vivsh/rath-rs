//! Language codes for the supported transcription contracts.
use crate::{Provider, RathError};

// fal Wizper and OpenAI Whisper share these two-letter input codes. Wizper also lists Hawaiian.
// Sources: https://fal.ai/models/fal-ai/wizper/api and https://github.com/openai/whisper/blob/main/whisper/tokenizer.py
const WHISPER_CODES: &str = "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh";

/// Maps standard Javanese to Whisper's historical spelling and checks the selected endpoint's vocabulary.
pub(super) fn whisper_language(code: &str, provider: Provider) -> Result<&str, RathError> {
    let code = if code == "jv" { "jw" } else { code };
    if WHISPER_CODES
        .split_ascii_whitespace()
        .any(|known| known == code)
        || (provider == Provider::Fal && code == "haw")
    {
        Ok(code)
    } else {
        Err(RathError::unsupported(
            provider,
            "input language for this transcription model",
        ))
    }
}

/// WaveSpeed's Whisper models publish the common Whisper vocabulary with Hawaiian and Cantonese.
pub(super) fn wavespeed_whisper_languages() -> impl Iterator<Item = (&'static str, &'static str)> {
    WHISPER_CODES
        .split_ascii_whitespace()
        .map(|code| (code, code))
        .chain([("jv", "jw"), ("haw", "haw"), ("yue", "yue")])
}

// Scribe v2 lists these three-letter codes. The first column is their ISO 639-1 equivalent.
// https://elevenlabs.io/docs/overview/capabilities/speech-to-text#supported-languages
const SCRIBE_CODES: &[(&str, &str)] = &[
    ("af", "afr"),
    ("am", "amh"),
    ("ar", "ara"),
    ("as", "asm"),
    ("az", "aze"),
    ("be", "bel"),
    ("bg", "bul"),
    ("bn", "ben"),
    ("bs", "bos"),
    ("ca", "cat"),
    ("cs", "ces"),
    ("cy", "cym"),
    ("da", "dan"),
    ("de", "deu"),
    ("el", "ell"),
    ("en", "eng"),
    ("es", "spa"),
    ("et", "est"),
    ("fa", "fas"),
    ("ff", "ful"),
    ("fi", "fin"),
    ("fr", "fra"),
    ("ga", "gle"),
    ("gl", "glg"),
    ("gu", "guj"),
    ("ha", "hau"),
    ("he", "heb"),
    ("hi", "hin"),
    ("hr", "hrv"),
    ("hu", "hun"),
    ("hy", "hye"),
    ("id", "ind"),
    ("ig", "ibo"),
    ("is", "isl"),
    ("it", "ita"),
    ("ja", "jpn"),
    ("jv", "jav"),
    ("ka", "kat"),
    ("kk", "kaz"),
    ("km", "khm"),
    ("kn", "kan"),
    ("ko", "kor"),
    ("ku", "kur"),
    ("ky", "kir"),
    ("lb", "ltz"),
    ("lg", "lug"),
    ("ln", "lin"),
    ("lo", "lao"),
    ("lt", "lit"),
    ("lv", "lav"),
    ("mi", "mri"),
    ("mk", "mkd"),
    ("ml", "mal"),
    ("mn", "mon"),
    ("mr", "mar"),
    ("ms", "msa"),
    ("mt", "mlt"),
    ("my", "mya"),
    ("ne", "nep"),
    ("nl", "nld"),
    ("no", "nor"),
    ("ny", "nya"),
    ("oc", "oci"),
    ("or", "ori"),
    ("pa", "pan"),
    ("pl", "pol"),
    ("ps", "pus"),
    ("pt", "por"),
    ("ro", "ron"),
    ("ru", "rus"),
    ("sd", "snd"),
    ("si", "sin"),
    ("sk", "slk"),
    ("sl", "slv"),
    ("sn", "sna"),
    ("so", "som"),
    ("sr", "srp"),
    ("sv", "swe"),
    ("sw", "swa"),
    ("ta", "tam"),
    ("te", "tel"),
    ("tg", "tgk"),
    ("th", "tha"),
    ("tr", "tur"),
    ("uk", "ukr"),
    ("ur", "urd"),
    ("uz", "uzb"),
    ("vi", "vie"),
    ("wo", "wol"),
    ("xh", "xho"),
    ("zh", "zho"),
    ("zu", "zul"),
];

/// Maps the caller's language to the documented Scribe code, preserving supported three-letter languages.
pub(super) fn scribe_language(code: &str) -> Result<&str, RathError> {
    if matches!(
        code,
        "ast" | "ceb" | "fil" | "kea" | "luo" | "nso" | "umb" | "yue"
    ) {
        return Ok(code);
    }
    SCRIBE_CODES
        .iter()
        .find(|&&(short, long)| code == short || code == long)
        .map(|&(_, long)| long)
        .ok_or_else(|| RathError::unsupported(Provider::Fal, "input language for Scribe v2"))
}
