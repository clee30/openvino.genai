# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from whowhatbench.kokoro_phonemes import (
    ALPHABET_SUBSTITUTIONS,
    apply_alphabet_substitutions,
    is_phoneme_language,
    normalize_language,
    phonemize,
    split_ja_pitch_trace,
)
from whowhatbench.speech_generation_evaluator import KOKORO_SPEAKER_EMB_SHAPE, KokoroModelWrapper, _prompt_language_key
from whowhatbench.tts_similarity import CER_LANGUAGES, TTSSimilarityEvaluator
from whowhatbench.utils import normalize_cjk_text


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "zh"),
        ("ZH", "zh"),
        (" zh ", "zh"),
        ("zh-cn", "zh"),
        ("zh-tw", "zh"),
        ("zh-hans", "zh"),
        ("cmn", "zh"),
        ("z", "zh"),
        ("ja", "ja"),
        ("jp", "ja"),
        ("ja-jp", "ja"),
        ("en-us", "en-us"),
        ("en-gb", "en-gb"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_language(language, expected):
    assert normalize_language(language) == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", True),
        ("zh-cn", True),
        ("zh-tw", True),
        ("ja", True),
        ("jp", True),
        ("en-us", False),
        ("es", False),
        ("", False),
    ],
)
def test_is_phoneme_language(language, expected):
    assert is_phoneme_language(language) is expected


def test_alphabet_substitutions_cover_misaki_ja_gaps():
    # ASCII g -> IPA script g, and the precomposed palatal-hook letters -> base consonant + palatalisation mark.
    assert apply_alphabet_substitutions("gag") == "\u0261a\u0261"
    assert apply_alphabet_substitutions("\u1d84a") == "k\u02b2a"
    assert apply_alphabet_substitutions("\u01aba") == "t\u02b2a"
    # Symbols Kokoro already has are untouched.
    assert apply_alphabet_substitutions("\u0261a\u02b2") == "\u0261a\u02b2"
    for misaki_symbol, kokoro_symbol in ALPHABET_SUBSTITUTIONS.items():
        assert apply_alphabet_substitutions(misaki_symbol) == kokoro_symbol


def test_split_ja_pitch_trace_keeps_the_phoneme_half():
    # misaki returns phonemes followed by a same-length trace, and `j` is a legitimate phoneme as well as a trace char.
    assert split_ja_pitch_trace("ko\u0274n____") == "ko\u0274n"
    assert split_ja_pitch_trace("jjjj") == "jj"


def test_split_ja_pitch_trace_rejects_output_without_a_trace():
    with pytest.raises(ValueError, match="odd length"):
        split_ja_pitch_trace("ko\u0274ni")
    with pytest.raises(ValueError, match="no pitch trace"):
        split_ja_pitch_trace("ko\u0274ni\u02a8iwaAXCVBNML")


def test_phonemize_rejects_a_language_with_a_text_front_end():
    with pytest.raises(ValueError, match="covers zh and ja only"):
        phonemize("hello", "en-us")


def test_phonemize_zh_returns_a_payload_in_the_kokoro_alphabet():
    pytest.importorskip("misaki.zh", reason="needs misaki[zh]")
    phonemes = phonemize("\u4f60\u597d\uff0c\u4e16\u754c\u3002", "zh")
    assert phonemes.strip()
    # The substitutions are applied: Kokoro's alphabet has the IPA script g (U+0261), never an ASCII g. misaki's other
    # symbols for zh (n, i, x, a, u, j, e, \u02a8, \u0268, and the tone arrows) are shared with Kokoro's vocabulary.
    assert "g" not in phonemes


def test_phonemize_ja_maps_the_ascii_g_onto_the_kokoro_symbol():
    pytest.importorskip("misaki.ja", reason="needs misaki[ja]")
    pytest.importorskip("pyopenjtalk", reason="needs pyopenjtalk-plus")
    phonemes = phonemize("\u304c\u3063\u3053\u3046", "ja")
    assert phonemes.strip()
    assert "g" not in phonemes
    assert "\u0261" in phonemes


@pytest.mark.parametrize(
    ("language", "expected_whisper_language"),
    [("zh", "zh"), ("zh-cn", "zh"), ("zh-tw", "zh"), ("ja", "ja"), ("ja-jp", "ja"), ("en-us", "")],
)
def test_content_metric_language_selection(language, expected_whisper_language):
    evaluator = TTSSimilarityEvaluator(whisper_model="base", language=language)
    assert evaluator.whisper_language == expected_whisper_language


@pytest.mark.parametrize("whisper_model", ["base.en", "small.en-q5_1", "ggml-base.en.bin"])
def test_multilingual_whisper_is_required_for_cer_languages(whisper_model):
    for language in CER_LANGUAGES:
        with pytest.raises(ValueError, match="multilingual whisper model"):
            TTSSimilarityEvaluator(whisper_model=whisper_model, language=language)


@pytest.mark.parametrize("whisper_model", ["base", "small", "ggml-base.bin"])
def test_multilingual_whisper_is_accepted_for_cer_languages(whisper_model):
    for language in CER_LANGUAGES:
        evaluator = TTSSimilarityEvaluator(whisper_model=whisper_model, language=language)
        assert evaluator.whisper_language == language


def test_content_error_rate_switches_between_cer_and_wer():
    cjk = TTSSimilarityEvaluator(whisper_model="base", language="zh")
    name, value, norm_tgt, norm_ref = cjk.content_error_rate(
        "\u4f60\u597d\uff0c\u4e16\u754c\u3002", "\u4f60\u597d\uff0c\u4e16\u754c"
    )
    assert (name, value, norm_tgt, norm_ref) == ("CER", 0.0, "\u4f60\u597d\u4e16\u754c", "\u4f60\u597d\u4e16\u754c")
    # A partial mismatch: one missing character is 1/4 CER, while WER over the same pair would count the whole
    # (unsegmented) string as one error. This is what tells CER apart from WER numerically.
    name, value, _, _ = cjk.content_error_rate("\u4f60\u597d\u4e16", "\u4f60\u597d\u4e16\u754c")
    assert (name, value) == ("CER", 0.25)

    latin = TTSSimilarityEvaluator(whisper_model="base.en", language="en-us")
    name, value, norm_tgt, _ = latin.content_error_rate("Hello, world.", "Hello world")
    assert (name, value, norm_tgt) == ("WER", 0.0, "hello world")


def test_transcribe_forwards_the_language_only_for_cer_languages():
    class _Segment:
        def __init__(self, text):
            self.text = text

    class _Whisper:
        def __init__(self):
            self.calls = []

        def transcribe(self, audio, **kwargs):
            self.calls.append(kwargs)
            return [_Segment(" \u4f60\u597d ")]

    audio = np.zeros(16000, dtype=np.float32)
    for language, expected_kwargs in (("zh", {"language": "zh"}), ("ja", {"language": "ja"}), ("en-us", {})):
        evaluator = TTSSimilarityEvaluator(whisper_model="base", language=language)
        evaluator._whisper = _Whisper()
        assert evaluator.transcribe(audio, 16000) == "\u4f60\u597d"
        assert evaluator._whisper.calls == [expected_kwargs]


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "zh"),
        ("zh-tw", "zh"),
        ("ja", "ja"),
        ("ja-jp", "ja"),
        ("en-us", "en"),
        ("es", "en"),
        ("", "en"),
        ("Chinese", "en"),  # Qwen3 passes a language name, not a Kokoro tag
    ],
)
def test_prompt_language_key(language, expected):
    prompt_data = {"en": {}, "zh": {}, "ja": {}}
    assert _prompt_language_key(language, prompt_data) == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "z"),
        ("zh-cn", "z"),
        ("zh-tw", "z"),
        ("zh-Hant", "z"),
        ("cmn", "z"),
        ("z", "z"),
        ("ja", "j"),
        ("ja-jp", "j"),
        ("jp", "j"),
        ("j", "j"),
        ("en-us", "a"),
        ("en-gb", "b"),
        ("pt-br", "p"),
        ("", "a"),
    ],
)
def test_kokoro_lang_code_normalization(language, expected):
    # The HF/Optimum reference wrapper must accept the same tags the GenAI phoneme path accepts.
    assert KokoroModelWrapper._normalize_kokoro_lang_code(language) == expected


def test_kokoro_lang_code_normalization_rejects_an_unsupported_language():
    with pytest.raises(ValueError, match="Unsupported Kokoro language"):
        KokoroModelWrapper._normalize_kokoro_lang_code("ko")


def test_normalize_cjk_text_drops_punctuation_and_spacing():
    assert (
        normalize_cjk_text("\u4f60\u597d\uff0c\u4e16\u754c\u3002 \u5929\u6c14\u6674\u6717\uff01")
        == "\u4f60\u597d\u4e16\u754c\u5929\u6c14\u6674\u6717"
    )
    # NFKC folds full-width digits and half-width katakana onto their normal forms, so they are not substitutions.
    assert normalize_cjk_text("\uff11\uff12\uff13") == "123"
    assert normalize_cjk_text("\uff76\uff9e") == normalize_cjk_text("\u30ac")
    # Japanese long-vowel and iteration marks are letters (Lm), not punctuation, so they survive.
    assert normalize_cjk_text("\u30e9\u30fc\u3081\u3093\u3001\u6642\u3005") == "\u30e9\u30fc\u3081\u3093\u6642\u3005"


class _FakeKokoroPipeline:
    def __init__(self, model_dir=None):
        if model_dir is not None:
            self.model_dir = model_dir
        self.calls = []

    def get_speaker_embedding_shape(self):
        return KOKORO_SPEAKER_EMB_SHAPE

    def generate(self, prompt, speaker_embedding=None, **generation_properties):
        self.calls.append((prompt, speaker_embedding, generation_properties))
        speech = type("_Speech", (), {"data": np.zeros(4, dtype=np.float32)})()
        return type("_Result", (), {"speeches": [speech]})()


def _write_voice_pack(model_dir, voice="x"):
    voices = model_dir / "voices"
    voices.mkdir(parents=True, exist_ok=True)
    np.zeros(int(np.prod(KOKORO_SPEAKER_EMB_SHAPE)), dtype=np.float32).tofile(voices / f"{voice}.bin")


@pytest.mark.parametrize(
    ("language", "expected_language", "expect_phonemes"),
    [
        ("zh", "zh", True),
        ("zh-cn", "zh", True),
        ("ja", "ja", True),
        ("en-us", "en-us", False),
        ("es", "es", False),
    ],
)
def test_genai_gen_speech_sends_phonemes_only_for_zh_and_ja(
    tmp_path, monkeypatch, language, expected_language, expect_phonemes
):
    from whowhatbench import wwb

    _write_voice_pack(tmp_path)
    pipeline = _FakeKokoroPipeline(tmp_path)
    monkeypatch.setattr(wwb, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    # No speaker_embedding: the real voice-pack branch has to load voices/x.bin and hand the pipeline a
    # KOKORO_SPEAKER_EMB_SHAPE tensor.
    wwb.genai_gen_speech(pipeline, "\u4f60\u597d", language=language, voice="x")

    prompt, speaker_embedding, properties = pipeline.calls[-1]
    assert tuple(speaker_embedding.shape) == KOKORO_SPEAKER_EMB_SHAPE
    assert properties["language"] == expected_language
    if expect_phonemes:
        assert properties["input_type"] == "phonemes"
        assert prompt == f"<{expected_language}>:\u4f60\u597d"
    else:
        assert "input_type" not in properties
        assert prompt == "\u4f60\u597d"


def test_genai_gen_speech_leaves_a_model_without_voice_packs_alone(tmp_path, monkeypatch):
    from whowhatbench import wwb

    pipeline = _FakeKokoroPipeline()
    monkeypatch.setattr(wwb, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    # No voices/ directory: this is not a Kokoro voice-pack model, so the phoneme path must not engage.
    wwb.genai_gen_speech(pipeline, "\u4f60\u597d", language="zh")

    prompt, _, properties = pipeline.calls[-1]
    assert "input_type" not in properties
    assert prompt == "\u4f60\u597d"
