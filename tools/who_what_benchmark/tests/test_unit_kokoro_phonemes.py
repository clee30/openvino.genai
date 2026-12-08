# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import openvino as ov
import pandas as pd
import pytest

from whowhatbench import tts_similarity
from whowhatbench.kokoro_phonemes import (
    ALPHABET_SUBSTITUTIONS,
    apply_alphabet_substitutions,
    is_phoneme_language,
    normalize_language,
    phonemize,
    split_ja_pitch_trace,
)
from whowhatbench.speech_generation_evaluator import (
    CONTENT_SCORE_COL,
    KOKORO_SPEAKER_EMB_SHAPE,
    KokoroModelWrapper,
    SpeechGenerationEvaluator,
    _prompt_language_key,
)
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


def test_transcribe_always_forwards_the_speech_language_of_each_row():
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
    # pywhispercpp stores per-call kwargs on `self._params`, so even a non-CER row must pass "" to clear a
    # previous row's language instead of omitting the kwarg.
    for language, expected_kwargs in (
        ("zh", {"language": "zh"}),
        ("ja", {"language": "ja"}),
        ("en-us", {"language": ""}),
    ):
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


def _write_model_config(model_dir, config: dict):
    """Write the model metadata a Kokoro export ships (mirrors what C++ resolve_backend reads)."""
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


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

    _write_model_config(tmp_path, {"model_type": "kokoro"})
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

    # No model_dir and no config metadata: nothing marks this model as Kokoro, so the phoneme path must not engage.
    wwb.genai_gen_speech(pipeline, "\u4f60\u597d", language="zh")

    prompt, _, properties = pipeline.calls[-1]
    assert "input_type" not in properties
    assert prompt == "\u4f60\u597d"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "kokoro"}, True),
        ({"export_model_type": "kokoro"}, True),
        ({"architectures": ["KokoroForTextToSpeech"]}, True),
        ({"vocab": {"a": 0}}, True),
        ({"model_type": "speecht5"}, False),
        ({"architectures": ["SpeechT5ForTextToSpeech"]}, False),
    ],
)
def test_is_kokoro_genai_model_reads_config_json(tmp_path, config, expected):
    from whowhatbench import wwb

    if expected and config.get("vocab") is not None:
        # The C++ backend needs both markers: a Kokoro-style vocab and the exported model graph.
        (tmp_path / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    _write_model_config(tmp_path, config)

    model = type("_Model", (), {"model_dir": str(tmp_path)})()
    assert wwb._is_kokoro_genai_model(model) is expected


def test_is_kokoro_genai_model_reads_a_config_object(tmp_path):
    from whowhatbench import wwb

    class _Config:
        model_type = "kokoro"

    assert wwb._is_kokoro_genai_model(type("_Model", (), {"config": _Config()})())
    assert wwb._is_kokoro_genai_model(type("_Model", (), {"config": {"export_model_type": "Kokoro"}})())
    # A voice pack on its own is not Kokoro evidence, and neither is a missing config.
    _write_voice_pack(tmp_path)
    assert wwb._is_kokoro_genai_model(_FakeKokoroPipeline(tmp_path)) is False


def test_is_kokoro_genai_model_is_false_without_any_metadata():
    from whowhatbench import wwb

    assert wwb._is_kokoro_genai_model(_FakeKokoroPipeline()) is False


@pytest.mark.parametrize(
    ("language", "expected_language"),
    [("zh", "zh"), ("ja", "ja"), ("zh-tw", "zh"), ("ja-jp", "ja")],
)
def test_genai_gen_speech_phonemizes_a_kokoro_export_without_voice_packs(
    tmp_path, monkeypatch, language, expected_language
):
    from whowhatbench import wwb

    _write_model_config(tmp_path, {"model_type": "kokoro"})
    pipeline = _FakeKokoroPipeline(tmp_path)
    monkeypatch.setattr(wwb, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    # No voices/ directory and an explicit speaker embedding: the phoneme path has to come from the model
    # metadata alone, and the embedding must be forwarded as-is (no voice-pack lookup).
    wwb.genai_gen_speech(
        pipeline,
        "\u4f60\u597d",
        speaker_embedding=np.zeros(KOKORO_SPEAKER_EMB_SHAPE, dtype=np.float32),
        language=language,
    )

    prompt, speaker_embedding, properties = pipeline.calls[-1]
    assert isinstance(speaker_embedding, ov.Tensor)
    assert properties["language"] == expected_language
    assert properties["input_type"] == "phonemes"
    assert prompt == f"<{expected_language}>:\u4f60\u597d"


@pytest.mark.parametrize(
    "config",
    [None, {"model_type": "speecht5"}, {"architectures": ["SpeechT5ForTextToSpeech"]}],
)
def test_genai_gen_speech_skips_phonemes_for_a_non_kokoro_model(tmp_path, monkeypatch, config):
    from whowhatbench import wwb

    if config is not None:
        _write_model_config(tmp_path, config)
    # A voices/ directory is deliberately present: voice packs must not be what turns the phoneme path on.
    _write_voice_pack(tmp_path)
    pipeline = _FakeKokoroPipeline(tmp_path)
    monkeypatch.setattr(wwb, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    wwb.genai_gen_speech(pipeline, "\u4f60\u597d", language="zh", voice="x")

    prompt, speaker_embedding, properties = pipeline.calls[-1]
    assert "input_type" not in properties
    assert prompt == "\u4f60\u597d"
    assert properties["language"] == "zh"
    # The voice-pack branch is unaffected by the Kokoro gate and still resolves voices/x.bin.
    assert speaker_embedding is not None


class _FakeWhisper:
    """Records the per-call whisper kwargs and replays scripted transcripts (target first, then reference)."""

    def __init__(self, transcripts: list[str]):
        self.calls: list[dict] = []
        self._transcripts = list(transcripts)

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return [type("_Segment", (), {"text": self._transcripts.pop(0)})()]


class _StatefulWhisper:
    """Mimics pywhispercpp `Model._set_params`: a passed `language` is kept on the model for later calls, and a call
    that omits the kwarg keeps whatever the previous call left behind."""

    def __init__(self, transcripts: list[str]):
        self.calls: list[dict] = []
        self.effective: list[str | None] = []
        self._language = None
        self._transcripts = list(transcripts)

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if "language" in kwargs:
            self._language = kwargs["language"]
        self.effective.append(self._language)
        return [type("_Segment", (), {"text": self._transcripts.pop(0)})()]


def _write_evaluator_csv(path, rows: list[dict]) -> str:
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _stub_tts_audio(monkeypatch):
    """Keep evaluate() cheap: identical synthetic audio on both sides, and a fixed speaker score."""
    monkeypatch.setattr(tts_similarity, "load_audio_mono", lambda path: (np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(
        tts_similarity.TTSSimilarityEvaluator,
        "compute_speaker_similarity",
        lambda self, target, reference, sr: 1.0,
    )


def _score_two_rows(
    tmp_path, monkeypatch, gt_rows, pred_rows, whisper_model, speech_language, transcripts, whisper_cls=_FakeWhisper
):
    evaluator = SpeechGenerationEvaluator(
        base_model=None,
        gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows),
        whisper_model=whisper_model,
        speech_language=speech_language,
    )
    evaluator._evaluator._whisper = whisper_cls(transcripts)
    per_prompt, _ = evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    return evaluator, per_prompt


def test_score_uses_the_speech_language_of_each_row(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    gt_rows = [
        {"prompts": "hello world", "audio": "ref0.wav", "speech_language": "en-us"},
        {"prompts": "\u4f60\u597d", "audio": "ref1.wav", "speech_language": "zh"},
    ]
    pred_rows = [
        {"prompts": "hello world", "audio": "tgt0.wav", "speech_language": "en-us"},
        {"prompts": "\u4f60\u597d", "audio": "tgt1.wav", "speech_language": "zh"},
    ]
    # Transcripts differ by one word in row 0 (WER 0.5 -> content 0.0) and by one character in row 1 (CER 0.25 ->
    # content ~0.29). Scoring row 1 with WER would give 0.0, so the two rows cannot be confused.
    transcripts = ["hello world foo", "hello world", "\u4f60\u597d\u4e16", "\u4f60\u597d\u4e16\u754c"]

    evaluator, per_prompt = _score_two_rows(tmp_path, monkeypatch, gt_rows, pred_rows, "base", "", transcripts)

    assert evaluator._evaluator._whisper.calls == [
        {"language": ""},
        {"language": ""},
        {"language": "zh"},
        {"language": "zh"},
    ]
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == 0.0
    assert per_prompt[CONTENT_SCORE_COL].iloc[1] == pytest.approx(1 - 0.25 / 0.35, abs=1e-6)


def test_a_cer_row_does_not_leave_its_whisper_language_for_later_rows(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    # pywhispercpp keeps `self._params` between transcribe() calls, so pinning language="zh" for row 0 used to leave
    # whisper decoding Chinese for row 1 as well. Every call must carry its own row language ("" for non-CER rows,
    # which is pywhispercpp's auto-detect default), so scoring must not depend on row order.
    gt_rows = [
        {"prompts": "\u4f60\u597d", "audio": "ref0.wav", "speech_language": "zh"},
        {"prompts": "hello world", "audio": "ref1.wav", "speech_language": "en-us"},
    ]
    pred_rows = [
        {"prompts": "\u4f60\u597d", "audio": "tgt0.wav", "speech_language": "zh"},
        {"prompts": "hello world", "audio": "tgt1.wav", "speech_language": "en-us"},
    ]
    # Row 0 matches on both sides (CER 0 -> content 1.0); row 1 has one extra word on the target (WER 0.5 -> 0.0).
    transcripts = ["\u4f60\u597d", "\u4f60\u597d", "hello world foo", "hello world"]

    evaluator, per_prompt = _score_two_rows(
        tmp_path, monkeypatch, gt_rows, pred_rows, "base", "", transcripts, whisper_cls=_StatefulWhisper
    )

    # The en-us row resets the language instead of inheriting "zh" from the row before it.
    assert evaluator._evaluator._whisper.effective == ["zh", "zh", "", ""]
    assert evaluator._evaluator._whisper.calls == [
        {"language": "zh"},
        {"language": "zh"},
        {"language": ""},
        {"language": ""},
    ]
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == 1.0
    assert per_prompt[CONTENT_SCORE_COL].iloc[1] == 0.0


def test_generate_data_saves_the_effective_speech_language(tmp_path):
    evaluator = SpeechGenerationEvaluator(
        base_model=None,
        gt_data=_write_evaluator_csv(tmp_path / "gt.csv", [{"prompts": "p0", "audio": "ref0.wav"}]),
        test_data={"prompts": ["p0", "p1"], "speech_language": ["en-us", ""]},
        whisper_model="base",
        speech_language="zh",
    )
    languages = []

    def _gen(model, prompt, **kwargs):
        languages.append(kwargs["language"])
        return np.zeros(1600, dtype=np.float32), 16000, ""

    data = evaluator._generate_data(object(), gen_speech_fn=_gen, audio_dir=str(tmp_path / "reference"))

    assert languages == ["en-us", "zh"]
    assert list(data["speech_language"]) == ["en-us", "zh"]


def test_score_raises_when_a_row_language_needs_a_multilingual_whisper(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    gt_rows = [{"prompts": "\u4f60\u597d", "audio": "ref0.wav", "speech_language": "zh"}]
    pred_rows = [{"prompts": "\u4f60\u597d", "audio": "tgt0.wav", "speech_language": "zh"}]

    # The evaluator was built with no language, so its constructor cannot catch this: base.en cannot transcribe the
    # zh row, and failing with a clear message beats silently scoring an empty transcript.
    with pytest.raises(ValueError, match="multilingual whisper model"):
        _score_two_rows(tmp_path, monkeypatch, gt_rows, pred_rows, "base.en", "", ["\u4f60\u597d", "\u4f60\u597d"])


def test_score_falls_back_to_the_evaluator_language_for_csvs_without_one(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    # Saved CSVs predating the speech_language column keep working through the evaluator-level language.
    gt_rows = [{"prompts": "\u4f60\u597d", "audio": "ref0.wav"}]
    pred_rows = [{"prompts": "\u4f60\u597d", "audio": "tgt0.wav"}]
    transcripts = ["\u4f60\u597d\u4e16", "\u4f60\u597d\u4e16\u754c"]

    evaluator, per_prompt = _score_two_rows(tmp_path, monkeypatch, gt_rows, pred_rows, "base", "zh", transcripts)

    assert evaluator._evaluator._whisper.calls == [{"language": "zh"}, {"language": "zh"}]
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == pytest.approx(1 - 0.25 / 0.35, abs=1e-6)


def test_evaluate_tts_similarity_positional_call_stays_verbose(monkeypatch):
    calls = {}

    def _fake_evaluate(self, target_path, reference_path, verbose=False, language=None):
        calls["paths"] = (target_path, reference_path)
        calls["verbose"] = verbose
        calls["evaluator_language"] = self.language
        return tts_similarity.Scores(speaker=1.0, content=1.0, duration=1.0, acoustic=1.0, overall=1.0)

    monkeypatch.setattr(tts_similarity.TTSSimilarityEvaluator, "evaluate", _fake_evaluate)

    scores = tts_similarity.evaluate_tts_similarity("t.wav", "r.wav", "base", None, True)

    assert calls["paths"] == ("t.wav", "r.wav")
    assert calls["verbose"] is True
    assert calls["evaluator_language"] == ""
    assert scores.overall == 1.0
