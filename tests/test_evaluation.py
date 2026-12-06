"""Tests for the four-dimensional singing evaluation and report generation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from ddsp_auto_trainer import cli, evaluation
from ddsp_auto_trainer.config import DEFAULT_DIMENSION_WEIGHTS, DEFAULT_METRIC_WEIGHTS, EvaluationSection


def _audio(freq: float, seconds: float = 2.0, sr: int = 44100, noise: float = 0.0) -> np.ndarray:
    time = np.arange(int(sr * seconds), dtype=np.float64) / sr
    wave = 0.22 * np.sin(2 * np.pi * freq * time)
    if noise:
        wave += noise * np.random.default_rng(7).standard_normal(time.size)
    return np.clip(wave, -1.0, 1.0)


def _write(path: Path, audio: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr, subtype="PCM_16")
    return path


class FakeEmbedder:
    """Deterministic timbre proxy (normalised waveform statistics)."""

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        data = np.asarray(audio, dtype=np.float64).reshape(-1)
        vector = np.array(
            [
                float(np.mean(np.abs(data))),
                float(np.std(data)),
                float(np.mean(np.abs(np.diff(data)))) if data.size > 1 else 0.0,
            ]
        )
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


def test_pitch_metrics_counts_dropouts_as_errors() -> None:
    reference = np.full(100, 440.0)
    prediction = reference.copy()
    perfect = evaluation.pitch_metrics(reference, prediction, high_note_hz=440.0, min_high_note_frames=5)
    assert perfect["f0_rmse_cents"] == pytest.approx(0.0, abs=1e-6)
    assert perfect["pitch_acc_25c"] == 1.0
    assert perfect["vuv_f1"] == 1.0
    assert perfect["high_note_status"] == "ok"

    prediction[10:30] = 0.0
    dropout = evaluation.pitch_metrics(reference, prediction, high_note_hz=440.0, min_high_note_frames=5)
    assert dropout["dropout_rate"] == pytest.approx(0.2)
    assert dropout["pitch_acc_25c"] == pytest.approx(0.8)
    assert dropout["pitch_acc_50c"] == pytest.approx(0.8)
    assert dropout["f0_rmse_cents"] > 0
    assert dropout["vuv_f1"] < 1.0


def test_pitch_metrics_detects_octave_jumps_and_high_note_na() -> None:
    reference = np.full(80, 220.0)
    prediction = reference * 2.0
    metrics = evaluation.pitch_metrics(reference, prediction, high_note_hz=500.0, min_high_note_frames=100)
    assert metrics["octave_error_rate"] == 1.0
    assert metrics["f0_rmse_cents"] == pytest.approx(1200.0, abs=1e-6)
    assert metrics["high_note_status"] == "insufficient_high_frames"
    assert metrics["high_f0_rmse_cents"] is None
    assert metrics["high_voicing_retention"] is None


def test_high_note_is_strictly_na_below_min_frames() -> None:
    reference = np.full(40, 300.0)
    prediction = reference * (2 ** (10 / 1200))
    metrics = evaluation.pitch_metrics(reference, prediction, high_note_hz=440.0, min_high_note_frames=10)
    assert metrics["high_note_status"] == "insufficient_high_frames"
    assert metrics["effective_high_note_hz"] is None
    assert metrics["high_note_frames"] == 0
    assert metrics["high_voicing_retention"] is None


def test_short_prediction_tail_counts_as_dropouts() -> None:
    reference = np.full(100, 440.0)
    prediction = np.full(50, 440.0)
    metrics = evaluation.pitch_metrics(reference, prediction, high_note_hz=440.0, min_high_note_frames=10)
    assert metrics["ref_total_frames"] == 100
    assert metrics["dropout_rate"] == pytest.approx(0.5)
    assert metrics["pitch_acc_50c"] == pytest.approx(0.5, abs=1e-9)


def test_metric_scores_and_na_handling() -> None:
    assert evaluation.metric_score("pitch_acc_50c", 1.0) == 1.0
    assert evaluation.metric_score("pitch_acc_50c", 0.0) == 0.0
    assert evaluation.metric_score("f0_rmse_cents", 600.0) == 0.0
    assert evaluation.metric_score("true_peak_dbtp", -2.0) == 1.0
    assert evaluation.metric_score("true_peak_dbtp", 6.0) == 0.0
    assert evaluation.metric_score("lufs", -18.0) == 1.0
    assert evaluation.metric_score("silence_leakage_db", -60.0) == 1.0
    assert evaluation.metric_score("f0_rmse_cents", None) is None

    aggregate = {
        "f0_rmse_cents": 10.0,
        "f0_mae_cents": 8.0,
        "pitch_acc_25c": 0.95,
        "pitch_acc_50c": 1.0,
        "vuv_f1": 0.99,
        "octave_error_rate": 0.0,
        "timbre_cosine_similarity": None,
    }
    scores = evaluation.score_dimensions(
        aggregate,
        dimension_weights=DEFAULT_DIMENSION_WEIGHTS,
        metric_weights=DEFAULT_METRIC_WEIGHTS,
    )
    assert scores["timbre"]["score"] is None
    assert scores["pitch"]["score"] is not None
    assert 0.0 <= scores["pitch"]["score"] <= 1.0
    assert scores["overall"]["score"] is not None


def test_validate_weights_fails_closed() -> None:
    good_dimensions = dict(DEFAULT_DIMENSION_WEIGHTS)
    good_metrics = {key: dict(value) for key, value in DEFAULT_METRIC_WEIGHTS.items()}
    evaluation.validate_weights(good_dimensions, good_metrics)
    with pytest.raises(evaluation.EvaluationError):
        evaluation.validate_weights({**good_dimensions, "timbre": 0.9}, good_metrics)
    bad_metrics = {key: dict(value) for key, value in good_metrics.items()}
    bad_metrics["pitch"].pop("vuv_f1")
    with pytest.raises(evaluation.EvaluationError):
        evaluation.validate_weights(good_dimensions, bad_metrics)


def test_naturalness_clipping_and_silence_leakage() -> None:
    reference = _audio(440.0, seconds=2.5)
    prediction = reference * 0.5
    prediction[::100] = 1.0
    reference_f0 = evaluation.extract_f0(reference, 44100, f0_min=65, f0_max=1100)
    hnr = evaluation.extract_hnr(prediction, 44100, f0_min=65)
    metrics = evaluation.naturalness_metrics(reference, prediction, 44100, reference_f0, hnr)
    assert 0.0 < metrics["pre_clip_ratio"] < 0.1
    assert metrics["post_clip_ratio"] is None  # filled after preview normalization
    assert metrics["hnr_db"] is not None
    assert metrics["spectral_convergence"] is not None
    assert metrics["lufs"] is not None
    assert metrics["true_peak_dbtp"] is not None


def test_discover_checkpoint_audio(tmp_path: Path) -> None:
    for step in (1200, 200, 0):
        (tmp_path / f"step_{step}").mkdir()
    (tmp_path / "not-a-checkpoint").mkdir()
    found = evaluation.discover_checkpoint_audio(tmp_path)
    assert [item.step for item in found] == [200, 1200]


def test_evaluation_songs_matches_target_speech_from_validation_language(tmp_path: Path) -> None:
    val = {"ja": "val/ja_reference.wav", "zh": "val/zh_reference.wav", "en": "val/en_reference.wav"}
    songs = {
        "ja": "test_singing/ja_song.wav",
        "zh": "test_singing/zh_song.wav",
        "en": "test_singing/en_song.wav",
    }
    for relative in (*val.values(), *songs.values()):
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        path.touch()
    manifest = {
        "test_singing": [{"path": path, "source": f"{lang}/song.wav"} for lang, path in songs.items()],
        "files": [
            {"path": "train/ignore.wav", "source": "en/train.wav", "split": "train"},
            *(
                {"path": path, "source": f"{lang}/reference.wav", "split": "val"}
                for lang, path in val.items()
            ),
        ],
    }
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    context = SimpleNamespace(paths=SimpleNamespace(dataset_dir=tmp_path))
    sources, target_paths, by_song = cli._evaluation_songs(context)
    assert sources == {f"{lang}_song": tmp_path / path for lang, path in songs.items()}
    assert set(target_paths) == {tmp_path / path for path in val.values()}
    assert by_song == {f"{lang}_song": tmp_path / path for lang, path in val.items()}


def test_evaluation_end_to_end_reports(tmp_path: Path) -> None:
    sr = 44100
    reference_dir = tmp_path / "test_singing"
    target_dir = tmp_path / "target_refs"
    songs = {
        "song_high": _audio(523.25, seconds=2.5),
        "song_low": _audio(329.63, seconds=2.5),
    }
    references = {name: _write(reference_dir / f"{name}.wav", audio, sr) for name, audio in songs.items()}
    target_paths = [
        _write(target_dir / f"target_{index}.wav", _audio(392.0 + index * 10, seconds=2.0), sr)
        for index in range(2)
    ]
    checkpoints = [evaluation.CheckpointAudio("step_0", 0, tmp_path / "legacy")]
    for step in (200, 1200):
        directory = tmp_path / f"step_{step}"
        for name, audio in songs.items():
            prediction = audio.copy()
            if step == 1200:
                prediction = prediction + 0.03 * np.random.default_rng(step).standard_normal(audio.size)
            _write(directory / f"{name}.wav", prediction, sr)
        checkpoints.append(evaluation.CheckpointAudio(f"step_{step}", step, directory))

    output = tmp_path / "report"
    config = EvaluationSection().model_dump(mode="json")
    report = evaluation.evaluate_checkpoints(
        project="unit",
        checkpoints=checkpoints,
        reference_songs=references,
        target_reference_paths=target_paths,
        output_dir=output,
        evaluation=config,
        sample_rate=sr,
        f0_min=65.0,
        f0_max=1100.0,
        embedder=FakeEmbedder(),
        target_references_by_song={"song_high": target_paths[1]},
    )
    assert report["loss_used_for_ranking"] is False
    assert len(report["ranking"]) == 2
    assert {entry["step"] for entry in report["ranking"]} == {200, 1200}
    assert "step_0" not in report["checkpoints"]
    assert report["checkpoints"]["step_1200"]["scores"]["overall"]["score"] is not None
    assert report["target_references"] == 2

    for name in (
        "metrics.json",
        "metrics.csv",
        "checkpoint_comparison.md",
        "comparison.html",
        "human_eval_rubric.csv",
    ):
        assert (output / name).is_file()
    markdown = (output / "checkpoint_comparison.md").read_text(encoding="utf-8")
    assert "step_0" not in markdown
    assert "Training loss is **not** used" in markdown
    page = (output / "comparison.html").read_text(encoding="utf-8")
    assert "Reveal checkpoints" in page
    assert 'class="tag checkpoint-name"' in page
    assert ".scores { display: none; }" in page
    assert "body.revealed .scores { display: block; }" in page
    assert 'class="scores"' in page
    assert page.count('class="candidates"') == len(songs)
    assert page.count('class="take reference"') == len(songs)
    assert page.count('class="take target"') == len(songs)
    assert page.count('class="take candidate"') == len(songs) * 2
    assert "step_0" not in page
    assert 'aria-label="Target voice (speech)" src="preview/target/1.wav"' in page
    assert 'aria-label="Target voice (speech)" src="preview/target/2.wav"' in page
    for index, target in enumerate(reversed(target_paths), start=1):
        speech, rate = sf.read(output / "preview" / "target" / f"{index}.wav")
        original, _ = sf.read(target)
        assert rate == sr
        assert np.corrcoef(speech, original)[0, 1] > 0.999
    assert page.count('aria-label="Cross out take A"') == len(songs)
    assert page.count('aria-label="Cross out take B"') == len(songs)
    assert ".take.crossed-out .tag { text-decoration: line-through; }" in page
    preview_metrics = report["previews"]
    assert preview_metrics
    for info in preview_metrics.values():
        assert info["preview_lufs"] is not None
        assert info["preview_true_peak_dbtp"] is not None
    assert "LUFS" in page and "dBTP" in page
    assert (output / "preview" / "reference" / "song_high.wav").is_file()
    blind_previews = sorted((output / "preview" / "blind" / "song_high").glob("*.wav"))
    assert len(blind_previews) == 2
    assert all("step_" not in path.name for path in blind_previews)
    assert (output / "blind_key.json").is_file()

    with (output / "human_eval_rubric.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(songs) * 2 * 5
    assert "checkpoint" not in rows[0]
    assert all("step_" not in row["blind_take"] for row in rows)
    assert {row["dimension"] for row in rows} == {
        "timbre_similarity",
        "pitch_accuracy",
        "high_note_stability",
        "naturalness",
        "overall",
    }
    metrics_json = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["weights"]["dimensions"] == DEFAULT_DIMENSION_WEIGHTS
    assert metrics_json["schema_version"] == 1


def test_evaluation_without_target_references(tmp_path: Path) -> None:
    sr = 44100
    reference = _write(tmp_path / "ref" / "song.wav", _audio(440.0, seconds=2.0), sr)
    directory = tmp_path / "step_100"
    _write(directory / "song.wav", _audio(440.0, seconds=2.0), sr)
    report = evaluation.evaluate_checkpoints(
        project="unit",
        checkpoints=[evaluation.CheckpointAudio("step_100", 100, directory)],
        reference_songs={"song": reference},
        target_reference_paths=[],
        output_dir=tmp_path / "report",
        evaluation=EvaluationSection().model_dump(mode="json"),
        sample_rate=sr,
        f0_min=65.0,
        f0_max=1100.0,
        embedder=FakeEmbedder(),
    )
    assert all("step_0" not in note for note in report["notes"])
    assert 'class="take target"' not in (tmp_path / "report" / "comparison.html").read_text(encoding="utf-8")
    assert report["checkpoints"]["step_100"]["scores"]["timbre"]["score"] is None


def test_evaluation_config_weights_are_frozen_and_validated() -> None:
    section = EvaluationSection()
    assert section.dimension_weights == DEFAULT_DIMENSION_WEIGHTS
    assert section.metric_weights == DEFAULT_METRIC_WEIGHTS
    with pytest.raises(ValidationError):
        EvaluationSection(dimension_weights={**DEFAULT_DIMENSION_WEIGHTS, "timbre": 0.6})
    bad = {key: dict(value) for key, value in DEFAULT_METRIC_WEIGHTS.items()}
    bad["pitch"].pop("vuv_f1")
    with pytest.raises(ValidationError):
        EvaluationSection(metric_weights=bad)


def test_preview_uses_raw_synthesis_sidecar_pre_clip_and_measures_written_post_clip(
    tmp_path: Path,
) -> None:
    source = _write(tmp_path / "prediction.wav", 0.5 * _audio(440.0, seconds=1.0))
    destination = tmp_path / "preview" / "prediction.wav"
    info = evaluation._write_preview(
        source,
        destination,
        sample_rate=44100,
        target_lufs=-18.0,
        peak_dbfs=-1.0,
        pre_clip_ratio=0.125,
    )
    assert info["source_pre_clip_ratio"] == pytest.approx(0.125)
    assert info["pre_clip_source"] == "raw_synthesis_sidecar"
    written, _ = sf.read(destination)
    expected_post = float(np.mean(np.abs(written) >= evaluation.CLIP_LEVEL))
    assert info["preview_clip_ratio"] == pytest.approx(expected_post)


def test_preview_without_sidecar_measures_pre_clip_on_written_audio(tmp_path: Path) -> None:
    source = _write(tmp_path / "prediction.wav", _audio(440.0, seconds=0.5))
    info = evaluation._write_preview(
        source,
        tmp_path / "preview" / "prediction.wav",
        sample_rate=44100,
        target_lufs=-18.0,
        peak_dbfs=-1.0,
    )
    assert info["pre_clip_source"] == "written_audio"
    assert info["source_pre_clip_ratio"] is not None
