"""End-to-end verification of upgraded Transcription + Natural Context-Aware Khmer Translation."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

import studio.config  # init CUDA DLLs
from studio.models import SpeakerProfile
from studio.project_manager import load_settings
from studio.transcription_engine import _is_hallucination_or_garbage, transcribe_audio
from studio.translation_engine import _naturalize_translation, translate_segments


def main():
    settings = load_settings()

    # 1. Unit checks on hallucination filter & Khmer naturalizer
    print("=== 1. UNIT CHECKS: HALLUCINATION GUARD & KHMER NATURALIZER ===")
    assert _is_hallucination_or_garbage("嘟嘟嘟嘟嘟嘟嘟嘟嘟嘟嘟嘟", 12.0)
    assert _is_hallucination_or_garbage("wsdfghjkl", 5.0)
    assert _is_hallucination_or_garbage("Ha, ha, ha, ha, ha, ha!", 2.0)
    assert _is_hallucination_or_garbage("We're going to play a fun game, and we're going to play a fun game.", 2.0)
    assert not _is_hallucination_or_garbage("妈妈,这是你做过最好吃的年夜饭", 3.5)
    assert not _is_hallucination_or_garbage("Screw it, I'm out", 1.2)

    # Gender particle check
    f_line = _naturalize_translation("បាទ អរគុណណាស់។", "谢谢你", "km", "movie_dubbing", speaker_gender="female")
    m_line = _naturalize_translation("ចាស អរគុណណាស់។", "谢谢你", "km", "movie_dubbing", speaker_gender="male")
    assert "ចាស" in f_line and "បាទ" not in f_line, f"Female gender mismatch: {f_line}"
    assert "បាទ" in m_line and "ចាស" not in m_line, f"Male gender mismatch: {m_line}"
    print(f"  [OK] Hallucination filter & female/male particles ({f_line} | {m_line})")

    # 2. Real video test A: Fresh Off The Boat (82.3s bilingual Mandarin + English)
    fotb_wav = Path(r"d:\Tools\ZACK_AI_VIDEO_STUDIO\studio_data\projects\Only_In_Mandarin_-_Fresh_Off_The_Boat_-_ABC_(1080p,_h264)_6eb0a9\audio\original_16k.wav")
    assert fotb_wav.exists(), f"Missing {fotb_wav}"

    t0 = time.time()
    segs_fotb, lang_fotb, dev_fotb = transcribe_audio(
        fotb_wav, source_language="auto", model_id="large-v3-turbo", settings=settings, mode="balanced"
    )
    dt_tr = time.time() - t0
    colors = {c: sum(1 for s in segs_fotb if s.confidence_color == c) for c in ("green", "yellow", "red")}
    print(f"\n=== 2. REAL TRANSCRIPTION: Fresh Off The Boat ({len(segs_fotb)} segs, lang={lang_fotb}, dev={dev_fotb}, {dt_tr:.2f}s) ===")
    print(f"  Confidence breakdown: {colors}")
    for s in segs_fotb[:12]:
        print(f"    #{s.id:02d} [{s.start:5.2f}-{s.end:5.2f}] c={s.confidence:.2f}/{s.confidence_color} | {s.original_text}")
    assert lang_fotb == "zh-CN", f"Expected zh-CN, got {lang_fotb}"
    assert colors["green"] >= len(segs_fotb) * 0.6, f"Expected mostly green segments, got {colors}"
    all_orig_fotb = " ".join(s.original_text for s in segs_fotb)
    assert "虎年" in all_orig_fotb, "Missed Mandarin '虎年'!"
    assert "国语" in all_orig_fotb, "Missed Mandarin '国语'!"
    assert "dumplings" in all_orig_fotb.lower(), "Missed English code-switch 'dumplings'!"
    assert "Shasanga" not in all_orig_fotb, "Old hallucination 'Shasanga' reappeared!"

    # Assign realistic speakers (female Mom + male kid) for gender-aware test
    spks_fotb = [
        SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1", gender="female"),
        SpeakerProfile(speaker_id="SPEAKER_02", display_name="Speaker 2", gender="male"),
    ]
    for i, s in enumerate(segs_fotb):
        s.speaker_id = "SPEAKER_01" if i % 2 == 0 else "SPEAKER_02"

    # Translate to Natural Khmer (movie_dubbing)
    segs_fotb, info_fotb = translate_segments(
        segs_fotb,
        spks_fotb,
        source_language=lang_fotb,
        target_language="km",
        style_key="movie_dubbing",
        glossary={},
        settings=settings,
        use_tm=False,
    )
    print(f"\n=== 3. NATURAL KHMER TRANSLATION: Fresh Off The Boat ({info_fotb}) ===")
    kh_count = 0
    for s in segs_fotb:
        print(f"  #{s.id:02d} [{s.start:5.2f}-{s.end:5.2f}] c={s.confidence:.2f}/{s.confidence_color}")
        print(f"      ORIG: {s.original_text}")
        print(f"      KH  : {s.translated_text}")
        if any("\u1780" <= ch <= "\u17ff" for ch in s.translated_text):
            kh_count += 1
        assert "\u200b" not in s.translated_text, f"Zero-width space found in #{s.id}!"
        assert "វីសវា" not in s.translated_text, f"Literal hardware screw mistranslation in #{s.id}!"
        assert "ភាសាចិនកុកងឺ" not in s.translated_text, f"Stiff textbook 'ភាសាចិនកុកងឺ' in #{s.id}!"
    assert kh_count >= len(segs_fotb) - 1, f"Expected real Khmer translation on all lines, got {kh_count}/{len(segs_fotb)}"

    # 3. Real video test B: Boonie Bears fast Mandarin cartoon slice [155s-185s]
    boonie_wav = Path(r"d:\Tools\ZACK_AI_VIDEO_STUDIO\studio_data\projects\北极熊出没🐼☝️___熊出没_Boonie_Bears___Cartoon_7eac6c\audio\original_16k.wav")
    if boonie_wav.exists():
        y_b, sr_b = sf.read(str(boonie_wav), dtype="float32")
        slice_path = Path(r"d:\Tools\ZACK_AI_VIDEO_STUDIO\temp_work\test_boonie_155_185.wav")
        slice_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(slice_path), y_b[sr_b * 155 : sr_b * 185], sr_b)

        segs_b, lang_b, _ = transcribe_audio(
            slice_path, source_language="auto", model_id="large-v3-turbo", settings=settings, mode="balanced"
        )
        spks_b = [SpeakerProfile(speaker_id="SPEAKER_01", display_name="Logger Vick", gender="male")]
        segs_b, info_b = translate_segments(
            segs_b, spks_b, source_language=lang_b, target_language="km", style_key="movie_dubbing", glossary={}, settings=settings, use_tm=False
        )
        print(f"\n=== 4. REAL TRANSCRIPTION + NATURAL KHMER: Boonie Bears [155-185s] ({len(segs_b)} segs, {info_b}) ===")
        for s in segs_b:
            print(f"  #{s.id:02d} [{s.start:5.2f}-{s.end:5.2f}] c={s.confidence:.2f}/{s.confidence_color}")
            print(f"      ORIG: {s.original_text}")
            print(f"      KH  : {s.translated_text}")
            assert "\u200b" not in s.translated_text
            assert "Boss Li" not in s.translated_text, f"English leaked: {s.translated_text}"
            assert "ជញ្ជាំងនៃដាវពន្លឺ" not in s.translated_text, f"Mangled name: {s.translated_text}"
            assert "សុភវិនិច្ឆ័យ" not in s.translated_text, f"Textbook formal word: {s.translated_text}"

        slice_path.unlink(missing_ok=True)

    print("\nALL TRANSCRIPTION & NATURAL KHMER TRANSLATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
