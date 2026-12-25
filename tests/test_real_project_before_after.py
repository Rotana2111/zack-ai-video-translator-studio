"""
Real-Project Before/After Verification Test Suite:
Tests directly against the user's REAL existing project audio/data (READ-ONLY, never modifies user files!):
  1. Fresh Off The Boat (82.4s bilingual Mandarin + English TV clip)
  2. Chinese drama story (十年前我拿十萬塊幫兄弟, 27-30s blob splitting + catastrophic meaning error fixes)
  3. All 5 required natural Khmer conversational examples + Number localization
  4. Unified 8-Indicator Quality Dashboard & Independent Original/Translated Approval APIs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from studio.models import Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, load_settings, save_project
from studio.server import app
from studio.transcription_engine import _split_long_asr_segments, transcribe_audio
from studio.translation_engine import translate_segments


def test_real_fresh_off_the_boat_before_after():
    print("\n=== TEST 1: REAL PROJECT — Fresh Off The Boat (Before vs After) ===")
    proj_dir = ROOT / "studio_data" / "projects" / "Only_In_Mandarin_-_Fresh_Off_The_Boat_-_ABC_(1080p,_h264)_1ed76a"
    wav_16k = proj_dir / "audio" / "original_16k.wav"
    old_json = proj_dir / "project_data" / "project.json"
    if not wav_16k.exists():
        print("  [SKIP] Fresh Off The Boat audio not found on disk.")
        return

    old_data = json.loads(old_json.read_text(encoding="utf-8"))
    old_segs = old_data.get("segments", [])
    old_txt = " ".join(s["original_text"] for s in old_segs)
    print(f"  BEFORE (1ed76a): det_lang={old_data.get('detected_language')}, segs={len(old_segs)}, covered={sum(s['end']-s['start'] for s in old_segs):.1f}s")

    settings = load_settings()
    segs, det_lang, dev = transcribe_audio(
        wav_16k,
        source_language="auto",
        model_id="large-v3-turbo",
        settings=settings,
        mode="balanced",
    )
    new_txt = " ".join(s.original_text for s in segs)
    cov_after = sum(s.end - s.start for s in segs)
    print(f"  AFTER          : det_lang={det_lang} ({dev}), segs={len(segs)}, covered={cov_after:.1f}s")

    assert det_lang == "zh-CN", f"Expected zh-CN on Fresh Off The Boat, got {det_lang}"
    # Verify previously-missing / mistranscribed lines are NOW accurately recovered!
    assert any(k in new_txt for k in ("国语", "國語")), f"Missing '国语' (previously misheard as 'English'!): {new_txt[:220]}"
    assert any(k in new_txt for k in ("虎年", "年夜饭", "年夜飯")), f"Missing '虎年/年夜饭': {new_txt[:220]}"
    assert any(k in new_txt for k in ("你输了", "你輸了", "剩下三个", "剩下三個")), f"Missing recovered gap dialogue ('你输了'/'现在剩下三个'): {new_txt}"
    assert "明镜" not in new_txt and "欢迎订阅" not in new_txt, "Hallucination reappeared!"

    # Translate into natural Khmer and verify Mom pronoun & idioms!
    spks = [SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1", gender="female")]
    segs, tr_sum = translate_segments(segs, spks, det_lang, "km", "movie_dubbing", {}, settings, numeral_style="khmer")
    kh_all = " ".join(s.translated_text for s in segs)
    assert "ឆ្លងនំប៉ាវ" not in kh_all, f"Literal 'cross dumplings' bug remained: {kh_all}"
    assert "នេះជាអ្វីដែលអ្នកធ្វើ" not in kh_all, f"Formal 'អ្នក' to Mom remained: {kh_all}"
    print(f"  [PASS] Fresh Off The Boat AFTER: lang={det_lang}, segs={len(segs)}, cov={cov_after:.1f}s, avg_qa={tr_sum['avg_qa_score']}/100")
    for s in segs[:8]:
        print(f"    #{s.id:02d} [{s.start:5.2f}-{s.end:5.2f}] {s.original_text}  ==>  {s.translated_text}")


def test_real_chinese_drama_meaning_and_blob_fix():
    print("\n=== TEST 2: REAL PROJECT — Chinese Drama Blob Split & Catastrophic Meaning Fixes ===")
    settings = load_settings()
    # Real problematic segments verbatim from user's project 2704d2!
    blob_seg = Segment(
        id=1, speaker_id="SPEAKER_01", start=0.48, end=27.38, original_language="zh-CN",
        original_text="我叫郭守誠。送了十年外賣。十年前上鋪的兄弟交不起服務器費。我把跑單掙的十萬全給了他。現在這十萬市值六十億。資金兩週後到賬。",
    )
    import numpy as np
    split_res = _split_long_asr_segments([blob_seg], np.zeros(16000 * 30, dtype=np.float32), 16000, -55.0, max_dur_sec=8.5)
    assert len(split_res) >= 4, f"Expected 27s blob split into >=4 clean sentences, got {len(split_res)}"
    assert max(s.end - s.start for s in split_res) <= 9.0, "Split segments still too long!"
    print(f"  [PASS] 26.9s run-on blob cleanly split into {len(split_res)} sentence-aligned segments (max {max(s.end-s.start for s in split_res):.2f}s).")

    # Test all 6 real catastrophic meaning errors from 2704d2 + 5 exact English user examples!
    drama_segs = [
        Segment(id=1, speaker_id="SPEAKER_01", start=0.0, end=2.5, original_language="zh-CN", original_text="六个人，一人十亿"),
        Segment(id=2, speaker_id="SPEAKER_01", start=3.0, end=5.5, original_language="zh-CN", original_text="我一分不少，亲手送上门"),
        Segment(id=3, speaker_id="SPEAKER_01", start=6.0, end=9.5, original_language="zh-CN", original_text="我邹大为有一口吃的，就有你一口"),
        Segment(id=4, speaker_id="SPEAKER_01", start=10.0, end=13.5, original_language="zh-CN", original_text="诚哥当年借我十五万，保住了房子"),
        Segment(id=5, speaker_id="SPEAKER_01", start=14.0, end=17.5, original_language="zh-CN", original_text="以后你老婆就是我亲嫂子，你闺女就是我亲闺女"),
        Segment(id=6, speaker_id="SPEAKER_01", start=18.0, end=20.0, original_language="zh-CN", original_text="来，干杯！"),
    ]
    spks = [SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1", gender="male")]
    drama_segs, tr_d = translate_segments(drama_segs, spks, "zh-CN", "km", "movie_dubbing", {}, settings, numeral_style="khmer")
    for s in drama_segs:
        print(f"    ZH: {s.original_text}  ==>  KH: {s.translated_text} (QA={s.translation_qa_score}%)")

    assert "ប្រាំមួយពាន់លាន" not in drama_segs[0].translated_text, f"Still 'six billion people': {drama_segs[0].translated_text}"
    assert "លុយមួយកាក់" not in drama_segs[1].translated_text, f"Still 'one coin': {drama_segs[1].translated_text}"
    assert "ខាំអ្នក" not in drama_segs[2].translated_text, f"Still 'will bite you': {drama_segs[2].translated_text}"
    assert "កូនប្រសា" not in drama_segs[4].translated_text, f"Still 'daughter-in-law': {drama_segs[4].translated_text}"
    assert "150000" not in drama_segs[3].translated_text, f"Raw unlocalized 150000 remained: {drama_segs[3].translated_text}"
    assert drama_segs[5].translated_text != "សូមអញ្ជើញមក", f"Dropped 'cheers!': {drama_segs[5].translated_text}"
    print(f"  [PASS] All 6 real Chinese drama catastrophic meaning bugs eliminated (avg QA={tr_d['avg_qa_score']}/100)!")

    # Test all 5 exact English-to-Khmer examples + Quality Dashboard & Independent Approval APIs!
    en_segs = [
        Segment(id=1, speaker_id="SPEAKER_01", start=0.0, end=2.0, original_language="en", original_text="Are you kidding me?"),
        Segment(id=2, speaker_id="SPEAKER_01", start=2.5, end=4.5, original_language="en", original_text="What's going on?"),
        Segment(id=3, speaker_id="SPEAKER_01", start=5.0, end=7.0, original_language="en", original_text="I don't believe it!"),
        Segment(id=4, speaker_id="SPEAKER_01", start=7.5, end=9.5, original_language="en", original_text="Leave me alone!"),
        Segment(id=5, speaker_id="SPEAKER_01", start=10.0, end=13.0, original_language="en", original_text="It costs 1,000,000 dollars."),
    ]
    en_segs, tr_e = translate_segments(en_segs, spks, "en", "km", "natural", {}, settings, numeral_style="khmer")
    for s in en_segs:
        print(f"    EN: {s.original_text}  ==>  KH: {s.translated_text}")
    assert en_segs[0].translated_text == "និយាយលេងមែនទេ?"
    assert en_segs[1].translated_text == "មានរឿងអីកើតឡើង?"
    assert en_segs[2].translated_text == "ខ្ញុំមិនជឿទេ!"
    assert en_segs[3].translated_text == "ទុកខ្ញុំឱ្យនៅម្នាក់ឯងទៅ!"
    assert "១ លាន" in en_segs[4].translated_text and "ដុល្លារ" in en_segs[4].translated_text

    # Verify Unified 8-Indicator Quality Dashboard & Independent Approval API
    proj = create_project(name="QA_Quality_Panel_Test", source_language="en", target_language="km")
    try:
        proj.segments = en_segs
        proj.speakers = spks
        save_project(proj)
        client = TestClient(app)
        rq = client.get(f"/api/projects/{proj.id}/quality-dashboard")
        assert rq.status_code == 200, rq.text
        qd = rq.json()
        for key in (
            "speech_detection",
            "transcription_completeness_warnings",
            "low_confidence_segments",
            "possible_missing_dialogue",
            "translation_accuracy_warnings",
            "unnatural_khmer_warnings",
            "number_conversion_warnings",
            "speaker_identification_warnings",
        ):
            assert key in qd, f"Missing quality panel key: {key}"

        ra1 = client.post(f"/api/projects/{proj.id}/approve-review", json={"transcript_completeness_approved": True})
        assert ra1.status_code == 200 and ra1.json()["transcript_completeness_approved"] is True and ra1.json()["translation_review_approved"] is False
        ra2 = client.post(f"/api/projects/{proj.id}/approve-review", json={"translation_review_approved": True})
        assert ra2.status_code == 200 and ra2.json()["translation_review_approved"] is True
        print("  [PASS] 5 natural Khmer examples + Unified 8-Indicator Quality Panel & independent approval APIs verified!")
    finally:
        delete_project(proj.id)


if __name__ == "__main__":
    test_real_fresh_off_the_boat_before_after()
    test_real_chinese_drama_meaning_and_blob_fix()
    print("\nALL REAL-PROJECT BEFORE/AFTER VERIFICATIONS PASSED!")
