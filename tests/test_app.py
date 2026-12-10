import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import msgpack

import app


class VideoGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_output_dir = app.OUTPUT_DIR
        self.original_upload_dir = app.UPLOAD_DIR
        self.original_voice_dir = app.VOICE_DIR
        app.OUTPUT_DIR = Path(self.temp_dir.name) / "output"
        app.UPLOAD_DIR = Path(self.temp_dir.name) / "uploads"
        app.VOICE_DIR = Path(self.temp_dir.name) / "voices"
        app.OUTPUT_DIR.mkdir()
        app.UPLOAD_DIR.mkdir()
        app.VOICE_DIR.mkdir()
        with app.jobs_lock:
            app.jobs.clear()
        with app.upload_sessions_lock:
            app.upload_sessions.clear()
        self.client = app.app.test_client()

    def tearDown(self):
        app.OUTPUT_DIR = self.original_output_dir
        app.UPLOAD_DIR = self.original_upload_dir
        app.VOICE_DIR = self.original_voice_dir
        self.temp_dir.cleanup()

    def test_homepage_lists_generation_modes_and_social_profiles(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Choose a workflow", response.data)
        for mode in ("transcript_only", "images", "video", "audio_images"):
            self.assertIn(f"/create?mode={mode}".encode(), response.data)
        self.assertIn(b'href="/settings"', response.data)
        self.assertIn(b'href="/text-to-speech"', response.data)

    def test_text_to_speech_page_lists_supported_engines(self):
        statuses = {
            engine: (True, "configured")
            for engine in (
                "piper",
                "f5_tts",
                "zipvoice",
                "openvoice_v2",
                "coqui_xtts_v2",
                "fish_speech",
            )
        }
        with patch.object(app, "speech_engine_status", return_value=statuses):
            response = self.client.get("/text-to-speech")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'name="text"', response.data)
        self.assertIn(b"Generate MP3", response.data)
        for engine in (
            b"F5-TTS",
            b"ZipVoice",
            b"OpenVoice V2",
            b"Coqui XTTS v2",
            b"Fish Speech",
        ):
            self.assertIn(engine, response.data)

    def test_text_to_speech_marks_unavailable_f5_tts(self):
        statuses = {
            engine: (engine == "piper", "configured")
            for engine in (
                "piper",
                "f5_tts",
                "zipvoice",
                "openvoice_v2",
                "coqui_xtts_v2",
                "fish_speech",
            )
        }
        with patch.object(app, "speech_engine_status", return_value=statuses):
            response = self.client.get("/text-to-speech")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"F5-TTS (not available)", response.data)

    def test_text_to_speech_uses_piper_fallback_and_returns_mp3_job(self):
        with patch.object(app, "Thread") as thread_class:
            response = self.client.post(
                "/generate-speech",
                data={
                    "text": "A short MP3 narration.",
                    "engine": "piper",
                    "language": "en",
                    "gender": "male",
                    "tone": "natural",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        args = thread_class.call_args.kwargs["args"]
        self.assertEqual(args[1], "A short MP3 narration.")
        self.assertEqual(args[2:5], ("piper", "en_male", "natural"))
        status = self.client.get(f"/speech-jobs/{response.json['job_id']}")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json["voice"], app.VOICE_MODELS["en_male"]["label"])

    def test_text_to_speech_cloning_engine_requires_saved_voice(self):
        response = self.client.post(
            "/generate-speech",
            data={
                "text": "Clone this.",
                "engine": "coqui_xtts_v2",
                "voice_source": "custom",
            },
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("saved reference voice", response.json["error"])

    def test_text_to_speech_custom_voice_requires_a_cloning_engine(self):
        response = self.client.post(
            "/generate-speech",
            data={
                "text": "Clone this.",
                "engine": "piper",
                "voice_source": "custom",
            },
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("cloning engine", response.json["error"])

    def test_text_to_speech_converts_generated_audio_to_mp3(self):
        job_id = uuid4().hex
        work_dir = app.OUTPUT_DIR / job_id
        work_dir.mkdir()
        with app.jobs_lock:
            app.jobs[job_id] = {
                "status": "queued",
                "progress": 0,
                "message": "Queued.",
                "logs": [],
                "files": {},
                "type": "speech",
            }
        with (
            patch.object(app, "create_speech") as create_speech,
            patch.object(app, "run") as run,
        ):
            app.generate_speech_job(
                job_id,
                "Narrate this.",
                "piper",
                "en_female",
                "natural",
                None,
                None,
                ".wav",
            )
            (work_dir / "speech.wav").write_bytes(b"wav")
            run.assert_called_once()

        command = run.call_args.args[0]
        self.assertEqual(command[0], "ffmpeg")
        self.assertIn("libmp3lame", command)
        self.assertIn(str(work_dir / "speech.mp3"), command)
        create_speech.assert_called_once()

    def test_coqui_xtts_uses_saved_reference_and_cleans_it(self):
        audio_path = Path(self.temp_dir.name) / "coqui-output.wav"
        with (
            patch.object(app.subprocess, "run") as subprocess_run,
            patch.object(app, "_run_speech_command") as run_command,
            patch.object(app.shutil, "which", return_value="/fake/tts"),
        ):
            subprocess_run.return_value.returncode = 0
            app.create_speech(
                "Narrate this.",
                audio_path,
                "coqui_xtts_v2",
                "en_female",
                "natural",
                lambda _message, _progress: None,
                b"reference-audio",
                "Reference words.",
                ".wav",
            )

        command = run_command.call_args.args[0]
        self.assertEqual(command[0], "/fake/tts")
        self.assertIn("tts_models/multilingual/multi-dataset/xtts_v2", command)
        self.assertIn("--speaker_wav", command)
        self.assertIn("Narrate this.", command)
        self.assertFalse((audio_path.parent / "reference_voice.wav").exists())

    def test_coqui_xtts_reports_unusable_executable_before_inference(self):
        audio_path = Path(self.temp_dir.name) / "coqui-output.wav"
        with (
            patch.object(app.subprocess, "run") as subprocess_run,
            patch.object(app.shutil, "which", return_value="/fake/tts"),
        ):
            subprocess_run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "not usable"):
                app.create_speech(
                    "Narrate this.",
                    audio_path,
                    "coqui_xtts_v2",
                    "en_female",
                    "natural",
                    lambda _message, _progress: None,
                    b"reference-audio",
                    "Reference words.",
                    ".wav",
                )

    def test_create_and_global_settings_pages(self):
        create = self.client.get("/create?mode=audio_images")
        transcript = self.client.get("/create?mode=transcript_only")
        settings = self.client.get("/settings")

        self.assertEqual(create.status_code, 200)
        self.assertIn(b'name="audio"', create.data)
        self.assertNotIn(b'name="transcript"', create.data)
        self.assertIn(b'Use open-model images (FLUX.1-schnell)', transcript.data)
        self.assertIn(b"local stick-figure scenes", transcript.data)
        self.assertNotIn(b"Character description", transcript.data)
        self.assertEqual(settings.status_code, 200)
        for setting in (
            b"platform",
            b"language",
            b"gender",
            b"engine",
            b"openvoice_language",
            b"tone",
            b"layout",
        ):
            self.assertIn(setting, settings.data)
        self.assertIn(b'id="voice-profile-file"', settings.data)
        self.assertNotIn(b"Reference audio transcript (editable)", settings.data)
        self.assertNotIn(b'name="voice_sample_transcript"', settings.data)

    def test_stylesheet_is_served_and_included_in_docker_image(self):
        response = self.client.get("/static/app.css")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b".mode-grid", response.data)
        response.close()
        dockerfile = Path(app.BASE_DIR / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("COPY static/ static/", dockerfile)

    def test_processing_guide_is_available_from_the_app(self):
        response = self.client.get("/docs")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Video Generator: flow, models, and libraries", response.data)
        for flow in (
            b"Flow 1: Transcript only",
            b"Flow 2: Transcript + images",
            b"Flow 3: Existing audio + images",
            b"Flow 4: Transcript + video",
        ):
            self.assertIn(flow, response.data)
        self.assertIn(b"Whisper is speech-to-text, not text-to-speech", response.data)
        self.assertIn(b"One-time original voice setup", response.data)
        self.assertIn(b"Faster-Whisper", response.data)
        response.close()

    def test_transcript_only_request_creates_pollable_job(self):
        with patch.object(app, "Thread") as thread_class:
            response = self.client.post(
                "/generate",
                data={
                    "transcript": "A short test transcript.",
                    "mode": "transcript_only",
                    "platform": "vertical",
                    "language": "hi",
                    "gender": "female",
                    "tone": "calm",
                    "layout": "fill",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        thread_class.assert_called_once()
        thread_class.return_value.start.assert_called_once()
        job_id = response.json["job_id"]
        status = self.client.get(f"/jobs/{job_id}")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json["status"], "queued")
        self.assertIn("Shorts / Reels", status.json["platform"])
        self.assertEqual(status.json["voice"], app.VOICE_MODELS["hi_female"]["label"])
        self.assertEqual(status.json["tone"], "Calm / measured")
        self.assertIn("transcript-only stick-figure visuals", status.json["logs"][0]["message"])
        self.assertEqual(thread_class.call_args.kwargs["args"][4:7], ("hi_female", "calm", "fill"))
        self.assertEqual(status.json["visual_source"], "Local")
        self.assertEqual(thread_class.call_args.kwargs["args"][11], "")
        self.assertEqual(thread_class.call_args.kwargs["args"][12], "piper")

    def test_cloning_engine_requires_a_saved_voice_profile(self):
        response = self.client.post(
            "/generate",
            data={
                "transcript": "A short test transcript.",
                "mode": "transcript_only",
                "engine": "fish_speech",
            },
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("saved reference voice", response.json["error"])

    def test_fish_speech_request_queues_reference_audio_for_cloning(self):
        app.save_reference_voice(b"reference-audio", "This is the reference voice.", ".wav")
        with patch.object(app, "Thread") as thread_class:
            response = self.client.post(
                "/generate",
                data={
                    "transcript": "Narrate this video.",
                    "mode": "transcript_only",
                    "engine": "fish_speech",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        args = thread_class.call_args.kwargs["args"]
        self.assertEqual(args[12], "fish_speech")
        self.assertEqual(args[13], b"reference-audio")
        self.assertEqual(args[14], "This is the reference voice.")
        status = self.client.get(f"/jobs/{response.json['job_id']}")
        self.assertEqual(
            status.json["voice"],
            "Fish Speech - saved default voice",
        )

    def test_fish_speech_sends_messagepack_with_reference_to_local_api(self):
        audio_path = Path(self.temp_dir.name) / "fish-speech.wav"
        response = io.BytesIO(b"generated-wav")
        with patch.object(app, "urlopen", return_value=response) as urlopen_mock:
            app.create_speech(
                "Narrate this.",
                audio_path,
                "fish_speech",
                "en_female",
                "natural",
                lambda _message, _progress: None,
                b"reference-audio",
                "Reference words.",
            )

        request = urlopen_mock.call_args.args[0]
        payload = msgpack.unpackb(request.data, raw=False)
        self.assertEqual(request.full_url, f"{app.FISH_SPEECH_URL}?format=msgpack")
        self.assertEqual(request.get_header("Content-type"), "application/msgpack")
        self.assertEqual(payload["text"], "Narrate this.")
        self.assertEqual(payload["references"][0]["audio"], b"reference-audio")
        self.assertEqual(payload["references"][0]["text"], "Reference words.")
        self.assertEqual(audio_path.read_bytes(), b"generated-wav")

    def test_f5_tts_request_transcribes_missing_reference_transcript_locally(self):
        app.save_reference_voice(b"reference-audio", "", ".wav")
        with (
            patch.object(app, "transcribe_reference_audio", return_value="Detected words.") as transcribe,
            patch.object(app, "Thread") as thread_class,
        ):
            response = self.client.post(
                "/generate",
                data={
                    "transcript": "Narrate this.",
                    "mode": "transcript_only",
                    "engine": "f5_tts",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        transcribe.assert_called_once_with(b"reference-audio", ".wav")
        self.assertEqual(thread_class.call_args.kwargs["args"][14], "Detected words.")

    def test_uploaded_voice_can_be_saved_and_reused_for_later_jobs(self):
        with patch.object(app, "transcribe_reference_audio", return_value="Detected words."):
            saved_response = self.client.post(
                "/voice-settings",
                data={
                    "voice_sample": (io.BytesIO(b"reference-audio"), "sample.wav"),
                    "voice_clone_consent": "yes",
                },
                headers={"Accept": "application/json"},
            )
        self.assertEqual(saved_response.status_code, 200)
        with (
            patch.object(app, "Thread") as thread_class,
        ):
            response = self.client.post(
                "/generate",
                data={
                    "transcript": "Narrate this.",
                    "mode": "transcript_only",
                    "engine": "f5_tts",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        settings_response = self.client.get("/voice-settings")
        self.assertEqual(settings_response.json, {"saved": True})
        self.assertEqual((app.VOICE_DIR / "default_voice.wav").read_bytes(), b"reference-audio")
        self.assertEqual(thread_class.call_args.kwargs["args"][14], "Detected words.")

        with patch.object(app, "Thread") as reused_thread:
            reused = self.client.post(
                "/generate",
                data={
                    "transcript": "Narrate another video.",
                    "mode": "transcript_only",
                    "engine": "f5_tts",
                },
                headers={"Accept": "application/json"},
            )
        self.assertEqual(reused.status_code, 202)
        self.assertEqual(reused_thread.call_args.kwargs["args"][13:16], (
            b"reference-audio",
            "Detected words.",
            ".wav",
        ))

    def test_voice_settings_auto_transcribes_and_saves_audio(self):
        with patch.object(app, "transcribe_reference_audio", return_value="Recognized speech.") as transcribe:
            response = self.client.post(
                "/voice-settings",
                data={
                    "voice_sample": (io.BytesIO(b"reference-audio"), "sample.mp3"),
                    "voice_clone_consent": "yes",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"saved": True})
        transcribe.assert_called_once_with(b"reference-audio", ".mp3")
        self.assertEqual((app.VOICE_DIR / "default_voice.mp3").read_bytes(), b"reference-audio")
        self.assertEqual(app.saved_reference_voice()[1], "Recognized speech.")

    def test_voice_settings_returns_json_when_transcription_fails(self):
        with patch.object(
            app,
            "transcribe_reference_audio",
            side_effect=TypeError("incompatible decoder"),
        ):
            response = self.client.post(
                "/voice-settings",
                data={
                    "voice_sample": (io.BytesIO(b"reference-audio"), "sample.wav"),
                    "voice_clone_consent": "yes",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 500)
        self.assertTrue(response.is_json)
        self.assertIn("incompatible decoder", response.json["error"])

    def test_saved_voice_can_be_deleted_from_settings(self):
        app.save_reference_voice(b"reference-audio", "Reference words.", ".wav")

        response = self.client.delete("/voice-settings")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"saved": False})
        self.assertFalse((app.VOICE_DIR / "default_voice.wav").exists())

    def test_openvoice_request_queues_without_reference_transcript(self):
        app.save_reference_voice(b"reference-audio", "", ".wav")
        with patch.object(app, "Thread") as thread_class:
            response = self.client.post(
                "/generate",
                data={
                    "transcript": "Narrate this.",
                    "mode": "transcript_only",
                    "engine": "openvoice_v2",
                    "openvoice_language": "FR",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        self.assertEqual(thread_class.call_args.kwargs["args"][16], "FR")
        status = self.client.get(f"/jobs/{response.json['job_id']}")
        self.assertEqual(
            status.json["voice"],
            "OpenVoice V2 - saved default voice (French)",
        )

    def test_f5_tts_uses_and_removes_reference_audio(self):
        audio_path = Path(self.temp_dir.name) / "f5-output.wav"
        with (
            patch.object(app, "_run_speech_command") as run_command,
            patch.object(app.shutil, "which", return_value="/fake/f5-tts_infer-cli"),
        ):
            app.create_speech(
                "Narrate this.",
                audio_path,
                "f5_tts",
                "en_female",
                "natural",
                lambda _message, _progress: None,
                b"reference-audio",
                "Reference words.",
                ".flac",
            )

        command = run_command.call_args.args[0]
        self.assertEqual(command[0], "/fake/f5-tts_infer-cli")
        self.assertIn("Reference words.", command)
        self.assertIn("Narrate this.", command)
        self.assertIn("--output_file", command)
        self.assertFalse((audio_path.parent / "reference_voice.flac").exists())

    def test_external_speech_timeout_has_clear_error(self):
        with patch.object(
            app.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(["f5-tts"], 3600),
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                app._run_speech_command(["f5-tts"], "F5-TTS")

    def test_zipvoice_uses_and_removes_reference_audio(self):
        audio_path = Path(self.temp_dir.name) / "zipvoice-output.wav"
        with (
            patch.object(app.subprocess, "run") as subprocess_run,
            patch.object(app, "_run_speech_command") as run_command,
        ):
            subprocess_run.return_value.returncode = 0
            app.create_speech(
                "Narrate this.",
                audio_path,
                "zipvoice",
                "en_female",
                "natural",
                lambda _message, _progress: None,
                b"reference-audio",
                "Reference words.",
                ".wav",
            )

        command = run_command.call_args.args[0]
        self.assertIn("zipvoice.bin.infer_zipvoice", command)
        self.assertIn("--prompt-text", command)
        self.assertIn("Reference words.", command)
        self.assertIn("--res-wav-path", command)
        self.assertFalse((audio_path.parent / "reference_voice.wav").exists())

    def test_zipvoice_reports_missing_package_before_inference(self):
        audio_path = Path(self.temp_dir.name) / "zipvoice-output.wav"
        with patch.object(app.subprocess, "run") as subprocess_run:
            subprocess_run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "ZipVoice is not installed"):
                app.create_speech(
                    "Narrate this.",
                    audio_path,
                    "zipvoice",
                    "en_female",
                    "natural",
                    lambda _message, _progress: None,
                    b"reference-audio",
                    "Reference words.",
                    ".wav",
                )

    def test_openvoice_uses_supported_language_and_cleans_reference_audio(self):
        audio_path = Path(self.temp_dir.name) / "openvoice-output.wav"
        with (
            patch.object(app.subprocess, "run") as subprocess_run,
            patch.object(app, "_run_speech_command") as run_command,
        ):
            subprocess_run.return_value.returncode = 0
            app.create_speech(
                "Narrate this.",
                audio_path,
                "openvoice_v2",
                "en_female",
                "natural",
                lambda _message, _progress: None,
                b"reference-audio",
                None,
                ".wav",
                "EN",
            )

        command = run_command.call_args.args[0]
        self.assertIn("openvoice_adapter.py", command[1])
        self.assertIn("--language", command)
        self.assertIn("EN", command)
        self.assertFalse((audio_path.parent / "reference_voice.wav").exists())

    def test_openvoice_reports_missing_dependencies_before_inference(self):
        audio_path = Path(self.temp_dir.name) / "openvoice-output.wav"
        with patch.object(app.subprocess, "run") as subprocess_run:
            subprocess_run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "dependencies are not installed"):
                app.create_speech(
                    "Narrate this.",
                    audio_path,
                    "openvoice_v2",
                    "en_female",
                    "natural",
                    lambda _message, _progress: None,
                    b"reference-audio",
                    None,
                    ".wav",
                    "EN",
                )

    def test_video_framing_preserves_image_by_default_and_supports_fill(self):
        fit_filter = app.frame_filter(720, 1280, "fit")
        fill_filter = app.frame_filter(720, 1280, "fill")

        self.assertIn("force_original_aspect_ratio=decrease", fit_filter)
        self.assertIn("pad=720:1280", fit_filter)
        self.assertNotIn("crop=", fit_filter)
        self.assertIn("force_original_aspect_ratio=increase", fill_filter)
        self.assertIn("crop=720:1280", fill_filter)

    def test_pillow_image_resize_preserves_fit_and_fill_framing(self):
        source = Path(self.temp_dir.name) / "wide.png"
        fit = Path(self.temp_dir.name) / "fit.jpg"
        fill = Path(self.temp_dir.name) / "fill.jpg"
        app.Image.new("RGB", (200, 100), "#ff0000").save(source)

        app.normalize_image(source, fit, 100, 100, "fit")
        app.normalize_image(source, fill, 100, 100, "fill")

        with app.Image.open(fit) as image:
            self.assertEqual(image.size, (100, 100))
            self.assertEqual(image.getpixel((50, 0)), (255, 255, 255))
            self.assertGreater(image.getpixel((50, 50))[0], 240)
        with app.Image.open(fill) as image:
            self.assertEqual(image.size, (100, 100))
            self.assertGreater(image.getpixel((0, 0))[0], 240)

    def test_transcript_only_draws_sequential_stickman_scenes(self):
        work_dir = Path(self.temp_dir.name) / "scenes"
        work_dir.mkdir()
        messages = []
        images = app.generate_stickman_images(
            "First, make a plan. Next, overcome the problem. Finally, celebrate success.",
            work_dir,
            320,
            180,
            lambda message, _progress: messages.append(message),
        )

        self.assertEqual(len(images), 3)
        self.assertTrue(all(path.is_file() for path in images))
        with app.Image.open(images[0]) as image:
            self.assertEqual(image.size, (320, 180))
        self.assertIn("Created stick-figure scene 3 of 3.", messages[-1])

    def test_transcript_only_creates_rich_animated_scenes(self):
        work_dir = Path(self.temp_dir.name) / "animated-scenes"
        work_dir.mkdir()
        messages = []
        animations = app.generate_stickman_animations(
            "First, develop an idea. Finally, celebrate success.",
            work_dir,
            640,
            360,
            4,
            lambda message, _progress: messages.append(message),
        )

        self.assertEqual(len(animations), 6)
        with app.Image.open(animations[0]) as animation:
            self.assertEqual(animation.size, (640, 360))
            self.assertGreater(animation.n_frames, 1)
        self.assertIn("Animated scene 6 of 6", messages[-1])

    def test_image_mode_requires_at_least_one_image(self):
        response = self.client.post(
            "/generate",
            data={
                "transcript": "A short test transcript.",
                "mode": "images",
                "platform": "youtube",
            },
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Upload at least one image", response.json["error"])

    def test_audio_image_mode_requires_audio_and_images_without_a_transcript(self):
        response = self.client.post(
            "/generate",
            data={"mode": "audio_images", "platform": "youtube"},
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Upload at least one image", response.json["error"])

        response = self.client.post(
            "/generate",
            data={
                "mode": "audio_images",
                "platform": "youtube",
                "images": (io.BytesIO(b"image-bytes"), "image.jpg"),
            },
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Upload an audio file", response.json["error"])

    def test_audio_image_mode_starts_worker_with_chunked_audio(self):
        original_chunk_size = app.VIDEO_CHUNK_BYTES
        app.VIDEO_CHUNK_BYTES = 5
        try:
            start = self.client.post(
                "/uploads",
                json={"filename": "voice.mp3", "size": 8},
            )
            self.assertEqual(start.status_code, 201)
            upload_id = start.json["upload_id"]
            for index, chunk_body in enumerate((b"audio", b"123")):
                chunk = self.client.post(
                    f"/uploads/{upload_id}/chunks/{index}",
                    data=chunk_body,
                    content_type="application/octet-stream",
                )
                self.assertEqual(chunk.status_code, 200)

            with patch.object(app, "Thread") as thread_class:
                response = self.client.post(
                    "/generate",
                    data={
                        "mode": "audio_images",
                        "platform": "youtube",
                        "audio_upload_id": upload_id,
                        "images": (io.BytesIO(b"image-bytes"), "image.jpg"),
                    },
                    headers={"Accept": "application/json"},
                )

            self.assertEqual(response.status_code, 202)
            thread_args = thread_class.call_args.kwargs["args"]
            self.assertEqual(len(thread_args), 17)
            self.assertEqual(thread_args[12], "piper")
            audio_path = thread_args[9]
            self.assertEqual(audio_path.suffix, ".mp3")
            self.assertEqual(audio_path.read_bytes(), b"audio123")
            self.assertNotIn(upload_id, app.upload_sessions)

            work_dir = thread_args[10]
            with patch.object(
                app,
                "create_assets",
                return_value=(
                    work_dir / "video.mp4",
                    work_dir / "slideshow.gif",
                    audio_path,
                ),
            ) as create_assets:
                app.generate_job(*thread_args)

            create_assets.assert_called_once()
            status = self.client.get(f"/jobs/{thread_args[0]}")
            self.assertEqual(status.json["status"], "complete")
        finally:
            app.VIDEO_CHUNK_BYTES = original_chunk_size

    def test_media_duration_falls_back_to_ffmpeg_without_ffprobe(self):
        ffmpeg_result = app.subprocess.CompletedProcess(
            args=["ffmpeg"],
            returncode=1,
            stdout="",
            stderr="Input #0, wav, from 'audio.wav':\n  Duration: 00:01:23.45, bitrate: 128 kb/s",
        )
        with (
            patch.object(app.shutil, "which", side_effect=[None, "/usr/bin/ffmpeg"]),
            patch.object(app.subprocess, "run", return_value=ffmpeg_result),
        ):
            duration = app.ffprobe_duration(Path("audio.wav"))

        self.assertEqual(duration, 83.45)

    def test_huggingface_opt_in_requires_token_and_consent_and_is_not_persisted(self):
        without_token = self.client.post(
            "/generate",
            data={
                "mode": "transcript_only",
                "transcript": "A short story.",
                "use_hf_images": "yes",
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(without_token.status_code, 400)
        self.assertIn("Hugging Face token", without_token.json["error"])

        without_consent = self.client.post(
            "/generate",
            data={
                "mode": "transcript_only",
                "transcript": "A short story.",
                "use_hf_images": "yes",
                "hf_token": "hf-test-token",
            },
            headers={"Accept": "application/json"},
        )
        self.assertEqual(without_consent.status_code, 400)
        self.assertIn("inference notice", without_consent.json["error"])

        with patch.object(app, "Thread") as thread_class:
            response = self.client.post(
                "/generate",
                data={
                    "mode": "transcript_only",
                    "transcript": "A short story.",
                    "use_hf_images": "yes",
                    "hf_token": "hf-test-token",
                    "external_visual_consent": "yes",
                },
                headers={"Accept": "application/json"},
            )

        self.assertEqual(response.status_code, 202)
        job_id = response.json["job_id"]
        self.assertEqual(thread_class.call_args.kwargs["args"][11], "hf-test-token")
        self.assertEqual(app.jobs[job_id]["visual_source"], "Hugging Face")
        self.assertNotIn("hf-test-token", json.dumps(app.jobs[job_id]))

    def test_huggingface_scene_request_uses_flux_model_and_saves_image(self):
        client_options = {}
        request_data = {}

        class FakeInferenceClient:
            def __init__(self, **kwargs):
                client_options.update(kwargs)

            def text_to_image(self, prompt, **kwargs):
                request_data["prompt"] = prompt
                request_data["parameters"] = kwargs
                return app.Image.new("RGB", (kwargs["width"], kwargs["height"]), "blue")

        image_path = Path(self.temp_dir.name) / "generated.png"
        with patch.object(app, "InferenceClient", FakeInferenceClient):
            app.generate_huggingface_scene_image(
                "A character finds a lantern.",
                "The full story.",
                0,
                6,
                image_path,
                "hf-test-token",
                1024,
                576,
            )

        self.assertEqual(client_options["model"], "black-forest-labs/FLUX.1-schnell")
        self.assertEqual(client_options["provider"], "auto")
        self.assertEqual(client_options["token"], "hf-test-token")
        self.assertIn("scene 1 of 6", request_data["prompt"])
        self.assertEqual(request_data["parameters"]["num_inference_steps"], 4)
        with app.Image.open(image_path) as image:
            self.assertEqual(image.size, (1024, 576))

    def test_ai_scene_art_becomes_a_looping_animated_gif(self):
        source = Path(self.temp_dir.name) / "scene.png"
        animation = Path(self.temp_dir.name) / "scene.gif"
        app.Image.new("RGB", (800, 450), "#6084c8").save(source)

        app.create_animated_scene_gif(
            source,
            animation,
            "A character finds a lantern.",
            640,
            360,
        )

        with app.Image.open(animation) as image:
            self.assertEqual(image.size, (640, 360))
            self.assertGreater(image.n_frames, 1)

    def test_huggingface_creates_six_animated_scenes(self):
        transcript = " ".join(f"story-word-{index}" for index in range(120))
        work_dir = Path(self.temp_dir.name) / "huggingface-scenes"
        work_dir.mkdir()
        generated_scenes = []

        def fake_generate(_scene, _transcript, index, _count, destination, *_args):
            generated_scenes.append(index)
            destination.write_bytes(b"image")

        def fake_animate(_image, destination, *_args):
            destination.touch()

        with (
            patch.object(app, "generate_huggingface_scene_image", side_effect=fake_generate),
            patch.object(app, "create_animated_scene_gif", side_effect=fake_animate),
        ):
            image_count = len(app.generate_huggingface_animations(
                transcript,
                work_dir,
                1280,
                720,
                "hf-test-token",
                lambda _message, _progress: None,
            ))

        self.assertEqual(image_count, 6)
        self.assertEqual(len(generated_scenes), 6)

    def test_audio_image_slideshow_cycles_and_matches_audio_duration(self):
        work_dir = Path(self.temp_dir.name) / "audio-images"
        work_dir.mkdir()
        image_paths = []
        for index in range(2):
            image_path = work_dir / f"source-{index}.jpg"
            app.Image.new("RGB", (320, 180), color="blue").save(image_path)
            image_paths.append(image_path)
        audio_path = work_dir / "audio.mp3"
        audio_path.write_bytes(b"audio")
        commands = []

        with (
            patch.object(app, "run", side_effect=lambda command: commands.append(command)),
            patch.object(app, "ffprobe_duration", return_value=20),
            patch.object(app, "create_speech") as create_speech,
        ):
            app.create_assets(
                "",
                "audio_images",
                "youtube",
                "piper",
                "en_female",
                "natural",
                "fit",
                image_paths,
                None,
                audio_path,
                work_dir,
                lambda _message, _progress: None,
            )

        create_speech.assert_not_called()
        video_command = commands[-2]
        self.assertIn("concat=n=4", video_command[video_command.index("-filter_complex") + 1])
        self.assertIn("zoompan=", video_command[video_command.index("-filter_complex") + 1])
        self.assertEqual(video_command.count("-i"), 5)
        output_duration_index = len(video_command) - 1 - video_command[::-1].index("-t")
        self.assertEqual(video_command[output_duration_index + 1], "20.000000")

    def test_video_upload_is_chunked_and_consumed_by_generation_job(self):
        original_chunk_size = app.VIDEO_CHUNK_BYTES
        app.VIDEO_CHUNK_BYTES = 5
        start = self.client.post(
            "/uploads",
            json={"filename": "large-video.mp4", "size": 11},
        )
        self.assertEqual(start.status_code, 201)
        upload_id = start.json["upload_id"]
        try:
            for index, chunk_body in enumerate((b"video", b"-byte", b"s")):
                chunk = self.client.post(
                    f"/uploads/{upload_id}/chunks/{index}",
                    data=chunk_body,
                    content_type="application/octet-stream",
                )
                self.assertEqual(chunk.status_code, 200)
            self.assertTrue(chunk.json["complete"])

            with patch.object(app, "Thread") as thread_class:
                response = self.client.post(
                    "/generate",
                    data={
                        "transcript": "A short test transcript.",
                        "mode": "video",
                        "platform": "youtube",
                        "video_upload_id": upload_id,
                    },
                    headers={"Accept": "application/json"},
                )

            self.assertEqual(response.status_code, 202)
            uploaded_video = thread_class.call_args.kwargs["args"][8]
            self.assertEqual(uploaded_video.read_bytes(), b"video-bytes")
            self.assertNotIn(upload_id, app.upload_sessions)
        finally:
            app.VIDEO_CHUNK_BYTES = original_chunk_size

    def test_video_upload_rejects_out_of_order_chunks_and_oversized_file(self):
        original_max = app.MAX_VIDEO_UPLOAD_BYTES
        app.MAX_VIDEO_UPLOAD_BYTES = 20
        try:
            too_large = self.client.post(
                "/uploads",
                json={"filename": "large-video.mp4", "size": 21},
            )
            self.assertEqual(too_large.status_code, 413)

            start = self.client.post(
                "/uploads",
                json={"filename": "video.mp4", "size": 12},
            )
            self.assertEqual(start.status_code, 201)
            upload_id = start.json["upload_id"]
            out_of_order = self.client.post(
                f"/uploads/{upload_id}/chunks/1",
                data=b"video-bytes",
                content_type="application/octet-stream",
            )
            self.assertEqual(out_of_order.status_code, 409)
        finally:
            app.MAX_VIDEO_UPLOAD_BYTES = original_max

    def test_unknown_job_returns_not_found(self):
        response = self.client.get("/jobs/not-a-job")

        self.assertEqual(response.status_code, 404)
        self.assertIn("Generation job not found", response.json["error"])

    def test_completed_outputs_are_recovered_after_server_restart(self):
        job_id = uuid4().hex
        job_dir = app.OUTPUT_DIR / job_id
        job_dir.mkdir()
        for filename in ("video.mp4", "slideshow.gif", "audio.wav"):
            (job_dir / filename).write_bytes(b"test")
        (job_dir / "job.json").write_text(json.dumps({
            "status": "running",
            "progress": 88,
            "message": "Creating looping GIF.",
            "logs": [],
            "platform": "YouTube 16:9 (HD)",
            "voice": "English (US), female - LJSpeech High",
        }), encoding="utf-8")

        with app.jobs_lock:
            app.jobs.clear()

        status = self.client.get(f"/jobs/{job_id}")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json["status"], "complete")
        result = self.client.get(f"/results/{job_id}")
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"Download MP4", result.data)


if __name__ == "__main__":
    unittest.main()
