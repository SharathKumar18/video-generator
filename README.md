# Video Generator

A Python and Flask app for creating YouTube and Instagram videos from a transcript:

- Transcript only: local stick-figure scenes by default, or six FLUX.1-schnell illustrations when you opt in with a Hugging Face token
- Transcript + image sequence: an ordered image slideshow plus narration
- Existing audio + images: cycle ordered images with gentle zoom motion to match an uploaded audio track
- Transcript + video: uploaded footage with narration replacing its original audio
- Piper built-in voices or voice cloning with F5-TTS, ZipVoice, OpenVoice V2, Coqui XTTS v2, or Fish Speech
- A dedicated text-to-MP3 workflow with built-in male/female voices or the saved cloned voice
- MP4, looping GIF, and WAV outputs, with live upload progress and generation logs

## Requirements

- Python 3.10 or newer (Python 3.12 recommended)
- FFmpeg
- Piper TTS, Faster-Whisper, and Pillow (installed from `requirements.txt`)
- Network access on first use of a narration voice or transcription model to download its weights

On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

## Run

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

The first command must show Python 3.10 or newer. On macOS, `python3` can
still point to an older system installation. If it reports 3.9, install a
current Python with Homebrew and use its versioned executable:

```bash
brew install python@3.12
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`, choose a workflow, then add its inputs. Set output format, narration language, voice, delivery pace, and framing on the separate **Global settings** screen; those preferences are saved in your browser. For **Existing audio + images**, upload an MP3, WAV, M4A, AAC, OGG, FLAC, or OPUS file and select images in the order they should appear; a transcript is not needed. The image sequence cycles with gentle zoom motion, and the video duration matches the audio. Narration uses the transcript as written; the app does not translate it. Piper voice weights download locally on first use. Transcript-only videos use local stick-figure visuals unless open-model image generation is explicitly selected.

To opt in to transcript illustrations, check **Use open-model images (FLUX.1-schnell)**, enter a Hugging Face token with Inference Providers permission, and accept the data-sharing notice. The token is used only for that job and is not saved. FLUX.1-schnell model weights are Apache 2.0, but hosted inference through Hugging Face's selected provider may incur charges; the model is gated and requires accepting Hugging Face's access conditions. Six generated images are animated and looped to fill the narration. With the box unchecked, visuals are generated locally as stick-figure scenes and no transcript is sent to an image provider. Character-reference generation is not currently supported by this hosted text-to-image model. Do not send sensitive information.

Hindi Piper voices are licensed CC BY-NC-SA 4.0 and are for non-commercial use only. Do not select them for monetized content unless you have separate permission. The English LJSpeech and Norman voice datasets are public domain. The pace presets change speaking speed, not emotional expression.

For uploaded images, audio-led slideshows, and video, **Fit** is the default and preserves the full frame with padding. **Fill** crops the edges to fill the selected aspect ratio. Image resizing is done locally with Pillow; FFmpeg is used for final video encoding.
## Voice cloning engines (optional)

Select **F5-TTS**, **ZipVoice**, **OpenVoice V2**, **Coqui XTTS v2**, or **Fish Speech** in the speech-engine menu after saving a reference voice in **Voice settings**. The app automatically transcribes the recording with local Faster-Whisper; there is no reference transcript field to fill in. F5-TTS, ZipVoice, Coqui XTTS v2, and Fish Speech use the saved transcript; OpenVoice V2 does not require it. The saved audio and transcript are stored in the app's `voices/` directory and reused by cloning engines; use **Delete saved voice** to remove them. This is one shared profile for the whole app instance, not a per-user account, so only save a voice on an instance you control and trust. Use separate model environments for the GPU-heavy cloning engines: their dependencies are deliberately not installed with this app's `requirements.txt`.

### Text to MP3

Open **Text to speech** from the home page, enter the text, and choose a speech engine. Piper uses the selected built-in male or female voice without a reference recording. A cloning engine uses the saved voice profile from **Global settings** and returns an MP3 download. The selected engine must be installed and configured separately.

### F5-TTS

Follow the [official F5-TTS installation and inference guide](https://github.com/SWivid/F5-TTS#installation). Configure the app with the executable from that environment:

```bash
F5_TTS_COMMAND=/path/to/f5-tts/bin/f5-tts_infer-cli python3 app.py
```

F5-TTS is intentionally not installed in the default Docker image or the Render
free plan. Its dependencies and model require substantially more disk space and
memory than that deployment. Run it in a separate environment on a machine with
enough resources, or use a larger hosted instance with the executable available
through `F5_TTS_COMMAND`. The UI keeps F5-TTS visible and marks it unavailable
until that executable is found.

The F5-TTS model weights have their own license terms; review the model card before commercial use.

### ZipVoice

Follow the [official ZipVoice installation guide](https://github.com/k2-fsa/ZipVoice#installation). Point the app to the Python executable in the environment where ZipVoice is installed:

```bash
ZIPVOICE_PYTHON=/path/to/zipvoice/bin/python python3 app.py
```

The app runs the official `zipvoice.bin.infer_zipvoice` inference module with the `zipvoice_distill` model.

### OpenVoice V2

Follow the [official OpenVoice V2 installation guide](https://github.com/myshell-ai/OpenVoice/blob/main/docs/USAGE.md#openvoice-v2), including its MeloTTS dependency, and download/extract the V2 checkpoints. The checkpoint directory must contain `converter/` and `base_speakers/ses/`. Configure the app as follows:

```bash
OPENVOICE_PYTHON=/path/to/openvoice/bin/python \
OPENVOICE_CHECKPOINT_DIR=/path/to/checkpoints_v2 \
python3 app.py
```

OpenVoice V2 currently offers English, Spanish, French, Chinese, Japanese, and Korean output in the UI.

### Coqui XTTS v2

Install the community-maintained Coqui TTS package in a separate Python environment and point the app to its `tts` executable:

```bash
COQUI_XTTS_COMMAND=/path/to/coqui/bin/tts python3 app.py
```

The app uses the `tts_models/multilingual/multi-dataset/xtts_v2` model and the saved reference recording. Review the model and package licenses before commercial use.

### Fish Speech

The app sends a reference recording and its exact transcript to a separately installed local Fish Speech API server. Fish Speech has a separate Python 3.12/PyTorch setup and significant hardware requirements; see its [official installation guide](https://speech.fish.audio/install/) and [inference guide](https://speech.fish.audio/inference/). For example, on a CUDA 12.9 Linux system:

```bash
git clone https://github.com/fishaudio/fish-speech.git
cd fish-speech
conda create -n fish-speech python=3.12
conda activate fish-speech
pip install --extra-index-url https://download.pytorch.org/whl/cu129 -e ".[cu129]"
pip install -U "huggingface_hub[cli]"
hf download fishaudio/s2-pro --local-dir checkpoints/s2-pro
python tools/api_server.py \
  --listen 127.0.0.1:8080 \
  --llama-checkpoint-path checkpoints/s2-pro \
  --decoder-checkpoint-path checkpoints/s2-pro/codec.pth \
  --decoder-config-name modded_dac_vq
```

In another terminal, start this app with the Fish Speech API endpoint configured:

```bash
FISH_SPEECH_URL=http://127.0.0.1:8080/v1/tts python3 app.py
```

If Fish Speech was started with API-key authentication, also set `FISH_SPEECH_API_KEY`. The default endpoint is `http://127.0.0.1:8080/v1/tts`. Fish Speech's current installation guide lists 24 GB GPU memory for S2-Pro (CPU is supported but may be slow); verify its requirements and model license before use. This optional backend is for a local Fish Speech server, not a hosted API.


If port 5000 is already in use, start the app on another port:

```bash
PORT=5050 python3 app.py
```

Then open `http://localhost:5050`.

Audio and video uploads use sequential 8 MB chunks, avoiding the per-request size limits common on hosted platforms. The total media limit defaults to 2 GB. To change it, set `MAX_VIDEO_UPLOAD_MB` when starting the app:

```bash
MAX_VIDEO_UPLOAD_MB=4096 PORT=5050 python3 app.py
```

Generated files are kept in `output/<job-id>/`. Uploaded source media is kept in `uploads/`.

## Test speech engines locally

Use a local setup for cloning-engine tests. The app does not bundle F5-TTS,
ZipVoice, OpenVoice V2, Coqui XTTS v2, or Fish Speech because each engine has
separate dependencies and, for most engines, a separate Python environment.

1. Create the app environment and install its dependencies:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

2. Create one isolated environment for each optional engine you want to test:

   ```bash
   python3.12 -m venv .venv-f5
   .venv-f5/bin/python -m pip install --upgrade pip
   .venv-f5/bin/python -m pip install -r requirements-f5.txt

   python3.12 -m venv .venv-zipvoice
   .venv-zipvoice/bin/python -m pip install --upgrade pip
   .venv-zipvoice/bin/python -m pip install -r requirements-zipvoice.txt

   python3.12 -m venv .venv-openvoice
   .venv-openvoice/bin/python -m pip install --upgrade pip
   .venv-openvoice/bin/python -m pip install -r requirements-openvoice.txt

   python3.12 -m venv .venv-coqui
   .venv-coqui/bin/python -m pip install --upgrade pip
   .venv-coqui/bin/python -m pip install -r requirements-coqui.txt
   ```

   Fish Speech is a separate server, not a Python package used by this app.
   Follow the Fish Speech setup in the section below, then start its API server.

3. Start the app with the engine you want to test:

   ```bash
   # F5-TTS
   F5_TTS_COMMAND="$PWD/.venv-f5/bin/f5-tts_infer-cli" python app.py

   # ZipVoice
   ZIPVOICE_PYTHON="$PWD/.venv-zipvoice/bin/python" python app.py

   # OpenVoice V2
   OPENVOICE_PYTHON="$PWD/.venv-openvoice/bin/python" \
   OPENVOICE_CHECKPOINT_DIR="$PWD/checkpoints_v2" \
   python app.py

   # Coqui XTTS v2
   COQUI_XTTS_COMMAND="$PWD/.venv-coqui/bin/tts" python app.py

   # Fish Speech
   FISH_SPEECH_URL=http://127.0.0.1:8080/v1/tts python app.py
   ```

4. Open `http://localhost:5000/settings`, upload a short reference recording,
   and confirm that its transcript is saved. The recording must be audio you own
   or have permission to use.
5. Open `http://localhost:5000/text-to-speech`. The engine selector shows
   `(not available)` for engines whose executable, Python package, checkpoint,
   or server is not ready. Disabled engines cannot be submitted.
6. Choose **Built-in voice** and use Piper for a baseline MP3 test. Then test
   each configured cloning engine by choosing **My custom voice**.
7. A successful test ends with status `complete`, downloads an MP3, and shows
   the selected engine in the generation log. If a test fails, use the error in
   the job log to correct the matching environment variable or installation.

Run the automated tests after changing engine integration:

```bash
python3 -m unittest discover -s tests
```

### Optional ZipVoice Docker image

The default Docker image remains small and does not install ZipVoice. Build a
larger image for a pod or other host with enough disk and memory:

```bash
docker build --build-arg INSTALL_ZIPVOICE=1 \
  -t video-generator:zipvoice .
docker run --rm -p 10000:10000 \
  -e PORT=10000 \
  video-generator:zipvoice
```

The image configures `ZIPVOICE_PYTHON=/opt/zipvoice/bin/python` automatically.
ZipVoice model weights are downloaded on first use, so the pod needs network
access and persistent storage if downloads should survive restarts.

## Use it online

The live app is available at **[video-generator-5m4q.onrender.com](https://video-generator-5m4q.onrender.com/)**.

The project includes a Render deployment blueprint. To create another hosted service, open [Deploy on Render](https://render.com/deploy?repo=https://github.com/SharathKumar18/video-generator), sign in, and apply the `render.yaml` blueprint.

The blueprint uses Render's free service and sets the total audio/video upload limit to 512 MB. Audio and video chunks are sent in 8 MB requests. Free-service storage is temporary: uploaded and generated files can disappear after restarts or redeploys, and service capacity may limit the practical media size. For durable files or larger workloads, use a paid instance with persistent storage and set `DATA_DIR` to the disk's mount path. The app has no user login, so anyone with the public service URL can submit jobs; only enter a Hugging Face token on a service you trust.
