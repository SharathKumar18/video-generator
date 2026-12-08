import argparse
import tempfile
from pathlib import Path

import torch
from melo.api import TTS
from openvoice import se_extractor
from openvoice.api import ToneColorConverter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-audio", required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output-audio", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--language", required=True)
    args = parser.parse_args()

    converter_dir = args.checkpoint_dir / "converter"
    converter_config = converter_dir / "config.json"
    converter_checkpoint = converter_dir / "checkpoint.pth"
    speaker_embeddings = args.checkpoint_dir / "base_speakers" / "ses"
    for path in (converter_config, converter_checkpoint, speaker_embeddings):
        if not path.exists():
            raise FileNotFoundError(f"OpenVoice V2 checkpoint is missing: {path}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    converter = ToneColorConverter(str(converter_config), device=device)
    converter.load_ckpt(str(converter_checkpoint))
    target_embedding, _ = se_extractor.get_se(
        str(args.reference_audio), converter, vad=True
    )

    tts_model = TTS(language=args.language, device=device)
    speaker_ids = tts_model.hps.data.spk2id
    if not speaker_ids:
        raise RuntimeError(f"OpenVoice V2 has no base speaker for {args.language}.")
    speaker_key, speaker_id = next(iter(speaker_ids.items()))
    speaker_key = speaker_key.lower().replace("_", "-")
    source_embedding_path = speaker_embeddings / f"{speaker_key}.pth"
    if not source_embedding_path.is_file():
        raise FileNotFoundError(
            f"OpenVoice V2 base speaker embedding is missing: {source_embedding_path}"
        )
    try:
        source_embedding = torch.load(
            source_embedding_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        source_embedding = torch.load(source_embedding_path, map_location=device)

    args.output_audio.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary_directory:
        source_audio = Path(temporary_directory) / "base_voice.wav"
        tts_model.tts_to_file(args.text, speaker_id, str(source_audio), speed=1.0)
        converter.convert(
            audio_src_path=str(source_audio),
            src_se=source_embedding,
            tgt_se=target_embedding,
            output_path=str(args.output_audio),
            message="@MyShell",
        )

    if not args.output_audio.is_file() or args.output_audio.stat().st_size == 0:
        raise RuntimeError("OpenVoice V2 did not produce an audio file.")


if __name__ == "__main__":
    main()
