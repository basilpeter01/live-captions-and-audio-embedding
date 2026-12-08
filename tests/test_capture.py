"""Tests for PipeWire sink discovery and RMS calculation."""

import json
import subprocess

from audio_embedder.audio.capture import list_audio_sinks, pcm_rms


def test_pcm_rms_values() -> None:
    assert pcm_rms(b"") == 0.0
    assert pcm_rms(b"\x00\x00\x00\x00") == 0.0
    # int16 sample value 1000 -> RMS 1000.0
    sample = (1000).to_bytes(2, "little", signed=True) * 4
    assert abs(pcm_rms(sample) - 1000.0) < 0.01


def test_list_audio_sinks_parses_pw_dump(monkeypatch) -> None:
    fake_nodes = [
        {"id": 1, "type": "PipeWire:Interface:Core", "info": {}},
        {
            "id": 55,
            "type": "PipeWire:Interface:Node",
            "info": {
                "props": {
                    "media.class": "Audio/Sink",
                    "node.name": "alsa_output.pci-0000_00_1f.3.analog-stereo",
                    "node.description": "Speaker + Headphones",
                }
            },
        },
        {
            "id": 57,
            "type": "PipeWire:Interface:Node",
            "info": {
                "props": {
                    "media.class": "Audio/Source",
                    "node.name": "alsa_input.mic",
                    "node.description": "Digital Microphone",
                }
            },
        },
    ]

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/pw-dump" if name == "pw-dump" else None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout=json.dumps(fake_nodes), stderr=""
        ),
    )

    sinks = list_audio_sinks()
    assert len(sinks) == 2
    assert sinks[0].target is None
    assert sinks[1].target == "alsa_output.pci-0000_00_1f.3.analog-stereo"
    assert sinks[1].label == "Speaker + Headphones"

