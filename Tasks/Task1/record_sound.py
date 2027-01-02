import csv
import time
from pathlib import Path
import numpy as np
import sounddevice as sd

# --- Configuration ---
SAMPLE_RATE = 44100  # Hz
INTERVAL_S = 0.1  # Record one reading every 0.1 seconds
PHASE_DURATION_S = 10  # Seconds per phase (10 / 0.1 = 100 readings)
GAP_SECONDS = 5  # Countdown gap before each phase
WARMUP_SECONDS = 1.0  # Discard initial mic/ADC startup transient
OUTPUT_FILE = Path(__file__).resolve().parent / "sound_data.csv"

PHASES = ["silence", "talking", "clapping"]


def calculate_sound_level(audio_chunk: np.ndarray, floor_db: float = -60.0) -> float:
    """Convert raw float32 audio chunk to a relative 0-100 sound level."""
    rms = float(np.sqrt(np.mean(audio_chunk**2)))
    db = 20.0 * np.log10(max(rms, 1e-6))
    level = np.clip((db - floor_db) / abs(floor_db) * 100.0, 0.0, 100.0)
    return round(float(level), 2)


def countdown(next_phase: str, seconds: int) -> None:
    """Display a countdown before starting the next phase."""
    print(f"\n>>> Get ready for [{next_phase.upper()}] mode...")
    for remaining in range(seconds, 0, -1):
        print(f"\r    Starting in {remaining}s... ", end="", flush=True)
        time.sleep(1)


def main() -> None:
    samples_per_phase = int(PHASE_DURATION_S / INTERVAL_S)
    warmup_blocks = int(WARMUP_SECONDS / INTERVAL_S)
    blocksize = int(SAMPLE_RATE * INTERVAL_S)

    rows = []
    total_readings = 0

    print("=== Laptop Microphone Sound Level Recorder ===")
    print(
        f"Phases: {', '.join(PHASES)} ({PHASE_DURATION_S}s each, {samples_per_phase} readings/phase)"
    )
    print(f"Output: {OUTPUT_FILE}")

    try:
        for phase in PHASES:
            countdown(phase, GAP_SECONDS)

            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
            ) as stream:
                # Let mic/ADC settle before recording
                for _ in range(warmup_blocks):
                    stream.read(blocksize)

                print(f"\r    GO! Recording [{phase.upper()}] now!       ")

                for i in range(1, samples_per_phase + 1):
                    audio_chunk, _ = stream.read(blocksize)
                    total_readings += 1

                    elapsed_s = round(total_readings * INTERVAL_S, 1)
                    sound_level = calculate_sound_level(audio_chunk)

                    rows.append([elapsed_s, phase, sound_level])

                    filled = int(sound_level // 10)
                    bar = "#" * filled + "-" * (10 - filled)
                    print(
                        f"\r[{phase.upper():<8}] {i:3d}/{samples_per_phase} | "
                        f"{elapsed_s:4.1f}s | {sound_level:5.1f} [{bar}]",
                        end="",
                        flush=True,
                    )

            print(
                f"\n[DONE] Finished [{phase.upper()}] ({samples_per_phase} readings)."
            )

        with open(OUTPUT_FILE, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s", "phase", "sound_level"])
            writer.writerows(rows)

        print(f"\nAll done! Saved {len(rows)} readings to '{OUTPUT_FILE}'.")

    except KeyboardInterrupt:
        print("\n\nRecording cancelled by user. No file was saved.")
    except sd.PortAudioError as e:
        print(f"\nAudio device error: {e}")
        print("Make sure your microphone is enabled and not blocked by another app.")


if __name__ == "__main__":
    main()
