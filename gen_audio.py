"""
Generate Intelligent human fall detection and pre-fall warning system audio assets:
  static/audio/alarm.wav      — urgent repeating beeps (fall)
  static/audio/prefall.wav    — soft triple-beep (pre-fall warning)
"""
import wave, struct, math, os, shutil

BASE   = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE, "static", "audio")
os.makedirs(OUTDIR, exist_ok=True)

RATE = 44100  # samples per second

def sine_samples(freq, duration, rate=RATE, amplitude=0.5):
    n = int(rate * duration)
    return [amplitude * math.sin(2 * math.pi * freq * i / rate) for i in range(n)]

def square_samples(freq, duration, rate=RATE, amplitude=0.4):
    n = int(rate * duration)
    return [amplitude * (1 if math.sin(2 * math.pi * freq * i / rate) >= 0 else -1) for i in range(n)]

def silence(duration, rate=RATE):
    return [0.0] * int(rate * duration)

def write_wav(path, samples, rate=RATE):
    packed = [max(-32767, min(32767, int(s * 32767))) for s in samples]
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(struct.pack("<h", v) for v in packed))
    print(f"  [OK]  {path}  ({len(samples)/rate:.1f}s)")

# ─── alarm.wav ─────────────────────────────────────────────────────
# 5 cycles of: 880 Hz square for 0.4 s  +  0.1 s silence
alarm_s = []
for _ in range(5):
    alarm_s += square_samples(880, 0.4)
    alarm_s += silence(0.1)
write_wav(os.path.join(OUTDIR, "alarm.wav"), alarm_s)

# ─── prefall.wav ────────────────────────────────────────────────────
# 3 short sine beeps: 660 Hz, 0.15 s each, 0.08 s gap
prefall_s = []
for _ in range(3):
    prefall_s += sine_samples(660, 0.15, amplitude=0.4)
    prefall_s += silence(0.08)
write_wav(os.path.join(OUTDIR, "prefall.wav"), prefall_s)

# ─── Copy root alarm.wav into audio/ as well (back-compat) ──────────
src = os.path.join(BASE, "static", "alarm.wav")
dst = os.path.join(OUTDIR, "alarm_legacy.wav")
if os.path.exists(src):
    shutil.copy2(src, dst)
    print(f"  [OK]  Copied legacy alarm.wav -> {dst}")

print("\nAudio assets generated successfully.")
