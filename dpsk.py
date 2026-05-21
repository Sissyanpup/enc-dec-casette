#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║         DPSK CASSETTE SYSTEM v1.0                           ║
║   Differential Phase Shift Keying + Reed-Solomon ECC        ║
║   Pure Python — No DOSBox — Wow/Flutter Immune              ║
╚══════════════════════════════════════════════════════════════╝

Kebutuhan:
    pip install numpy scipy reedsolo sounddevice soundfile

Penggunaan:
    python dpsk_cassette.py
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, hilbert, resample_poly
import struct, wave, os, sys, time, threading, math

try:
    import sounddevice as sd
    SOUNDDEVICE_OK = True
except ImportError:
    SOUNDDEVICE_OK = False
    print("[WARN] sounddevice tidak terinstall. Fitur rekam/putar langsung nonaktif.")
    print("       Install: pip install sounddevice\n")

try:
    import soundfile as sf
    SOUNDFILE_OK = True
except ImportError:
    SOUNDFILE_OK = False

try:
    import reedsolo
    RS_OK = True
except ImportError:
    RS_OK = False
    print("[WARN] reedsolo tidak terinstall. ECC nonaktif.")
    print("       Install: pip install reedsolo\n")

# ═══════════════════════════════════════════════════════════════
#  KONSTANTA SISTEM
# ═══════════════════════════════════════════════════════════════

SAMPLE_RATE    = 44100
CARRIER_FREQ   = 2400
BAUD_RATE      = 1200
SPB            = SAMPLE_RATE // BAUD_RATE   # 36 samples per bit
RS_ECC_BYTES   = 60
BLOCK_SIZE     = 128
PREAMBLE_BITS  = 64
SYNC_WORD      = bytes([0xAA, 0x55, 0xAA, 0x55, 0x16, 0x16, 0x01, 0xFE])
RECORD_SILENCE_THRESHOLD_DB = -38
RECORD_SILENCE_TIMEOUT      = 1.5

VERSION = "1.0"

# ═══════════════════════════════════════════════════════════════
#  TERMINAL COLORS
# ═══════════════════════════════════════════════════════════════

class C:
    RESET  = '\033[0m'
    BOLD   = '\033[1m'
    RED    = '\033[91m'
    GREEN  = '\033[92m'
    YELLOW = '\033[93m'
    BLUE   = '\033[94m'
    CYAN   = '\033[96m'
    WHITE  = '\033[97m'
    DIM    = '\033[2m'

def cprint(text, color='\033[97m', end='\n'):
    print(f"{color}{text}\033[0m", end=end)

def progress_bar(current, total, width=40, label=""):
    pct  = current / max(total, 1)
    done = int(pct * width)
    bar  = '\u2588' * done + '\u2591' * (width - done)
    pct_str = f"{pct*100:.1f}%"
    print(f"\r  \033[96m|{bar}|\033[0m \033[93m{pct_str:>6}\033[0m  {label}   ",
          end='', flush=True)

# ═══════════════════════════════════════════════════════════════
#  REED-SOLOMON ECC
# ═══════════════════════════════════════════════════════════════

def rs_encode(data: bytes) -> bytes:
    if not RS_OK:
        return data
    rsc = reedsolo.RSCodec(RS_ECC_BYTES)
    return bytes(rsc.encode(data))

def rs_decode(data: bytes) -> bytes:
    if not RS_OK:
        return data
    rsc = reedsolo.RSCodec(RS_ECC_BYTES)
    decoded, _, _ = rsc.decode(data)
    return bytes(decoded)

# ═══════════════════════════════════════════════════════════════
#  FRAMING
# ═══════════════════════════════════════════════════════════════

def frame_data(data: bytes) -> bytes:
    out = bytearray()
    for idx, i in enumerate(range(0, len(data), BLOCK_SIZE)):
        block  = data[i:i+BLOCK_SIZE]
        rs_blk = rs_encode(block)
        crc    = sum(block) & 0xFF
        header = SYNC_WORD + struct.pack('>HH', idx, len(block))
        out   += header + rs_blk + bytes([crc])
    return bytes(out)

def deframe_data(data: bytes, verbose=True) -> bytes:
    sw_len = len(SYNC_WORD)
    blocks = {}
    i = 0
    recovered = 0
    failed    = 0

    while i <= len(data) - sw_len - 4:
        if data[i:i+sw_len] == SYNC_WORD:
            pos = i + sw_len
            if pos + 4 > len(data):
                break
            blk_idx, blk_len = struct.unpack('>HH', data[pos:pos+4])
            pos += 4
            rs_len = blk_len + (RS_ECC_BYTES if RS_OK else 0)
            if pos + rs_len + 1 > len(data):
                i += 1
                continue
            rs_blk = data[pos:pos+rs_len]
            try:
                decoded = rs_decode(rs_blk)
                blocks[blk_idx] = decoded
                recovered += 1
            except Exception:
                blocks[blk_idx] = bytes(blk_len)
                failed += 1
            i = pos + rs_len + 1
        else:
            i += 1

    if verbose:
        cprint(f"  Blok ditemukan: {recovered+failed}  |  OK: {recovered}  |  Gagal: {failed}", C.DIM)

    if not blocks:
        return b''
    result = bytearray()
    for k in sorted(blocks.keys()):
        result += blocks[k]
    return bytes(result)

# ═══════════════════════════════════════════════════════════════
#  DPSK ENCODER
# ═══════════════════════════════════════════════════════════════

def dpsk_encode(data: bytes, show_progress=True) -> np.ndarray:
    """
    DPSK: bit=1 → fase +=pi (balik), bit=0 → fase tetap
    Immune terhadap wow & flutter (hanya baca perubahan fase, bukan absolut).
    """
    bits     = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    preamble = np.tile([1, 0], PREAMBLE_BITS // 2).astype(np.uint8)
    endmark  = np.tile([1, 1, 0, 0], 8).astype(np.uint8)
    all_bits = np.concatenate([preamble, bits, endmark])

    total  = len(all_bits)
    phase  = 0.0
    chunks = []
    t_sym  = np.linspace(0, 1/BAUD_RATE, SPB, endpoint=False)

    for idx, bit in enumerate(all_bits):
        if bit == 1:
            phase += np.pi
        chunks.append(np.sin(2*np.pi*CARRIER_FREQ*t_sym + phase))
        if show_progress and idx % 500 == 0:
            progress_bar(idx, total, label="encoding")

    if show_progress:
        progress_bar(total, total, label="encoding")
        print()

    audio = np.concatenate(chunks)
    fade  = int(SAMPLE_RATE * 0.015)
    audio[:fade]  *= np.linspace(0, 1, fade)
    audio[-fade:] *= np.linspace(1, 0, fade)

    return (audio * 32767 * 0.88).astype(np.int16)

# ═══════════════════════════════════════════════════════════════
#  DPSK DECODER
# ═══════════════════════════════════════════════════════════════

def dpsk_decode(audio: np.ndarray, show_progress=True) -> bytes:
    """
    Decode via Hilbert → fase instantaneous → delta fase per simbol.
    bits[i] = 1 jika fase berubah antara simbol i dan i+1.
    """
    signal = audio.astype(np.float64) / 32768.0

    lo = (CARRIER_FREQ - 600) / (SAMPLE_RATE / 2)
    hi = (CARRIER_FREQ + 600) / (SAMPLE_RATE / 2)
    lo = max(lo, 0.01)
    hi = min(hi, 0.99)
    b, a     = butter(6, [lo, hi], btype='band')
    filtered = filtfilt(b, a, signal)

    analytic   = hilbert(filtered)
    inst_phase = np.unwrap(np.angle(analytic))

    # Fase di tengah tiap simbol
    n_syms        = len(inst_phase) // SPB
    phase_centers = []
    for i in range(n_syms):
        mid = i * SPB + SPB // 2
        if mid < len(inst_phase):
            phase_centers.append(inst_phase[mid])

    # Delta fase antar simbol berurutan
    bits = []
    for i in range(1, len(phase_centers)):
        delta = phase_centers[i] - phase_centers[i - 1]
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
        bits.append(1 if abs(delta) > np.pi / 2 else 0)
        if show_progress and i % 500 == 0:
            progress_bar(i, n_syms, label="decoding ")

    if show_progress:
        progress_bar(n_syms, n_syms, label="decoding ")
        print()

    # bits[PREAMBLE_BITS-1] = transisi preamble_terakhir → data[0]
    bits = bits[PREAMBLE_BITS - 1:]

    arr = np.array(bits, dtype=np.uint8)
    pad = (8 - len(arr) % 8) % 8
    arr = np.concatenate([arr, np.zeros(pad, dtype=np.uint8)])
    return np.packbits(arr).tobytes()

# ═══════════════════════════════════════════════════════════════
#  ENCODE FILE → WAV
# ═══════════════════════════════════════════════════════════════

def encode_file_to_wav(infile: str, outfile: str):
    cprint(f"\n[ENCODE] {infile} -> {outfile}", C.CYAN + C.BOLD)
    with open(infile, 'rb') as f:
        raw = f.read()

    cprint(f"  File asli    : {len(raw):,} bytes", C.DIM)
    t0     = time.time()
    framed = frame_data(raw)
    cprint(f"  Setelah RS   : {len(framed):,} bytes  (+{len(framed)-len(raw):,} overhead)", C.DIM)

    audio    = dpsk_encode(framed)
    duration = len(audio) / SAMPLE_RATE
    elapsed  = time.time() - t0

    wavfile.write(outfile, SAMPLE_RATE, audio)
    cprint(f"  OK Durasi audio  : {duration:.1f} detik", C.GREEN)
    cprint(f"  OK Waktu proses  : {elapsed:.2f} detik", C.GREEN)
    cprint(f"  OK Tersimpan     : {outfile}", C.GREEN)
    return outfile, duration

# ═══════════════════════════════════════════════════════════════
#  DECODE WAV → FILE
# ═══════════════════════════════════════════════════════════════

def decode_wav_to_file(infile: str, outfile: str):
    cprint(f"\n[DECODE] {infile} -> {outfile}", C.CYAN + C.BOLD)
    sr, audio = wavfile.read(infile)
    if audio.ndim > 1:
        audio = audio[:, 0]

    if sr != SAMPLE_RATE:
        cprint(f"  Resample {sr} Hz -> {SAMPLE_RATE} Hz...", C.YELLOW)
        up   = SAMPLE_RATE // math.gcd(SAMPLE_RATE, sr)
        down = sr          // math.gcd(SAMPLE_RATE, sr)
        audio = resample_poly(audio, up, down).astype(np.int16)

    t0     = time.time()
    raw_b  = dpsk_decode(audio)
    result = deframe_data(raw_b)
    elapsed = time.time() - t0

    with open(outfile, 'wb') as f:
        f.write(result)

    cprint(f"  OK Berhasil decode : {len(result):,} bytes", C.GREEN)
    cprint(f"  OK Waktu proses    : {elapsed:.2f} detik", C.GREEN)
    cprint(f"  OK Tersimpan       : {outfile}", C.GREEN)

# ═══════════════════════════════════════════════════════════════
#  AUDIO DEVICES
# ═══════════════════════════════════════════════════════════════

def list_audio_devices():
    if not SOUNDDEVICE_OK:
        cprint("sounddevice tidak terinstall.", C.RED)
        return [], []
    devices = sd.query_devices()
    inputs  = [(i, d) for i, d in enumerate(devices) if d['max_input_channels'] > 0]
    outputs = [(i, d) for i, d in enumerate(devices) if d['max_output_channels'] > 0]
    return inputs, outputs

def select_device(kind='input'):
    inputs, outputs = list_audio_devices()
    devlist = inputs if kind == 'input' else outputs
    label   = "INPUT (rekam)" if kind == 'input' else "OUTPUT (putar)"

    cprint(f"\n  Perangkat {label}:", C.YELLOW)
    for idx, (i, d) in enumerate(devlist):
        default = " < default" if i == sd.default.device[0 if kind=='input' else 1] else ""
        cprint(f"    [{idx}] {d['name']}{default}", C.WHITE)

    while True:
        try:
            choice = input(f"\n  Pilih nomor (Enter = default): ").strip()
            if choice == '':
                return None
            c = int(choice)
            if 0 <= c < len(devlist):
                return devlist[c][0]
        except ValueError:
            pass
        cprint("  Input tidak valid.", C.RED)

# ═══════════════════════════════════════════════════════════════
#  PLAY WAV KE TAPE DECK
# ═══════════════════════════════════════════════════════════════

def play_wav_to_tape(wav_file: str, device_id=None):
    if not SOUNDDEVICE_OK:
        cprint("sounddevice tidak terinstall.", C.RED)
        return

    sr, audio = wavfile.read(wav_file)
    if audio.ndim > 1:
        audio = audio[:, 0]

    duration = len(audio) / sr
    cprint(f"\n[PLAY] {wav_file}  ({duration:.1f} detik @ {sr} Hz)", C.CYAN)
    cprint("  Siapkan tape deck dalam mode RECORD.", C.YELLOW)
    cprint("  Tekan Enter untuk mulai putar...", C.YELLOW)
    input()

    for i in range(3, 0, -1):
        cprint(f"  Mulai dalam {i}...", C.WHITE, end='\r')
        time.sleep(1)
    cprint("  MEMUTAR...                     ", C.GREEN)

    audio_f = audio.astype(np.float32) / 32768.0
    sd.play(audio_f, samplerate=sr, device=device_id, blocking=False)

    start = time.time()
    try:
        while sd.get_stream().active:
            elapsed = time.time() - start
            progress_bar(elapsed, duration, label=f"{elapsed:.0f}/{duration:.0f}s")
            time.sleep(0.1)
    except Exception:
        sd.wait()

    progress_bar(duration, duration, label=f"{duration:.0f}/{duration:.0f}s")
    print()
    cprint("  OK Selesai memutar.", C.GREEN)

# ═══════════════════════════════════════════════════════════════
#  RECORD DARI TAPE DECK
# ═══════════════════════════════════════════════════════════════

def rms_db(data: np.ndarray) -> float:
    if len(data) == 0:
        return -100.0
    rms = np.sqrt(np.mean(data.astype(np.float64)**2) / (32768.0**2))
    if rms < 1e-10:
        return -100.0
    return 20 * math.log10(rms)

def record_from_tape(outfile: str, device_id=None, target_sr=44100):
    if not SOUNDDEVICE_OK:
        cprint("sounddevice tidak terinstall.", C.RED)
        return None

    cprint(f"\n[RECORD] Merekam ke: {outfile}", C.CYAN)
    cprint(f"  Threshold sinyal: {RECORD_SILENCE_THRESHOLD_DB} dB", C.DIM)
    cprint("  Tekan Enter lalu mulai putar kaset...", C.YELLOW)
    input()
    cprint("  Mendengarkan sinyal...", C.WHITE)

    chunk        = 2048
    frames       = []
    recording    = False
    silence_secs = 0.0
    start_time   = [0.0]

    def callback(indata, frames_count, time_info, status):
        nonlocal recording, silence_secs
        chunk_i16 = (indata[:, 0] * 32768).astype(np.int16)
        db        = rms_db(chunk_i16)
        chunk_dur = frames_count / target_sr

        if db > RECORD_SILENCE_THRESHOLD_DB:
            if not recording:
                cprint(f"\n  REKAM DIMULAI  ({db:.1f} dB)", C.RED)
                recording     = True
                start_time[0] = time.time()
                silence_secs  = 0.0
            else:
                silence_secs = 0.0
            frames.append(chunk_i16.copy())
            elapsed = time.time() - start_time[0]
            print(f"\r  Merekam...  {db:+.1f} dB  |  {elapsed:.1f}s  ", end='', flush=True)
        else:
            if recording:
                silence_secs += chunk_dur
                frames.append(chunk_i16.copy())
                print(f"\r  Senyap...   {db:+.1f} dB  |  senyap {silence_secs:.1f}s  ", end='', flush=True)
                if silence_secs >= RECORD_SILENCE_TIMEOUT:
                    raise sd.CallbackStop()
            else:
                print(f"\r  Menunggu... {db:+.1f} dB  ", end='', flush=True)

    try:
        with sd.InputStream(samplerate=target_sr, channels=1, dtype='float32',
                            blocksize=chunk, device=device_id, callback=callback):
            sd.sleep(600_000)
    except sd.CallbackStop:
        pass
    except KeyboardInterrupt:
        cprint("\n  Rekam dibatalkan.", C.YELLOW)

    print()
    if len(frames) < 5:
        cprint("  Tidak ada data terekam.", C.RED)
        return None

    frames = frames[3:]
    audio  = np.concatenate(frames)
    wavfile.write(outfile, target_sr, audio)
    duration = len(audio) / target_sr
    cprint(f"  OK Rekam selesai: {duration:.1f} detik  ->  {outfile}", C.GREEN)
    return outfile

# ═══════════════════════════════════════════════════════════════
#  ENCODE → PUTAR LANGSUNG KE TAPE
# ═══════════════════════════════════════════════════════════════

def encode_and_play(infile: str, out_device=None):
    wav_tmp = "_dpsk_tmp_encode.wav"
    _, duration = encode_file_to_wav(infile, wav_tmp)
    cprint(f"\n  Audio siap. Durasi: {duration:.1f} detik.", C.CYAN)

    choice = input("  Putar sekarang ke tape deck? (Y/N): ").strip().lower()
    if choice == 'y':
        play_wav_to_tape(wav_tmp, device_id=out_device)

    keep = input("  Simpan WAV? (Y=simpan / N=hapus): ").strip().lower()
    if keep == 'y':
        name = input("  Nama file WAV: ").strip() or "encode_output.wav"
        if os.path.exists(name):
            os.remove(name)
        os.rename(wav_tmp, name)
        cprint(f"  OK Disimpan: {name}", C.GREEN)
    else:
        if os.path.exists(wav_tmp):
            os.remove(wav_tmp)

# ═══════════════════════════════════════════════════════════════
#  REKAM DARI TAPE → DECODE LANGSUNG
# ═══════════════════════════════════════════════════════════════

def record_and_decode(outfile: str, in_device=None):
    wav_tmp = "_dpsk_tmp_record.wav"
    result  = record_from_tape(wav_tmp, device_id=in_device)
    if result is None:
        return

    choice = input("\n  Decode sekarang? (Y/N): ").strip().lower()
    if choice == 'y':
        decode_wav_to_file(wav_tmp, outfile)

    keep = input("  Simpan WAV hasil rekam? (Y=simpan / N=hapus): ").strip().lower()
    if keep == 'y':
        name = input("  Nama file WAV: ").strip() or "record_output.wav"
        if os.path.exists(name):
            os.remove(name)
        os.rename(wav_tmp, name)
        cprint(f"  OK WAV disimpan: {name}", C.GREEN)
    else:
        if os.path.exists(wav_tmp):
            os.remove(wav_tmp)

# ═══════════════════════════════════════════════════════════════
#  INFO & DEVICES
# ═══════════════════════════════════════════════════════════════

def menu_info():
    cprint("\n  -- INFO SISTEM --", C.CYAN)
    cprint(f"  Versi          : {VERSION}", C.WHITE)
    cprint(f"  Sample rate    : {SAMPLE_RATE} Hz", C.WHITE)
    cprint(f"  Carrier        : {CARRIER_FREQ} Hz", C.WHITE)
    cprint(f"  Baud rate      : {BAUD_RATE} baud", C.WHITE)
    cprint(f"  RS ECC bytes   : {RS_ECC_BYTES}  (~30% recovery)", C.WHITE)
    cprint(f"  Block size     : {BLOCK_SIZE} bytes", C.WHITE)
    cprint(f"  sounddevice    : {'OK' if SOUNDDEVICE_OK else 'MISSING - pip install sounddevice'}", C.GREEN if SOUNDDEVICE_OK else C.RED)
    cprint(f"  reedsolo       : {'OK' if RS_OK else 'MISSING - pip install reedsolo'}", C.GREEN if RS_OK else C.RED)
    cprint(f"  soundfile      : {'OK' if SOUNDFILE_OK else 'MISSING - pip install soundfile'}", C.GREEN if SOUNDFILE_OK else C.RED)

    cprint("\n  -- ESTIMASI DURASI --", C.CYAN)
    for kb in [1, 5, 10, 25, 50, 100]:
        raw    = kb * 1024
        n_blk  = math.ceil(raw / BLOCK_SIZE)
        framed = n_blk * (len(SYNC_WORD) + 4 + BLOCK_SIZE + RS_ECC_BYTES + 1)
        secs   = (framed * 8 + PREAMBLE_BITS) / BAUD_RATE
        cprint(f"    {kb:>4} KB  ->  ~{secs:.0f} detik  (~{secs/60:.1f} menit)", C.WHITE)

def menu_devices():
    if not SOUNDDEVICE_OK:
        cprint("  sounddevice tidak terinstall.", C.RED)
        return
    inputs, outputs = list_audio_devices()
    cprint("\n  -- PERANGKAT INPUT --", C.CYAN)
    for i, d in inputs:
        mark = " < default" if i == sd.default.device[0] else ""
        cprint(f"    [{i:2}] {d['name']}  ({d['max_input_channels']}ch  {d['default_samplerate']:.0f}Hz){mark}", C.WHITE)
    cprint("\n  -- PERANGKAT OUTPUT --", C.CYAN)
    for i, d in outputs:
        mark = " < default" if i == sd.default.device[1] else ""
        cprint(f"    [{i:2}] {d['name']}  ({d['max_output_channels']}ch  {d['default_samplerate']:.0f}Hz){mark}", C.WHITE)

# ═══════════════════════════════════════════════════════════════
#  MENU UTAMA
# ═══════════════════════════════════════════════════════════════

def print_banner():
    os.system('clear' if os.name == 'posix' else 'cls')
    cprint(r"""
  +============================================================+
  |  DPSK CASSETTE SYSTEM v1.0                                 |
  |  Differential Phase Shift Keying + Reed-Solomon ECC        |
  |  1200 baud  |  ~30% error recovery  |  No DOSBox           |
  +============================================================+
    """, C.CYAN)

def print_menu():
    cprint("  +------------------------------------------+", C.BLUE)
    cprint("  |  MENU UTAMA                              |", C.BLUE)
    cprint("  +------------------------------------------+", C.BLUE)
    cprint("  |  [1] Encode file  ->  WAV                |", C.WHITE)
    cprint("  |  [2] Decode WAV   ->  file               |", C.WHITE)
    cprint("  |  [3] Encode  ->  langsung putar ke tape  |", C.WHITE)
    cprint("  |  [4] Rekam dari tape  ->  decode         |", C.WHITE)
    cprint("  |  [5] Putar WAV ke tape deck              |", C.WHITE)
    cprint("  |  [6] Rekam tape ke WAV                   |", C.WHITE)
    cprint("  |  [7] Lihat perangkat audio               |", C.WHITE)
    cprint("  |  [8] Info sistem & estimasi durasi       |", C.WHITE)
    cprint("  |  [0] Keluar                              |", C.DIM)
    cprint("  +------------------------------------------+", C.BLUE)

def ask_file_in(label="Input file"):
    while True:
        f = input(f"  {label}: ").strip()
        if os.path.isfile(f):
            return f
        cprint(f"  File '{f}' tidak ditemukan.", C.RED)

def ask_file_out(label="Output file"):
    return input(f"  {label}: ").strip() or "output.bin"

def main():
    in_device  = None
    out_device = None

    while True:
        print_banner()
        print_menu()

        if in_device is not None or out_device is not None:
            cprint(f"\n  Perangkat aktif -> IN: {in_device}  OUT: {out_device}", C.DIM)

        try:
            choice = input("\n  Pilih [0-8]: ").strip()
        except KeyboardInterrupt:
            cprint("\n\n  Keluar...", C.DIM)
            break

        if choice == '0':
            cprint("\n  Sampai jumpa!\n", C.CYAN)
            break

        elif choice == '1':
            cprint("\n-- ENCODE FILE -> WAV --", C.CYAN)
            infile  = ask_file_in("File input")
            outfile = ask_file_out("Output WAV (misal: output.wav)")
            if not outfile.endswith('.wav'):
                outfile += '.wav'
            encode_file_to_wav(infile, outfile)

        elif choice == '2':
            cprint("\n-- DECODE WAV -> FILE --", C.CYAN)
            infile  = ask_file_in("File WAV")
            outfile = ask_file_out("Output file")
            decode_wav_to_file(infile, outfile)

        elif choice == '3':
            cprint("\n-- ENCODE -> PUTAR KE TAPE --", C.CYAN)
            if not SOUNDDEVICE_OK:
                cprint("  sounddevice diperlukan untuk fitur ini.", C.RED)
            else:
                infile = ask_file_in("File input")
                if out_device is None:
                    cprint("  Pilih perangkat output:", C.YELLOW)
                    out_device = select_device('output')
                encode_and_play(infile, out_device=out_device)

        elif choice == '4':
            cprint("\n-- REKAM DARI TAPE -> DECODE --", C.CYAN)
            if not SOUNDDEVICE_OK:
                cprint("  sounddevice diperlukan untuk fitur ini.", C.RED)
            else:
                outfile = ask_file_out("Output file (setelah decode)")
                if in_device is None:
                    cprint("  Pilih perangkat input:", C.YELLOW)
                    in_device = select_device('input')
                record_and_decode(outfile, in_device=in_device)

        elif choice == '5':
            cprint("\n-- PUTAR WAV KE TAPE --", C.CYAN)
            if not SOUNDDEVICE_OK:
                cprint("  sounddevice diperlukan.", C.RED)
            else:
                wav = ask_file_in("File WAV")
                if out_device is None:
                    out_device = select_device('output')
                play_wav_to_tape(wav, device_id=out_device)

        elif choice == '6':
            cprint("\n-- REKAM TAPE -> WAV --", C.CYAN)
            if not SOUNDDEVICE_OK:
                cprint("  sounddevice diperlukan.", C.RED)
            else:
                outfile = ask_file_out("Output WAV")
                if not outfile.endswith('.wav'):
                    outfile += '.wav'
                if in_device is None:
                    in_device = select_device('input')
                record_from_tape(outfile, device_id=in_device)

        elif choice == '7':
            menu_devices()

        elif choice == '8':
            menu_info()

        else:
            cprint("  Pilihan tidak valid.", C.RED)

        if choice != '0':
            input("\n  Tekan Enter untuk kembali ke menu...")

if __name__ == '__main__':
    main()