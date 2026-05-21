"""
4-FSK Tape Storage — Encoder/Decoder untuk Kaset Pita Fisik
============================================================
Menggunakan 4 frekuensi murni (sinus) untuk mewakili 2 bit per simbol.
Tahan terhadap distorsi amplitude, melandainya edge, dan wow/flutter kaset.

Modifikasi Basis Frekuensi Kelipatan A=440 Hz untuk Linearitas Kaset Murah.

Requirements:
    pip install numpy scipy reedsolo soundfile
    pip install pyaudio  (opsional, untuk playback/record langsung)
"""

import numpy as np
import struct
import sys
import os
import math
import wave
import hashlib
from scipy import signal as scipy_signal

try:
    from reedsolo import RSCodec, ReedSolomonError
    _RS_OK = True
except ImportError:
    print("[Warning] reedsolo tidak ada → ECC dinonaktifkan. pip install reedsolo")
    _RS_OK = False

try:
    import pyaudio
    _PA_OK = True
except ImportError:
    _PA_OK = False


# ─────────────────────────────────────────────
#  KONFIGURASI SISTEM
# ─────────────────────────────────────────────

class FSKConfig:
    SAMPLE_RATE = 44100
    
    # Skema Frekuensi Kelipatan A=440
    FREQS = {
        0: 880,   # Simbol 00
        1: 1320,  # Simbol 01
        2: 1760,  # Simbol 10
        3: 2200   # Simbol 11
    }
    FREQ_LIST   = [880, 1320, 1760, 2200]
    FREQ_TO_IDX = {v: k for k, v in FREQS.items()}
    BITS_PER_SYMBOL = 2
    
    BAUD_RATE       = 300 
    SYMBOL_DURATION = 1.0 / 300   # Durasi ~3.33 ms

    SYNC_TONE_FREQ  = 440         # Sinyal pilot tepat di A=440 Hz
    SYNC_DURATION   = 1.0

    MARKER_LEN      = 12          
    START_SYM       = 3           # Simbol 11 (2200 Hz)
    END_SYM         = 0           # Simbol 00 (880 Hz)

    FRAME_DATA_SYMS = 200         # Interval checks untuk guard
    GUARD_SYMS      = 4           # Nilai pengganti GUARD_SYMS yang hilang kemarin
    AMPLITUDE       = 0.70

    RS_DATA_LEN = 40              
    RS_ECC_LEN  = 12

    def __init__(self):
        self.sps = int(self.SYMBOL_DURATION * self.SAMPLE_RATE)


# ─────────────────────────────────────────────
#  ECC — Reed-Solomon
# ─────────────────────────────────────────────

class TapeECC:
    INTERLEAVE = 8   

    def __init__(self, cfg: FSKConfig):
        self.cfg = cfg
        if _RS_OK:
            self.rsc = RSCodec(cfg.RS_ECC_LEN)
        else:
            self.rsc = None

    def encode(self, data: bytes) -> bytes:
        if not self.rsc:
            return data
        stride = self.cfg.RS_DATA_LEN
        pad    = (-len(data)) % stride
        data   = data + bytes(pad)
        result = bytearray()
        for i in range(0, len(data), stride):
            block = data[i:i+stride]
            result.extend(self.rsc.encode(block))
        return self._interleave(bytes(result))

    def decode(self, data: bytes) -> bytes:
        if not self.rsc:
            return data
        data     = self._deinterleave(data)
        stride   = self.cfg.RS_DATA_LEN + self.cfg.RS_ECC_LEN
        result   = bytearray()
        fixed    = 0
        corrupt  = 0
        for i in range(0, len(data), stride):
            chunk = data[i:i+stride]
            if len(chunk) < stride:
                continue
            try:
                decoded, _, _ = self.rsc.decode(chunk)
                result.extend(decoded)
                fixed += 1
            except ReedSolomonError:
                result.extend(chunk[:self.cfg.RS_DATA_LEN])
                corrupt += 1
        total = fixed + corrupt
        if corrupt:
            print(f"[ECC] ⚠ {corrupt}/{total} blok rusak (melebihi kapasitas RS)")
        if fixed:
            print(f"[ECC] ✓ {fixed}/{total} blok berhasil dipulihkan RS")
        return bytes(result)

    def _interleave(self, data: bytes) -> bytes:
        n   = len(data)
        D   = self.INTERLEAVE
        pad = (-n) % D
        arr = np.zeros(n + pad, dtype=np.uint8)
        arr[:n] = np.frombuffer(data, dtype=np.uint8)
        rows = (n + pad) // D
        return arr.reshape(D, rows).T.flatten().tobytes()

    def _deinterleave(self, data: bytes) -> bytes:
        n   = len(data)
        D   = self.INTERLEAVE
        pad = (-n) % D
        arr = np.zeros(n + pad, dtype=np.uint8)
        arr[:n] = np.frombuffer(data, dtype=np.uint8)
        rows = (n + pad) // D
        return arr.reshape(rows, D).T.flatten().tobytes()


# ─────────────────────────────────────────────
#  PEMBANGKIT NADA (Sine Generator)
# ─────────────────────────────────────────────

class ToneGen:
    def __init__(self, cfg: FSKConfig):
        self.cfg  = cfg
        self.sr   = cfg.SAMPLE_RATE

    def make_tone(self, freq: int, duration_secs: float,
                  start_phase: float = 0.0, fade: bool = True) -> tuple:
        n_samples = int(duration_secs * self.sr)
        t         = np.arange(n_samples) / self.sr
        phase_arr = 2 * np.pi * freq * t + start_phase
        s         = self.cfg.AMPLITUDE * np.sin(phase_arr)

        if fade:
            fade_n = max(1, int(n_samples * 0.10))
            w      = np.ones(n_samples)
            w[:fade_n]  = 0.5 * (1 - np.cos(np.pi * np.arange(fade_n) / fade_n))
            w[-fade_n:] = 0.5 * (1 - np.cos(np.pi * np.arange(fade_n, 0, -1) / fade_n))
            s *= w

        end_phase = float(phase_arr[-1]) + 2 * np.pi * freq / self.sr
        end_phase %= (2 * np.pi)
        return s, end_phase

    def make_sync_tone(self) -> np.ndarray:
        s, _ = self.make_tone(self.cfg.SYNC_TONE_FREQ,
                               self.cfg.SYNC_DURATION, fade=False)
        fade_n = int(0.02 * self.sr)
        s[:fade_n]  *= np.linspace(0, 1, fade_n)
        s[-fade_n:] *= np.linspace(1, 0, fade_n)
        return s


# ─────────────────────────────────────────────
#  ENCODER
# ─────────────────────────────────────────────

class FSKEncoder:
    def __init__(self, cfg: FSKConfig):
        self.cfg = cfg
        self.ecc = TapeECC(cfg)
        self.gen = ToneGen(cfg)

    def _bytes_to_symbols(self, data: bytes) -> list:
        bits    = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        pad     = (-len(bits)) % 2
        bits    = np.append(bits, np.zeros(pad, dtype=np.uint8))
        symbols = []
        for i in range(0, len(bits), 2):
            sym = (int(bits[i]) << 1) | int(bits[i+1])
            symbols.append(sym)
        return symbols

    def encode(self, data: bytes) -> np.ndarray:
        print(f"[Encode] Input: {len(data)} bytes")

        header  = struct.pack('>I', len(data))
        payload = header + data
        ecc_data = self.ecc.encode(payload)
        symbols = self._bytes_to_symbols(ecc_data)
        
        print(f"[Encode] Total simbol 4-FSK: {len(symbols)} ({len(symbols)*self.cfg.SYMBOL_DURATION:.1f} detik)")

        audio  = []
        audio.append(self.gen.make_sync_tone())
        audio.append(np.zeros(int(0.05 * self.cfg.SAMPLE_RATE)))
        
        # Start frame marker: Menggunakan START_SYM dari config
        phase = 0.0
        for _ in range(self.cfg.MARKER_LEN):
            s, phase = self.gen.make_tone(
                self.cfg.FREQS[self.cfg.START_SYM], self.cfg.SYMBOL_DURATION,
                start_phase=phase, fade=False)
            audio.append(s)

        # Data symbols
        for i, sym in enumerate(symbols):
            freq = self.cfg.FREQS[sym]
            s, phase = self.gen.make_tone(
                freq, self.cfg.SYMBOL_DURATION,
                start_phase=phase, fade=True)
            audio.append(s)

            if (i + 1) % self.cfg.FRAME_DATA_SYMS == 0:
                audio.append(np.zeros(int(self.cfg.GUARD_SYMS * self.cfg.SYMBOL_DURATION * self.cfg.SAMPLE_RATE)))
                phase = 0.0

        # End marker
        for _ in range(4):
            s, phase = self.gen.make_tone(
                self.cfg.FREQS[self.cfg.END_SYM], self.cfg.SYMBOL_DURATION, start_phase=phase, fade=False)
            audio.append(s)
        audio.append(np.zeros(int(0.3 * self.cfg.SAMPLE_RATE)))

        result = np.concatenate(audio)
        print(f"[Encode] Durasi audio: {len(result)/self.cfg.SAMPLE_RATE:.1f} detik")
        return result


# ─────────────────────────────────────────────
#  GOERTZEL DETECTOR
# ─────────────────────────────────────────────

def goertzel(samples: np.ndarray, target_freq: float, sample_rate: float) -> float:
    N     = len(samples)
    if N == 0: return 0.0
    k     = round(N * target_freq / sample_rate)
    omega = 2.0 * np.pi * k / N
    coeff = 2.0 * np.cos(omega)
    s_prev2 = 0.0
    s_prev  = 0.0
    for samp in samples:
        s_curr  = float(samp) + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev  = s_curr
    power = s_prev2**2 + s_prev**2 - coeff * s_prev2 * s_prev
    return power / (N * N)


# ─────────────────────────────────────────────
#  DECODER
# ─────────────────────────────────────────────

class FSKDecoder:
    def __init__(self, cfg: FSKConfig):
        self.cfg = cfg
        self.ecc = TapeECC(cfg)

    def _detect_sync(self, audio: np.ndarray) -> int:
        sr    = self.cfg.SAMPLE_RATE
        win   = int(0.1 * sr)          
        step  = int(0.02 * sr)         
        f_sync = self.cfg.SYNC_TONE_FREQ

        energies = []
        for pos in range(0, len(audio) - win, step):
            chunk  = audio[pos:pos+win]
            e_sync = goertzel(chunk, f_sync, sr)
            e_data = sum(goertzel(chunk, f, sr) for f in self.cfg.FREQ_LIST) / 4
            ratio  = e_sync / (e_data + 1e-12)
            energies.append((pos, ratio, e_sync))

        if not energies:
            return int(self.cfg.SYNC_DURATION * sr)

        ratios = np.array([e[1] for e in energies])
        if len(ratios) > 10:
            ratios = np.convolve(ratios, np.ones(5)/5, mode='same')

        peak_idx = int(np.argmax(ratios))
        end_idx  = peak_idx
        for i in range(peak_idx, min(len(ratios), peak_idx + 200)):
            if ratios[i] < ratios[peak_idx] * 0.2:
                end_idx = i
                break

        start_sample = energies[end_idx][0] + win
        start_sample += int(0.05 * sr)
        print(f"[Decode] Sync tone selesai di ~{energies[end_idx][0]/sr:.2f}s, data mulai di sampel {start_sample}")
        return start_sample

    def _detect_symbol(self, chunk: np.ndarray) -> int:
        """Center-Slicing detection untuk meredam noise ujung pita kaset"""
        sr = self.cfg.SAMPLE_RATE
        sps = self.cfg.sps
        energy = {idx: 0.0 for idx in self.cfg.FREQS}
        
        margin = int(sps * 0.15)
        center_chunk = chunk[margin:sps - margin]
        
        if len(center_chunk) < 15: 
            return 0
            
        for idx, freq in self.cfg.FREQS.items():
            energy[idx] = goertzel(center_chunk, freq, sr)
                
        return max(energy, key=energy.get)

    def decode(self, audio: np.ndarray) -> bytes:
        print(f"[Decode] Input: {len(audio)/self.cfg.SAMPLE_RATE:.1f} detik audio")
        sr  = self.cfg.SAMPLE_RATE
        sps = self.cfg.sps   

        data_start = self._detect_sync(audio)
        data_pos = data_start + self.cfg.MARKER_LEN * sps

        symbols  = []
        pos      = data_pos
        sym_idx  = 0

        while pos + sps <= len(audio):
            chunk = audio[pos:pos+sps]
            total_e = sum(goertzel(chunk, f, sr) for f in self.cfg.FREQ_LIST)
            
            if total_e < 1e-7: # Threshold guard diperbaiki sedikit
                pos += sps
                continue

            sym = self._detect_symbol(chunk)
            symbols.append(sym)
            sym_idx += 1
            pos     += sps

            if sym_idx % self.cfg.FRAME_DATA_SYMS == 0:
                guard_n = int(self.cfg.GUARD_SYMS * self.cfg.SYMBOL_DURATION * sr)
                pos    += guard_n

        print(f"[Decode] Total simbol terdeteksi: {len(symbols)}")

        bits = []
        for sym in symbols:
            bits.append((sym >> 1) & 1)
            bits.append(sym & 1)
        bits     = np.array(bits, dtype=np.uint8)
        pad      = (-len(bits)) % 8
        bits     = np.append(bits, np.zeros(pad, dtype=np.uint8))
        raw_bytes = np.packbits(bits).tobytes()

        print("[Decode] Menjalankan Reed-Solomon recovery...")
        cleaned = self.ecc.decode(raw_bytes)

        if len(cleaned) < 4:
            raise ValueError("Data terlalu pendek, kemungkinan pemindaian gagal")
        orig_len  = struct.unpack('>I', cleaned[:4])[0]
        payload   = cleaned[4:]

        if orig_len > len(payload):
            print(f"[Decode] ⚠ orig_len={orig_len} > available={len(payload)}, trim ke {len(payload)}")
            orig_len = len(payload)

        return payload[:orig_len]


# ─────────────────────────────────────────────
#  ANALISIS SPEKTRUM & ESTIMASI
# ─────────────────────────────────────────────

def analyze_fsk(audio: np.ndarray, cfg: FSKConfig):
    sr  = cfg.SAMPLE_RATE
    sps = cfg.sps
    mid = len(audio) // 2
    chunk = audio[mid:mid+sps]

    print(f"\n{'='*52}")
    print("  Analisis Spektrum 4-FSK")
    print(f"{'='*52}")
    print(f"  Sample Rate  : {sr} Hz")
    print(f"  Durasi audio : {len(audio)/sr:.2f} detik")
    print(f"  Simbol/detik : {cfg.BAUD_RATE:.0f} baud")
    print(f"  Bit rate raw : {cfg.BAUD_RATE*2:.0f} bps")
    print(f"\n  Energi per frekuensi (segmen tengah):")

    energies = {}
    for sym, freq in cfg.FREQS.items():
        e = goertzel(chunk, freq, sr)
        energies[freq] = e

    max_e = max(energies.values()) if energies else 1
    for freq, e in sorted(energies.items()):
        bar = int((e / (max_e + 1e-12)) * 30)
        bar_s = '█' * min(max(bar, 0), 30)
        sym  = cfg.FREQ_TO_IDX.get(freq, 0)
        print(f"  {freq:5d} Hz (sym {sym:02b}): {bar_s:<30} {e:.6f}")


def estimate_capacity(cfg: FSKConfig):
    baud     = cfg.BAUD_RATE
    raw_bps  = baud * 2
    ecc_rate = cfg.RS_DATA_LEN / (cfg.RS_DATA_LEN + cfg.RS_ECC_LEN)
    net_bps  = raw_bps * ecc_rate

    print(f"\n{'='*52}")
    print("  Estimasi Kapasitas 4-FSK Kaset")
    print(f"{'='*52}")
    print(f"  Net bit rate     : {net_bps:.1f} bps")
    print(f"  Per menit        : {net_bps*60/8:.0f} bytes = {net_bps*60/8/1024:.2f} KB")
    print(f"  Kaset 90 menit   : {net_bps*5400*2/8/1024:.1f} KB (2 sisi)")
    print(f"{'='*52}\n")


# ─────────────────────────────────────────────
#  SIMULASI KASET (Tape Noise Model)
# ─────────────────────────────────────────────

class TapeSimulator:
    def __init__(self, quality: str = 'normal'):
        presets = {
            'good':   dict(snr=35, cutoff=5000, flutter=0.03, dropout_prob=0.0002),
            'normal': dict(snr=28, cutoff=3500, flutter=0.08, dropout_prob=0.0005),
            'bad':    dict(snr=20, cutoff=2800, flutter=0.15, dropout_prob=0.002),
            'ugly':   dict(snr=15, cutoff=2200, flutter=0.25, dropout_prob=0.005),
        }
        p = presets.get(quality, presets['normal'])
        self.snr          = p['snr']
        self.cutoff       = p['cutoff']
        self.flutter_pct  = p['flutter']
        self.dropout_prob = p['dropout_prob']

    def apply(self, audio: np.ndarray, sr: int = 44100) -> np.ndarray:
        result = audio.copy()
        nyq    = sr / 2
        b, a   = scipy_signal.butter(3, self.cutoff / nyq, btype='low')
        result = scipy_signal.filtfilt(b, a, result)
        result = np.tanh(result * 1.5) / 1.5

        t         = np.arange(len(result)) / sr
        flutter   = (1.0 + self.flutter_pct * 0.01 * np.sin(2*np.pi*3.0*t))
        indices   = np.clip(np.cumsum(flutter), 0, len(result)-1).astype(int)
        result    = result[indices]

        sig_power   = np.mean(result**2) + 1e-12
        noise_power = sig_power / (10 ** (self.snr / 10))
        result     += np.random.normal(0, np.sqrt(noise_power), len(result))
        return result


# ─────────────────────────────────────────────
#  KEAMANAN & METADATA
# ─────────────────────────────────────────────

class EnigmaConfig:
    FINGERPRINT_LEN = 8
    def __init__(self, passphrase: str):
        digest           = hashlib.sha256(passphrase.encode('utf-8')).digest()
        self.fingerprint = digest[:self.FINGERPRINT_LEN]
        self._seed       = int.from_bytes(digest[8:16], 'big')

    def scramble(self, data: bytes) -> bytes:
        rng    = np.random.default_rng(self._seed)
        stream = bytes(int(x) for x in rng.integers(0, 256, len(data), dtype=np.uint8))
        return bytes(a ^ b for a, b in zip(data, stream))
    unscramble = scramble


class FileMetadata:
    @staticmethod
    def wrap(file_data: bytes, filename: str, key: EnigmaConfig = None) -> bytes:
        fp         = key.fingerprint if key else bytes(8)
        name_bytes = os.path.basename(filename).encode('utf-8')
        scrambled  = key.scramble(file_data) if key else file_data
        return fp + struct.pack('>H', len(name_bytes)) + name_bytes + scrambled

    @staticmethod
    def unwrap(payload: bytes, key: EnigmaConfig = None) -> tuple:
        FP         = 8
        stored_fp  = payload[:FP]
        expected   = key.fingerprint if key else bytes(8)
        if stored_fp != expected:
            raise ValueError("Fingerprint salah! Password keliru atau file corrupt.")
        name_len  = struct.unpack('>H', payload[FP:FP + 2])[0]
        offset    = FP + 2
        filename  = payload[offset:offset + name_len].decode('utf-8')
        scrambled = payload[offset + name_len:]
        return filename, key.unscramble(scrambled) if key else scrambled


# ─────────────────────────────────────────────
#  I/O FILE & UTILS
# ─────────────────────────────────────────────

def save_wav(filename: str, audio: np.ndarray, sr: int = 44100):
    audio_clipped = np.clip(audio, -1.0, 1.0)
    audio_int16   = (audio_clipped * 32767).astype(np.int16)
    with wave.open(filename, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_int16.tobytes())


def load_wav(filename: str):
    with wave.open(filename, 'r') as wf:
        sr = wf.getframerate()
        n_chan = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(float) / 32768.0
    if n_chan == 2: audio = audio[::2]
    return audio, sr


def run_self_test():
    cfg = FSKConfig()
    enc = FSKEncoder(cfg)
    dec = FSKDecoder(cfg)
    test_msg = b"Uji coba komparasi data internal sistem kaset 4-FSK Universitas Pamulang."
    
    print("\n[Self-Test] Memulai enkoding...")
    audio = enc.encode(test_msg)
    print("[Self-Test] Simulasi kaset kotor (Bad Preset)...")
    tape = TapeSimulator('bad')
    noisy = tape.apply(audio)
    
    try:
        recovered = dec.decode(noisy)
        print(f"[Self-Test] Hasil Pulih: {recovered.decode('utf-8', errors='ignore')}")
    except Exception as e:
        print(f"[Self-Test] Gagal: {e}")


# ─────────────────────────────────────────────
#  MENU INTERAKTIF
# ─────────────────────────────────────────────

def menu_encode(cfg: FSKConfig):
    in_file    = input("  File yang mau disimpan ke kaset  : ").strip()
    out_file   = input("  Nama file output WAV             : ").strip()
    passphrase = input("  Password keamanan (kosong = skip): ").strip()

    if not os.path.exists(in_file): return
    key     = EnigmaConfig(passphrase) if passphrase else None
    payload = FileMetadata.wrap(open(in_file, 'rb').read(), in_file, key)
    audio   = FSKEncoder(cfg).encode(payload)
    save_wav(out_file, audio, cfg.SAMPLE_RATE)


def menu_decode(cfg: FSKConfig):
    in_file    = input("  File WAV hasil rekam kaset       : ").strip()
    passphrase = input("  Password keamanan (kosong = skip): ").strip()

    if not os.path.exists(in_file): return
    try:
        audio, _ = load_wav(in_file)
        payload  = FSKDecoder(cfg).decode(audio)
        key      = EnigmaConfig(passphrase) if passphrase else None
        filename, data = FileMetadata.unwrap(payload, key)
        with open("recovered_" + filename, 'wb') as f: f.write(data)
        print(f"  ✓ Berhasil dipulihkan ke 'recovered_{filename}'")
    except Exception as e:
        print(f"  ✗ Decode Gagal: {e}")


def main():
    cfg = FSKConfig()
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        run_self_test()
        return

    while True:
        print("\n" + "="*55)
        print("    4-FSK TAPE STORAGE SYSTEM (BUG FIXED)")
        print("="*55)
        print("  [1] Encode File → WAV")
        print("  [2] Decode WAV  → File")
        print("  [3] Analisis Spektrum & Kapasitas")
        print("  [4] Self-Test Internal")
        print("  [0] Keluar")
        print("="*55)
        pilihan = input("  Pilih menu [0-4]: ").strip()

        if pilihan == '0': break
        elif pilihan == '1': menu_encode(cfg)
        elif pilihan == '2': menu_decode(cfg)
        elif pilihan == '3': estimate_capacity(cfg)
        elif pilihan == '4': run_self_test()


if __name__ == '__main__':
    main()