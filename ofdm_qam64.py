"""
OFDM Tape Storage Encoder/Decoder (Production Reed-Solomon Version)
==================================================================
Menggunakan QPSK robust dan Reed-Solomon ECC untuk memperbaiki data
yang rusak akibat desis (noise) pita kaset fisik secara otomatis.
"""

import numpy as np
import struct
import sys
import os
import hashlib
import math
from scipy import signal
import wave

# Menggunakan Reed-Solomon komersial untuk kemampuan auto-repairing bit
try:
    from reedsolo import RSCodec, ReedSolomonError
except ImportError:
    print("[Error] Library 'reedsolo' belum diinstall! Jalankan: pip install reedsolo")
    sys.exit(1)

try:
    import pyaudio
    _PYAUDIO_OK = True
except ImportError:
    _PYAUDIO_OK = False


# ─────────────────────────────────────────────
#  KONFIGURASI SISTEM (Ultra-Robust untuk Kaset)
# ─────────────────────────────────────────────

class OFDMConfig:
    SAMPLE_RATE      = 44100          
    BIT_DEPTH        = 16             

    # Mempersepit bandwidth agar fokus di area linearitas pita kaset (400 Hz - 5500 Hz)
    SUBCARRIER_SPACING = 40.0         # Diperkecil agar tracking subcarrier lebih presisi
    FREQ_LOW           = 400.0        # Menghindari hum AC 50Hz
    FREQ_HIGH          = 5500.0       # Batas aman respon kaset murah tanpa dolby
    CYCLIC_PREFIX_RATIO = 0.25        # 25% CP untuk meredam flutter mekanik kaset

    # Tetap gunakan QPSK (2 bit per subcarrier) demi ketahanan maksimal
    BITS_PER_SYMBOL    = 2
    QAM_ORDER          = 4            

    # Konfigurasi Reed-Solomon ECC
    # Setiap 100 byte data akan diberi 40 byte kode koreksi (Sanggup memperbaiki hingga 20 byte error total!)
    RS_DATA_LEN        = 100
    RS_ECC_LEN         = 40

    # Sinkronisasi
    PILOT_FREQ         = 1000.0       
    PREAMBLE_DURATION  = 0.3          # Diperpanjang ke 0.3 detik agar deteksi awal sangat kokoh
    FRAME_DATA_SYMBOLS = 20           # Frame dipendekkan agar tidak terjadi pergeseran fase kumulatif
    GUARD_DURATION     = 0.05         # Jeda istirahat antar frame diperlama

    SIGNAL_AMPLITUDE   = 0.6          # Mencegah saturasi magnetik pita kaset

    def __init__(self):
        self.symbol_duration = 1.0 / self.SUBCARRIER_SPACING
        self.cp_duration     = self.symbol_duration * self.CYCLIC_PREFIX_RATIO
        self.full_symbol_dur = self.symbol_duration + self.cp_duration

        self.samples_per_symbol = int(self.symbol_duration * self.SAMPLE_RATE)
        self.samples_per_cp     = int(self.cp_duration * self.SAMPLE_RATE)
        self.samples_full       = self.samples_per_symbol + self.samples_per_cp

        freqs = np.arange(self.FREQ_LOW, self.FREQ_HIGH + self.SUBCARRIER_SPACING,
                          self.SUBCARRIER_SPACING)
        self.subcarrier_freqs = freqs[freqs <= self.FREQ_HIGH]
        self.n_subcarriers    = len(self.subcarrier_freqs)

        self.fft_size   = self.samples_per_symbol
        self.fft_freqs  = np.fft.fftfreq(self.fft_size, 1.0 / self.SAMPLE_RATE)
        self.sc_indices = []
        for f in self.subcarrier_freqs:
            idx = np.argmin(np.abs(self.fft_freqs - f))
            self.sc_indices.append(idx)
        self.sc_indices = np.array(self.sc_indices)

        self.pilot_sc_idx    = self.n_subcarriers // 2   
        self.pilot_sc_bin    = self.sc_indices[self.pilot_sc_idx]
        self.pilot_value     = 1.0 + 0j                 
        self.data_sc_indices = np.delete(self.sc_indices, self.pilot_sc_idx)
        self.n_data_sc       = len(self.data_sc_indices)  
        self.bits_per_ofdm_symbol = self.n_data_sc * self.BITS_PER_SYMBOL  

        print(f"[Config] Subcarrier: {self.n_subcarriers} (data={self.n_data_sc}, pilot=1) | "
              f"Bits/simbol OFDM: {self.bits_per_ofdm_symbol} | "
              f"FFT size: {self.fft_size}")


# ─────────────────────────────────────────────
#  MODULASI QPSK
# ─────────────────────────────────────────────

class QPSKModulator:
    def __init__(self):
        self.bits = 2
        self.constellation = {
            0: complex(1, 1) / np.sqrt(2),   
            1: complex(-1, 1) / np.sqrt(2),  
            3: complex(-1, -1) / np.sqrt(2), 
            2: complex(1, -1) / np.sqrt(2)   
        }

    def modulate(self, bits_array):
        assert len(bits_array) % self.bits == 0
        n_symbols = len(bits_array) // self.bits
        symbols   = np.zeros(n_symbols, dtype=complex)
        for i in range(n_symbols):
            chunk = bits_array[i*self.bits:(i+1)*self.bits]
            idx   = int(''.join(map(str, chunk)), 2)
            symbols[i] = self.constellation[idx]
        return symbols

    def demodulate(self, symbols):
        bits = []
        for s in symbols:
            real_bit = 0 if s.real >= 0 else 1
            imag_bit = 0 if s.imag >= 0 else 1
            if real_bit == 0 and imag_bit == 0: idx = 0
            elif real_bit == 1 and imag_bit == 0: idx = 1
            elif real_bit == 1 and imag_bit == 1: idx = 3
            else: idx = 2
            b = format(idx, '02b')
            bits.extend([int(x) for x in b])
        return np.array(bits, dtype=np.uint8)


# ─────────────────────────────────────────────
#  REED-SOLOMON ERROR CORRECTION (Auto-Repair)
# ─────────────────────────────────────────────

class ReedSolomonECC:
    """Wrapper untuk memotong dan memperbaiki data via Reed-Solomon"""
    def __init__(self, config: OFDMConfig):
        self.cfg = config
        # Instansiasi codec dengan jumlah parity bytes yang sudah ditentukan
        self.rsc = RSCodec(config.RS_ECC_LEN)

    def encode(self, data: bytes) -> bytes:
        result = bytearray()
        stride = self.cfg.RS_DATA_LEN
        for i in range(0, len(data), stride):
            block = data[i:i+stride]
            # Tambahkan padding jika blok terakhir tidak genap
            if len(block) < stride:
                block = block + bytes(stride - len(block))
            # encode otomatis menambahkan parity bytes di belakang blok
            encoded_block = self.rsc.encode(block)
            result.extend(encoded_block)
        return bytes(result)

    def decode(self, data: bytes) -> bytes:
        result = bytearray()
        stride = self.cfg.RS_DATA_LEN + self.cfg.RS_ECC_LEN
        fixed_blocks = 0
        corrupt_blocks = 0

        for i in range(0, len(data), stride):
            chunk = data[i:i+stride]
            if len(chunk) < stride:
                continue
            try:
                # rsc.decode mengembalikan (decoded_data, decoded_with_ecc, ecc_byte_count)
                decoded_block, _, _ = self.rsc.decode(chunk)
                result.extend(decoded_block)
                fixed_blocks += 1
            except ReedSolomonError:
                # Jika error melebihi kapasitas perbaikan, paksa ambil data rusaknya saja daripada crash
                result.extend(chunk[:self.cfg.RS_DATA_LEN])
                corrupt_blocks += 1

        total_blocks = fixed_blocks + corrupt_blocks
        if corrupt_blocks > 0:
            print(f"[ECC] Kebobolan: {corrupt_blocks}/{total_blocks} blok rusak parah.")
            if corrupt_blocks == total_blocks:
                print("[ECC] ⚠ SEMUA blok gagal — kemungkinan penyebab:")
                print("      1. WAV encode dengan versi lama (QAM-64) → harus encode ulang")
                print("      2. Level rekam terlalu rendah/tinggi (gunakan analyze untuk cek)")
                print("      3. Head tape kotor → bersihkan dengan cotton bud + alkohol")
                print("      4. Kabel line-in salah (mic-in bukan line-in)")
        if fixed_blocks > 0:
            print(f"[ECC] ✓ Reed-Solomon berhasil memperbaiki {fixed_blocks}/{total_blocks} blok.")
        return bytes(result)


# ─────────────────────────────────────────────
#  BYTE INTERLEAVING  (seperti QR code tapi untuk pita)
# ─────────────────────────────────────────────
#
# Prinsip: byte yang berurutan dalam RS-encoded stream di-reorder
# sehingga byte yang berdekatan di pita sebenarnya berasal dari
# RS block yang berbeda-beda.
#
# Efek: dropout 200ms (±8820 sampel ≈ 400 byte berurutan di pita)
# hanya merusak 1-2 byte per RS block → RS bisa repair semuanya.
# Tanpa interleaving: dropout 200ms merusak 3 RS block sekaligus
# (masing-masing >20 byte error) → tidak bisa di-repair.

INTERLEAVE_DEPTH = 200  # setiap 200 byte RS stream ditebar ke seluruh frame

def interleave_bytes(data: bytes) -> bytes:
    """Reorder RS-encoded bytes sebelum dikirim ke OFDM.
    Byte berurutan di pita berasal dari RS block yang berjauhan."""
    n = len(data)
    pad = (-n) % INTERLEAVE_DEPTH
    arr = np.zeros(n + pad, dtype=np.uint8)
    arr[:n] = np.frombuffer(data, dtype=np.uint8)
    rows = (n + pad) // INTERLEAVE_DEPTH
    # reshape(depth, rows) lalu baca kolom-per-kolom (transpose+flatten)
    return arr.reshape(INTERLEAVE_DEPTH, rows).T.flatten().tobytes()

def deinterleave_bytes(data: bytes) -> bytes:
    """Kebalikan dari interleave_bytes — kembalikan urutan RS block asli."""
    n = len(data)
    pad = (-n) % INTERLEAVE_DEPTH
    arr = np.zeros(n + pad, dtype=np.uint8)
    arr[:n] = np.frombuffer(data, dtype=np.uint8)
    rows = (n + pad) // INTERLEAVE_DEPTH
    return arr.reshape(rows, INTERLEAVE_DEPTH).T.flatten().tobytes()


# ─────────────────────────────────────────────
#  OFDM MODULATOR
# ─────────────────────────────────────────────

class OFDMModulator:
    def __init__(self, config: OFDMConfig):
        self.cfg = config
        self.qam = QPSKModulator()
        self.ecc = ReedSolomonECC(config)

    def bytes_to_bits(self, data: bytes) -> np.ndarray:
        return np.unpackbits(np.frombuffer(data, dtype=np.uint8))

    def _generate_preamble(self) -> np.ndarray:
        t_pre = np.linspace(0, self.cfg.PREAMBLE_DURATION,
                            int(self.cfg.PREAMBLE_DURATION * self.cfg.SAMPLE_RATE),
                            endpoint=False)
        chirp = signal.chirp(t_pre, f0=self.cfg.FREQ_LOW, f1=self.cfg.FREQ_HIGH,
                             t1=self.cfg.PREAMBLE_DURATION, method='linear')
        pilot = np.sin(2 * np.pi * self.cfg.PILOT_FREQ * t_pre)
        preamble = (chirp * 0.5 + pilot * 0.5) * self.cfg.SIGNAL_AMPLITUDE
        fade_len = int(0.01 * self.cfg.SAMPLE_RATE)
        fade     = np.ones(len(preamble))
        fade[:fade_len]  = np.linspace(0, 1, fade_len)
        fade[-fade_len:] = np.linspace(1, 0, fade_len)
        return preamble * fade

    def _ofdm_symbol_to_samples(self, qam_symbols: np.ndarray) -> np.ndarray:
        X = np.zeros(self.cfg.fft_size, dtype=complex)
        for i, idx in enumerate(self.cfg.data_sc_indices):
            X[idx] = qam_symbols[i]
            X[self.cfg.fft_size - idx] = np.conj(qam_symbols[i])
        p = self.cfg.pilot_sc_bin
        X[p] = self.cfg.pilot_value
        X[self.cfg.fft_size - p] = np.conj(self.cfg.pilot_value)

        x = np.real(np.fft.ifft(X))
        peak = np.max(np.abs(x))
        if peak > 1e-10:
            x *= self.cfg.SIGNAL_AMPLITUDE / peak

        cp = x[-self.cfg.samples_per_cp:]
        return np.concatenate([cp, x])

    # Panjang satu blok RS data (harus sama dengan RS_DATA_LEN di OFDMConfig)
    HDR_BLOCK = 100  # setiap salinan header menempati satu blok RS tersendiri

    def encode(self, data: bytes) -> np.ndarray:
        print(f"[Encode] Input: {len(data)} bytes")

        # 4-byte header dilindungi oleh 3 RS block INDEPENDEN.
        # Setiap salinan menempati satu RS block (100 byte, sisa di-zero-pad).
        # Sehingga noise yang merusak satu block tidak mempengaruhi dua block lain,
        # dan majority vote saat decode masih bisa memulihkan panjang yang benar.
        header = struct.pack('>I', len(data))
        header_block = header + bytes(self.HDR_BLOCK - len(header))  # 100 byte

        # Tiga blok header + data digabung → satu RS stream
        payload = header_block * 3 + data
        payload_ecc = self.ecc.encode(payload)

        # Interleave: tebar RS block bytes ke seluruh stream agar dropout
        # kaset tidak membobol satu RS block sekaligus (lihat INTERLEAVE_DEPTH)
        payload_tx = interleave_bytes(payload_ecc)
        print(f"[Encode] Setelah RS+interleave: {len(payload_tx)} bytes → OFDM")

        bits = self.bytes_to_bits(payload_tx)
        bpo  = self.cfg.bits_per_ofdm_symbol
        pad  = (bpo - len(bits) % bpo) % bpo
        bits = np.append(bits, np.zeros(pad, dtype=np.uint8))
        n_symbols = len(bits) // bpo

        audio = self._generate_preamble()
        pilot_syms = np.full(self.cfg.n_data_sc, self.cfg.pilot_value)
        audio = np.concatenate([audio, self._ofdm_symbol_to_samples(pilot_syms)])

        for i in range(n_symbols):
            frame_bits = bits[i*bpo:(i+1)*bpo]
            qam_syms = self.qam.modulate(frame_bits)
            samples    = self._ofdm_symbol_to_samples(qam_syms)
            audio      = np.concatenate([audio, samples])

            if (i+1) % self.cfg.FRAME_DATA_SYMBOLS == 0:
                guard_len = int(self.cfg.GUARD_DURATION * self.cfg.SAMPLE_RATE)
                audio     = np.concatenate([audio, np.zeros(guard_len)])

        tail = np.zeros(int(0.2 * self.cfg.SAMPLE_RATE))
        return np.concatenate([audio, tail])


# ─────────────────────────────────────────────
#  OFDM DEMODULATOR
# ─────────────────────────────────────────────

class OFDMDemodulator:
    def __init__(self, config: OFDMConfig):
        self.cfg = config
        self.qam = QPSKModulator()
        self.ecc = ReedSolomonECC(config)

    def _detect_preamble(self, audio: np.ndarray) -> int:
        n_pre = int(self.cfg.PREAMBLE_DURATION * self.cfg.SAMPLE_RATE)
        t_pre = np.linspace(0, self.cfg.PREAMBLE_DURATION, n_pre, endpoint=False)
        chirp_ref = signal.chirp(t_pre, f0=self.cfg.FREQ_LOW, f1=self.cfg.FREQ_HIGH,
                                 t1=self.cfg.PREAMBLE_DURATION, method='linear')
        pilot_ref = np.sin(2 * np.pi * self.cfg.PILOT_FREQ * t_pre)
        preamble_ref = (chirp_ref * 0.5 + pilot_ref * 0.5) * self.cfg.SIGNAL_AMPLITUDE
        fade_len = int(0.01 * self.cfg.SAMPLE_RATE)
        fade = np.ones(n_pre)
        fade[:fade_len]  = np.linspace(0, 1, fade_len)
        fade[-fade_len:] = np.linspace(1, 0, fade_len)
        preamble_ref *= fade

        window      = 5 * self.cfg.SAMPLE_RATE   
        step        = window - n_pre             
        best_val    = -1.0
        best_pos    = 0
        chunk_start = 0

        while chunk_start < len(audio) - n_pre:
            chunk_end = min(chunk_start + window, len(audio))
            chunk     = audio[chunk_start:chunk_end]
            corr      = np.correlate(chunk, preamble_ref, mode='valid')
            if len(corr) == 0: break
            idx = int(np.argmax(np.abs(corr)))
            val = float(np.abs(corr[idx]))
            if val > best_val:
                best_val = val
                best_pos = chunk_start + idx
            chunk_start += step

        start = best_pos + n_pre - self.cfg.samples_per_cp
        print(f"[Decode] Preamble terdeteksi di sampel {best_pos}, data mulai di {start}")
        return start

    def _estimate_channel(self, train_samples: np.ndarray):
        X        = np.fft.fft(train_samples, n=self.cfg.fft_size)
        pv       = self.cfg.pilot_value
        H_pilot  = X[self.cfg.pilot_sc_bin] / pv
        H_eff    = np.zeros(self.cfg.n_data_sc, dtype=complex)
        for i, idx in enumerate(self.cfg.data_sc_indices):
            h = X[idx] / pv
            H_eff[i] = h if abs(h) > 1e-8 else (1e-8 + 0j)
        if abs(H_pilot) < 1e-8: H_pilot = 1e-8 + 0j
        return H_eff, H_pilot

    def _samples_to_qam_symbols(self, samples: np.ndarray, H_eff: np.ndarray, H_pilot: complex) -> np.ndarray:
        X = np.fft.fft(samples, n=self.cfg.fft_size)
        X_pilot_eq = X[self.cfg.pilot_sc_bin] / H_pilot
        ratio = X_pilot_eq / self.cfg.pilot_value  
        if abs(ratio) < 1e-10: ratio = 1.0 + 0j
        out = np.zeros(self.cfg.n_data_sc, dtype=complex)
        for i, idx in enumerate(self.cfg.data_sc_indices):
            out[i] = (X[idx] / H_eff[i]) / ratio
        return out

    def decode(self, audio: np.ndarray) -> bytes:
        data_start = self._detect_preamble(audio)
        audio_data = audio[data_start:]
        sf = self.cfg.samples_full

        train_samples = audio_data[self.cfg.samples_per_cp : sf]
        H_eff, H_pilot = self._estimate_channel(train_samples)

        all_bits  = []
        pos       = sf   
        sym_count = 0

        # Threshold: QPSK data symbols selalu power ~1.0; tail silence ~0.0
        # Berhenti sebelum tail silence agar de-interleave tidak error
        SILENCE_THRESHOLD = 0.05

        while pos + sf <= len(audio_data):
            sym_samples = audio_data[pos + self.cfg.samples_per_cp : pos + sf]
            if len(sym_samples) == self.cfg.samples_per_symbol:
                qam_syms  = self._samples_to_qam_symbols(sym_samples, H_eff, H_pilot)

                # Stop saat mencapai tail silence (power sangat rendah)
                sym_power = float(np.mean(np.abs(qam_syms)**2))
                if sym_power < SILENCE_THRESHOLD:
                    break

                bits      = self.qam.demodulate(qam_syms)
                all_bits.extend(bits)
                sym_count += 1
            pos += sf
            if sym_count % self.cfg.FRAME_DATA_SYMBOLS == 0 and sym_count > 0:
                pos += int(self.cfg.GUARD_DURATION * self.cfg.SAMPLE_RATE)

        print(f"[Decode] Total simbol terdecode: {sym_count}")
        all_bits = np.array(all_bits, dtype=np.uint8)
        raw_bytes = np.packbits(all_bits).tobytes()

        # Trim ke kelipatan INTERLEAVE_DEPTH sebelum de-interleave.
        # OFDM bit-padding menambah ≤31 byte ekstra; jika tidak di-trim,
        # matriks de-interleave punya baris ekstra → semua RS block salah posisi.
        trim_len = (len(raw_bytes) // INTERLEAVE_DEPTH) * INTERLEAVE_DEPTH
        raw_deint = deinterleave_bytes(raw_bytes[:trim_len])

        # Perbaiki bit error via Reed-Solomon
        print("[Decode] Menjalankan proses perbaikan data Reed-Solomon...")
        cleaned_payload = self.ecc.decode(raw_deint)

        HDR = OFDMModulator.HDR_BLOCK  # 100
        if len(cleaned_payload) < HDR * 3:
            raise ValueError("Data hancur total — tidak cukup byte untuk memulihkan header.")

        # Baca 3 salinan header dari RS block 0, 1, 2 yang independen,
        # lalu majority vote per byte agar satu block rusak total tetap OK.
        h = [cleaned_payload[i*HDR : i*HDR + 4] for i in range(3)]
        header_bytes = bytes(sorted([h[0][i], h[1][i], h[2][i]])[1] for i in range(4))
        orig_len = struct.unpack('>I', header_bytes)[0]

        available = len(cleaned_payload) - HDR * 3
        if orig_len > available:
            raise ValueError(
                f"orig_len={orig_len} melebihi data tersedia={available} — "
                "header masih corrupt. Periksa level audio tape dan kebersihan head."
            )

        print(f"[Decode] Header dipulihkan: orig_len = {orig_len} bytes")
        return cleaned_payload[HDR * 3 : HDR * 3 + orig_len]


# ─────────────────────────────────────────────
#  WAV I/O & SECURITY
# ─────────────────────────────────────────────

def save_wav(filename: str, audio: np.ndarray, sample_rate: int = 44100):
    audio_clipped = np.clip(audio, -1.0, 1.0)
    audio_int16   = (audio_clipped * 32767).astype(np.int16)
    with wave.open(filename, 'w') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    print(f"[WAV] Tersimpan: {filename} ({os.path.getsize(filename)/1024:.1f} KB)")

def load_wav(filename: str):
    with wave.open(filename, 'r') as wf:
        sr      = wf.getframerate()
        n_chan  = wf.getnchannels()
        frames  = wf.readframes(wf.getnframes())
        audio   = np.frombuffer(frames, dtype=np.int16).astype(float) / 32768.0
    if n_chan == 2: audio = audio[::2]
    print(f"[WAV] Loaded: {filename} | SR={sr} Hz | {len(audio)} sampel")
    return audio, sr

class EnigmaConfig:
    FINGERPRINT_LEN = 8
    def __init__(self, passphrase: str):
        digest            = hashlib.sha256(passphrase.encode('utf-8')).digest()
        self.fingerprint  = digest[:self.FINGERPRINT_LEN]
        self._seed        = int.from_bytes(digest[8:16], 'big')
    def scramble(self, data: bytes) -> bytes:
        rng = np.random.default_rng(self._seed)
        stream = bytes(int(x) for x in rng.integers(0, 256, len(data), dtype=np.uint8))
        return bytes(a ^ b for a, b in zip(data, stream))
    unscramble = scramble

class FileMetadata:
    @staticmethod
    def wrap(file_data: bytes, filename: str, key=None) -> bytes:
        fp = key.fingerprint if key else bytes(8)
        name_bytes = os.path.basename(filename).encode('utf-8')
        scrambled = key.scramble(file_data) if key else file_data
        return fp + struct.pack('>H', len(name_bytes)) + name_bytes + scrambled

    @staticmethod
    def unwrap(payload: bytes, key=None) -> tuple:
        FP = 8
        stored_fp = payload[:FP]
        expected_fp = key.fingerprint if key else bytes(8)
        if stored_fp != expected_fp:
            raise ValueError("Fingerprint mismatch! Password salah atau blok metadata rusak parah.")
        name_len = struct.unpack('>H', payload[FP:FP + 2])[0]
        offset   = FP + 2
        filename  = payload[offset:offset + name_len].decode('utf-8')
        scrambled = payload[offset + name_len:]
        file_data = key.unscramble(scrambled) if key else scrambled
        return filename, file_data


# ─────────────────────────────────────────────
#  TAPE DECK I/O
# ─────────────────────────────────────────────

def tape_play(wav_file: str):
    if not _PYAUDIO_OK: return
    input("Tekan ENTER untuk mulai playback (pastikan tape deck sudah RECORD)...")
    with wave.open(wav_file, 'r') as wf:
        p      = pyaudio.PyAudio()
        stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                        channels=wf.getnchannels(), rate=wf.getframerate(), output=True)
        chunk = 1024
        data = wf.readframes(chunk)
        while data:
            stream.write(data)
            data = wf.readframes(chunk)
        stream.stop_stream(); stream.close(); p.terminate()

def tape_record(output_wav: str, sample_rate: int = 44100):
    if not _PYAUDIO_OK: return
    p = pyaudio.PyAudio()
    info = p.get_host_api_info_by_index(0)
    print("\nPilih input device (line-in/mic terhubung ke Tape Deck):")
    for i in range(info.get('deviceCount')):
        dev = p.get_device_info_by_host_api_device_index(0, i)
        if dev.get('maxInputChannels', 0) > 0:
            print(f"  [{i}] {dev['name']}")
    
    dev_id = int(input("Device ID: "))
    chunk = 1024
    threshold_db = -48.0 
    silence_sec = 3.5   
    silence_chunks = int(silence_sec * sample_rate / chunk)

    stream = p.open(format=pyaudio.paInt16, channels=1, rate=sample_rate,
                    frames_per_buffer=chunk, input=True, input_device_index=dev_id)
    frames, recording, quiet_cnt = [], False, 0

    input(f"\nTekan ENTER untuk standby mendengarkan kaset...")
    print("[TapeDeck] Menunggu sinyal masuk...")

    try:
        while True:
            data = stream.read(chunk, exception_on_overflow=False)
            n = len(data) // 2
            shorts = struct.unpack(f'{n}h', data[:n * 2])
            sq_sum = sum((s / 32768.0) ** 2 for s in shorts)
            rms = math.sqrt(sq_sum / n) if n > 0 else 0
            db = 20 * math.log10(rms) if rms > 1e-10 else -999.0

            if db > threshold_db:
                if not recording:
                    print(f"\n[TapeDeck] Sinyal terdeteksi ({db:.1f} dB), mulai rekam...")
                    recording = True
                frames.append(data)
                quiet_cnt = 0
                print(f"\r  Merekam... Durasi: {len(frames)*chunk/sample_rate:.1f}s | Level: {db:.1f} dB", end='', flush=True)
            elif recording:
                frames.append(data)
                quiet_cnt += 1
                if quiet_cnt >= silence_chunks:
                    print(f"\n[TapeDeck] Hening terdeteksi. Rekaman distop.")
                    break
            else:
                print(f"\r  Standby... Sinyal saat ini: {db:.1f} dB (Butuh > {threshold_db} dB)", end='', flush=True)
    except KeyboardInterrupt:
        print("\nDibatalkan.")

    stream.stop_stream(); stream.close(); p.terminate()
    if not frames: return

    trim = max(0, len(frames) - silence_chunks)
    frames = frames[:trim] if trim > 0 else frames

    with wave.open(output_wav, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sample_rate)
        wf.writeframes(b''.join(frames))
    print(f"[TapeDeck] File disimpan di: {output_wav}")


# ─────────────────────────────────────────────
#  SELF TEST
# ─────────────────────────────────────────────

def run_self_test():
    import tempfile
    print("\n" + "="*55)
    print("  OFDM SELF-TEST (QPSK + Reed-Solomon)")
    print("="*55)
    cfg  = OFDMConfig()
    mod  = OFDMModulator(cfg)
    demod = OFDMDemodulator(cfg)

    test_msg = b"Halo dunia! Test OFDM QPSK + Reed-Solomon pada kaset pita. " * 3
    print(f"[Test] Ukuran: {len(test_msg)} bytes")

    audio = mod.encode(test_msg)
    print(f"[Test] Durasi WAV: {len(audio)/cfg.SAMPLE_RATE:.2f} detik")

    wav_path = os.path.join(tempfile.gettempdir(), "test_ofdm.wav")
    save_wav(wav_path, audio, cfg.SAMPLE_RATE)

    print("\n[Test] Decode tanpa noise...")
    try:
        recovered = demod.decode(audio.copy())
        match = recovered[:len(test_msg)] == test_msg
        print(f"[Test] {'✓ BERHASIL' if match else '✗ GAGAL'} — Data match: {match}")
    except Exception as e:
        print(f"[Test] Error: {e}")

    print(f"\n[Test] File WAV: {wav_path}")
    print("="*55)


# ─────────────────────────────────────────────
#  MAIN LOGIC
# ─────────────────────────────────────────────

def main():
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == 'test':
        run_self_test()
        return

    cfg = OFDMConfig()
    while True:
        print("\n" + "="*55)
        print("    OFDM TAPE STORAGE SYSTEM (REED-SOLOMON MODE)")
        print("="*55)
        print("  [1] Encode File ke WAV + Password Security")
        print("  [2] Decode WAV ke File + Password Security")
        print("  [3] TapeDeck: Putar WAV ke Kaset (Play Out)")
        print("  [4] TapeDeck: Rekam dari Kaset ke WAV (Record In)")
        print("  [0] Keluar")
        print("="*55)
        
        pilihan = input("Pilih menu (0-4): ").strip()
        if pilihan == '0':
            break
        elif pilihan == '1':
            in_file = input("Nama file yang mau disimpan: ").strip()
            out_file = input("Nama file output WAV: ").strip()
            passphrase = input("Masukkan Password Keamanan: ").strip()
            if os.path.exists(in_file):
                key = EnigmaConfig(passphrase) if passphrase else None
                payload = FileMetadata.wrap(open(in_file, 'rb').read(), in_file, key)
                audio = OFDMModulator(cfg).encode(payload)
                save_wav(out_file, audio, cfg.SAMPLE_RATE)
            else:
                print("[Error] File sumber tidak ditemukan!")
        elif pilihan == '2':
            in_file = input("Nama file WAV hasil rekam kaset: ").strip()
            passphrase = input("Masukkan Password Keamanan: ").strip()
            if os.path.exists(in_file):
                try:
                    audio, _ = load_wav(in_file)
                    payload = OFDMDemodulator(cfg).decode(audio)
                    key = EnigmaConfig(passphrase) if passphrase else None
                    filename, file_data = FileMetadata.unwrap(payload, key)
                    with open(filename, 'wb') as f: f.write(file_data)
                    print(f"\n[Sukses] ✓ File berhasil dipulihkan utuh menjadi → '{filename}'")
                except Exception as e:
                    print(f"\n[Decode Gagal] Terjadi kesalahan: {e}")
            else:
                print("[Error] File WAV tidak ditemukan!")
        elif pilihan == '3':
            in_file = input("Nama file WAV yang akan dikirim ke kaset: ").strip()
            if os.path.exists(in_file): tape_play(in_file)
            else: print("[Error] File WAV tidak ditemukan!")
        elif pilihan == '4':
            out_file = input("Simpan hasil rekam kaset sebagai: ").strip()
            tape_record(out_file, cfg.SAMPLE_RATE)
        input("\nTekan ENTER untuk kembali ke menu...")

if __name__ == '__main__':
    main()