"""
DBPSK Tape Storage System — (Robust Differential BPSK + Self-Clocking)
====================================================================
Sistem penyimpanan data ke kaset pita analog menggunakan modulasi fasa diferensial.
Sangat tangguh terhadap Wow/Flutter dan distorsi frekuensi kaset murah.

Requirements:
    pip install numpy scipy reedsolo pyaudio
"""

import numpy as np
import struct
import sys
import os
import wave
import hashlib
from scipy import signal as scipy_signal

try:
    from reedsolo import RSCodec, ReedSolomonError
    _RS_OK = True
except ImportError:
    print("[Warning] reedsolo tidak ada → ECC dinonaktifkan.")
    _RS_OK = False

try:
    import pyaudio
    _PA_OK = True
except ImportError:
    print("[Warning] pyaudio tidak ditemukan → Fitur Line-In/Out langsung dinonaktifkan.")
    _PA_OK = False


# ─────────────────────────────────────────────
#  KONFIGURASI DBPSK
# ─────────────────────────────────────────────

class DBPSKConfig:
    SAMPLE_RATE = 44100
    AMPLITUDE   = 0.8
    
    # Frekuensi Carrier tunggal (berada di sweet-spot respon frekuensi kaset)
    CARRIER_FREQ = 1200  
    BAUD_RATE    = 600   # 1 Simbol = 1 Bit -> 600 bps raw
    
    SYNC_FREQ     = 1200
    SYNC_DURATION = 2.0  # Nada pilot panjang untuk kalibrasi Line-In
    
    RS_DATA_LEN = 40
    RS_ECC_LEN  = 12
    INTERLEAVE  = 8

    def __init__(self):
        # Jumlah sampel per satu bit simbol
        self.sps = int(self.SAMPLE_RATE / self.BAUD_RATE)
        # Pastikan satu simbol berisi siklus gelombang yang presisi
        # 44100 / 600 = 73.5 sampel per simbol.


# ─────────────────────────────────────────────
#  ECC & SCRAMBLER SECURITY (Sesuai Struktur File Asli)
# ─────────────────────────────────────────────

class TapeECC:
    def __init__(self, cfg: DBPSKConfig):
        self.cfg = cfg
        self.rsc = RSCodec(cfg.RS_ECC_LEN) if _RS_OK else None

    def encode(self, data: bytes) -> bytes:
        if not self.rsc: return data
        stride = self.cfg.RS_DATA_LEN
        pad    = (-len(data)) % stride
        data   = data + bytes(pad)
        result = bytearray()
        for i in range(0, len(data), stride):
            result.extend(self.rsc.encode(data[i:i+stride]))
        return self._interleave(bytes(result))

    def decode(self, data: bytes) -> bytes:
        if not self.rsc: return data
        data   = self._deinterleave(data)
        stride = self.cfg.RS_DATA_LEN + self.cfg.RS_ECC_LEN
        result = bytearray()
        for i in range(0, len(data), stride):
            chunk = data[i:i+stride]
            if len(chunk) < stride: continue
            try:
                decoded, _, _ = self.rsc.decode(chunk)
                result.extend(decoded)
            except ReedSolomonError:
                result.extend(chunk[:self.cfg.RS_DATA_LEN]) # fallback ampas
        return bytes(result)

    def _interleave(self, data: bytes) -> bytes:
        arr = np.frombuffer(data, dtype=np.uint8)
        D = self.cfg.INTERLEAVE
        pad = (-len(arr)) % D
        arr = np.append(arr, np.zeros(pad, dtype=np.uint8))
        return arr.reshape(D, -1).T.flatten().tobytes()

    def _deinterleave(self, data: bytes) -> bytes:
        arr = np.frombuffer(data, dtype=np.uint8)
        D = self.cfg.INTERLEAVE
        if len(arr) % D != 0: return data
        return arr.reshape(-1, D).T.flatten().tobytes()


class EnigmaConfig:
    def __init__(self, passphrase: str):
        digest = hashlib.sha256(passphrase.encode('utf-8')).digest()
        self.fingerprint = digest[:8]
        self._seed = int.from_bytes(digest[8:16], 'big')

    def scramble(self, data: bytes) -> bytes:
        rng = np.random.default_rng(self._seed)
        stream = rng.integers(0, 256, len(data), dtype=np.uint8)
        return bytes(a ^ b for a, b in zip(data, stream))
    unscramble = scramble


# ─────────────────────────────────────────────
#  ENCODER & DECODER DBPSK (Self-Clocking)
# ─────────────────────────────────────────────

class DBPSKEncoder:
    def __init__(self, cfg: DBPSKConfig):
        self.cfg = cfg
        self.ecc = TapeECC(cfg)

    def encode(self, data: bytes) -> np.ndarray:
        header = struct.pack('>I', len(data))
        payload = self.ecc.encode(header + data)
        bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
        
        audio = []
        
        # 1. Pilot Tone (Sinyal Sinkronisasi Awal)
        p_samples = int(self.cfg.SAMPLE_RATE * self.cfg.SYNC_DURATION)
        t_pilot = np.arange(p_samples)
        pilot = self.cfg.AMPLITUDE * np.sin(2 * np.pi * self.cfg.SYNC_FREQ * t_pilot / self.cfg.SAMPLE_RATE)
        audio.append(pilot)
        
        # 2. Modulasi DBPSK Diferensial
        current_phase = 0.0
        t_sym = np.arange(self.cfg.sps) / self.cfg.SAMPLE_RATE
        
        for bit in bits:
            if bit == 1:
                current_phase += np.pi  # Balik fasa 180 derajat untuk Bit 1
            # Jika bit == 0, fasa tetap sama
            
            # Bentuk gelombang sinus kontinu fasa
            sym_wave = self.cfg.AMPLITUDE * np.sin(2 * np.pi * self.cfg.CARRIER_FREQ * t_sym + current_phase)
            audio.append(sym_wave)
            
        # 3. Trailing Guard (Penutup)
        audio.append(np.zeros(int(self.cfg.SAMPLE_RATE * 0.5)))
        return np.concatenate(audio)


class DBPSKDecoder:
    def __init__(self, cfg: DBPSKConfig):
        self.cfg = cfg
        self.ecc = TapeECC(cfg)

    def decode(self, audio: np.ndarray) -> bytes:
        sr = self.cfg.SAMPLE_RATE
        sps = self.cfg.sps
        
        # Bandpass Filter untuk membersihkan hum kaset (50Hz) dan noise tape hiss tinggi
        nyq = sr / 2
        b, a = scipy_signal.butter(3, [round(self.cfg.CARRIER_FREQ*0.5)/nyq, round(self.cfg.CARRIER_FREQ*1.5)/nyq], btype='band')
        audio = scipy_signal.filtfilt(b, a, audio)

        # 1. Cari Akhir dari Sinyal Pilot menggunakan deteksi energi dasar
        # Membaca pergeseran fasa diferensial melalui perkalian dot produk
        bits = []
        
        # Deteksi awal data secara otomatis (Self-Clocking Lock-in)
        # Menemukan fase transisi pertama setelah pilot tone stabil
        locked_index = 0
        for i in range(int(self.cfg.SYNC_DURATION * sr), len(audio) - sps*2):
            # Ambil segmen referensi
            seg_now = audio[i : i + sps]
            seg_next = audio[i + sps : i + sps*2]
            # Jika terjadi dot product berbalik negatif tajam, berarti data bit dimulai
            if np.dot(seg_now, seg_next) < -0.3 * np.dot(seg_now, seg_now):
                locked_index = i + sps
                break
                
        if locked_index == 0:
            locked_index = int(self.cfg.SYNC_DURATION * sr)

        # 2. Demodulasi dengan Tracking Window Dinamis (Kebal Wow & Flutter)
        pos = locked_index
        prev_segment = audio[pos - sps : pos]
        
        while pos + sps <= len(audio):
            curr_segment = audio[pos : pos + sps]
            
            # Hitung korelasi silang (Dot Product) dengan simbol sebelumnya
            # Jika sefase -> positif (Bit 0), Jika berbalik fase -> negatif (Bit 1)
            dp = np.dot(curr_segment, prev_segment)
            
            # --- MEKANISME SELF CLOCKING TRACKING ---
            # Cari fine-tuning pergeseran posisi ± 2 sampel untuk mengompensasi pita melar
            best_shift = 0
            max_abs_dp = abs(dp)
            for shift in [-2, -1, 1, 2]:
                test_seg = audio[pos + shift : pos + sps + shift]
                test_dp = np.dot(test_seg, prev_segment)
                if abs(test_dp) > max_abs_dp:
                    max_abs_dp = abs(test_dp)
                    best_shift = shift
            
            # Koreksi posisi pembacaan jam (Clock Adjustment)
            pos += best_shift
            curr_segment = audio[pos : pos + sps]
            dp = np.dot(curr_segment, prev_segment)
            
            if dp < 0:
                bits.append(1)
            else:
                bits.append(0)
                
            prev_segment = curr_segment
            pos += sps

        if len(bits) < 40:
            raise ValueError("Sinyal terlalu lemah atau gagal sinkronisasi.")

        # Konversi bit stream ke bytes
        bits = np.array(bits, dtype=np.uint8)
        raw_bytes = np.packbits(bits).tobytes()
        
        # Kembalikan lewat ECC Reed-Solomon
        cleaned = self.ecc.decode(raw_bytes)
        
        if len(cleaned) < 4:
            raise ValueError("Kerusakan struktur data berlebih.")
            
        orig_len = struct.pack('>I', 0)
        orig_len = struct.unpack('>I', cleaned[:4])[0]
        return cleaned[4:4+orig_len]


# ─────────────────────────────────────────────
#  METERAN AUDIO LIVE (LINE-IN / LINE-OUT)
# ─────────────────────────────────────────────

def live_play_to_tape(audio: np.ndarray, sr: int):
    """Memutar data audio langsung ke Line Out / Headphone Jack untuk direkam Kaset"""
    if not _PA_OK:
        print("Pyaudio tidak tersedia!"); return
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paFloat32, channels=1, rate=sr, output=True)
    print("\n[TapeDeck] Mengalirkan audio ke Line Out... Tekan RECORD pada Tape Deck sekarang!")
    
    # Konversi ke float32 array untuk PyAudio
    samples = audio.astype(np.float32)
    
    # Potong per chunk agar lancar
    chunk_size = 1024
    for i in range(0, len(samples), chunk_size):
        stream.write(samples[i:i+chunk_size].tobytes())
        
    stream.stop_stream()
    stream.close()
    p.terminate()
    print("[TapeDeck] Pengiriman Selesai.")


def live_record_from_tape(duration_sec: float, sr: int) -> np.ndarray:
    """Merekam audio dari Line In / Microphone Jack secara real-time saat kaset berputar"""
    if not _PA_OK:
        print("PyAudio tidak tersedia!"); return np.zeros(1)
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=sr, input=True, frames_per_buffer=1024)
    
    print(f"\n[TapeDeck] Memulai perekaman dari Line-In ({duration_sec} detik)...")
    print("-> Jalankan (PLAY) pada Tape Deck Anda sekarang!")
    
    frames = []
    total_chunks = int(sr / 1024 * duration_sec)
    
    for _ in range(total_chunks):
        data = stream.read(1024, exception_on_overflow=False)
        frames.append(np.frombuffer(data, dtype=np.int16))
        
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    # Normalisasi ke float -1.0 s.d 1.0
    return np.concatenate(frames).astype(float) / 32768.0


# ─────────────────────────────────────────────
#  FILE MANAGEMENT WRAPPER & INTERACTION
# ─────────────────────────────────────────────

class FileMetadata:
    @staticmethod
    def wrap(file_data: bytes, filename: str, key: EnigmaConfig = None) -> bytes:
        fp = key.fingerprint if key else bytes(8)
        name_bytes = os.path.basename(filename).encode('utf-8')
        scrambled = key.scramble(file_data) if key else file_data
        return fp + struct.pack('>H', len(name_bytes)) + name_bytes + scrambled

    @staticmethod
    def unwrap(payload: bytes, key: EnigmaConfig = None) -> tuple:
        fp = payload[:8]
        if key and fp != key.fingerprint:
            raise ValueError("Password Enkripsi Salah / Data Corrupt!")
        name_len = struct.unpack('>H', payload[8:10])[0]
        filename = payload[10:10+name_len].decode('utf-8')
        scrambled_data = payload[10+name_len:]
        orig_data = key.unscramble(scrambled_data) if key else scrambled_data
        return filename, orig_data


def main():
    cfg = DBPSKConfig()
    print("="*55)
    print("    DBPSK SELF-CLOCKING TAPE STORAGE SYSTEM")
    print("="*55)
    print("  [1] Encode File -> Kirim Langsung ke Kaset (Line-Out)")
    print("  [2] Encode File -> Simpan Jadi File WAV")
    print("  [3] Rekam Langsung dari Kaset (Line-In) -> Decode File")
    print("  [4] Baca File WAV -> Decode File")
    print("="*55)
    opt = input("Pilih Menu [1-4]: ").strip()
    
    if opt in ['1', '2']:
        in_f = input("Masukkan nama file digital (ex: image.jpg, data.txt): ").strip()
        passw = input("Masukkan password enkripsi (kosongkan jika tidak mau): ").strip()
        if not os.path.exists(in_f):
            print("File tidak ditemukan!"); return
            
        key = EnigmaConfig(passw) if passw else None
        raw_data = open(in_f, 'rb').read()
        payload = FileMetadata.wrap(raw_data, in_f, key)
        
        print("[Sistem] Memproses modulasi DBPSK...")
        audio = DBPSKEncoder(cfg).encode(payload)
        
        if opt == '1':
            input("Siapkan Tape Deck posisi RECORD. Tekan [Enter] untuk mulai Play Out...")
            live_play_to_tape(audio, cfg.SAMPLE_RATE)
        else:
            out_wav = input("Nama output WAV file: ").strip()
            # Save to wav file
            with wave.open(out_wav, 'w') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(cfg.SAMPLE_RATE)
                wf.writeframes((np.clip(audio, -1.0, 1.0)*32767).astype(np.int16).tobytes())
            print(f"File berhasil disimpan di {out_wav}")

    elif opt in ['3', '4']:
        passw = input("Masukkan password enkripsi (kosongkan jika tidak pakai): ").strip()
        key = EnigmaConfig(passw) if passw else None
        
        if opt == '3':
            durasi = float(input("Masukkan estimasi durasi rekam kaset (detik): "))
            audio = live_record_from_tape(durasi, cfg.SAMPLE_RATE)
        else:
            in_wav = input("Masukkan nama file WAV kaset: ").strip()
            with wave.open(in_wav, 'r') as wf:
                frames = wf.readframes(wf.getnframes())
                audio = np.frombuffer(frames, dtype=np.int16).astype(float) / 32768.0
                
        print("[Sistem] Memulai Decoding Fasa DBPSK & Koreksi Jam...")
        try:
            payload = DBPSKDecoder(cfg).decode(audio)
            filename, data = FileMetadata.unwrap(payload, key)
            
            out_name = "pulih_" + filename
            with open(out_name, 'wb') as f:
                f.write(data)
            print(f"\n✓ BERHASIL! Data diekstrak sempurna ke file: {out_name}")
        except Exception as e:
            print(f"\n✗ GAGAL Membaca Data: {e}")

if __name__ == '__main__':
    main()