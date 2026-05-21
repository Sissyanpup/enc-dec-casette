import numpy as np
import struct, sys, os, math, wave, hashlib
from scipy import signal as scipy_signal

try:
    from reedsolo import RSCodec, ReedSolomonError
    _RS_OK = True
except ImportError:
    print("[Warning] reedsolo tidak ada → ECC nonaktif. pip install reedsolo")
    _RS_OK = False

try:
    import pyaudio
    _PA_OK = True
except ImportError:
    _PA_OK = False


# ─────────────────────────────────────────────
#  KONFIGURASI
# ─────────────────────────────────────────────

class FSK8Config:
    SAMPLE_RATE = 44100
    
    # RENTANG BARU: Jauh lebih bersahabat dengan pita kaset (KCS-Inspired)
    # Frekuensi rendah memberikan jumlah siklus yang seimbang dan aman dari high-frequency roll-off
    FREQS = {0: 600,  1: 900,  2: 1200, 3: 1500,
             4: 1800, 5: 2100, 6: 2400, 7: 2700}
    FREQ_LIST   = [600, 900, 1200, 1500, 1800, 2100, 2400, 2700]
    FREQ_TO_IDX = {v: k for k, v in FREQS.items()}
    BITS_PER_SYMBOL = 3
    
    # Kecepatan disesuaikan ke 150 Baud agar jumlah siklus frekuensi terendah (600 Hz) mencukupi
    BAUD_RATE       = 150 
    SYMBOL_DURATION = 1.0 / 150   # ~6.67 ms → sps = 294 sampel

    # Sync tone disesuaikan dengan spektrum bawah kaset
    SYNC_TONE_FREQ  = 1200
    SYNC_CHIRP_LOW  = 600
    SYNC_CHIRP_HIGH = 2700
    SYNC_DURATION   = 1.0

    MARKER_LEN      = 8
    START_SYM       = 7  # 2700 Hz
    END_SYM         = 0  # 600 Hz
    END_STREAK_NEED = 5  

    FRAME_DATA_SYMS = 100
    GUARD_DURATION  = 0.05  
    AMPLITUDE       = 0.70
    GOERTZEL_WIN    = 1 # Menggunakan 1 window penuh pada area center-sample

    RS_DATA_LEN = 50
    RS_ECC_LEN  = 14

    def __init__(self):
        self.sps = int(self.SYMBOL_DURATION * self.SAMPLE_RATE)
        ecc_r   = self.RS_DATA_LEN / (self.RS_DATA_LEN + self.RS_ECC_LEN)
        net_bps = self.BAUD_RATE * self.BITS_PER_SYMBOL * ecc_r
        cap_kb  = net_bps * 5400 / 8 / 1024
        print(f"[8-FSK Optimized] Baud={self.BAUD_RATE} | Net={net_bps:.0f} bps")
        print(f"[8-FSK Optimized] sps={self.sps} | Range={self.FREQ_LIST[0]}-{self.FREQ_LIST[-1]} Hz")


def detect_symbol(chunk: np.ndarray, cfg: FSK8Config) -> int:
    """Center-Sampling Goertzel: Hanya membaca 60% data di tengah simbol"""
    sr = cfg.SAMPLE_RATE
    sps = cfg.sps
    energy = {idx: 0.0 for idx in cfg.FREQS}
    
    # Potong margin 20% di awal dan 20% di akhir untuk membuang distorsi transisi fase
    margin = int(sps * 0.20)
    center_chunk = chunk[margin:sps - margin]
    
    if len(center_chunk) < 20: 
        return 0
        
    for idx, freq in cfg.FREQS.items():
        energy[idx] = goertzel(center_chunk, freq, sr)
            
    return max(energy, key=energy.get)

# ─────────────────────────────────────────────
#  GRAY CODING (bit-stream level)
# ─────────────────────────────────────────────

def gray_enc(bits: np.ndarray) -> np.ndarray:
    """XOR setiap bit dengan bit sebelumnya."""
    out = bits.copy(); out[1:] = bits[1:] ^ bits[:-1]; return out

def gray_dec(bits: np.ndarray) -> np.ndarray:
    """Decode Gray stream: XOR kumulatif."""
    out = bits.copy()
    for i in range(1, len(bits)): out[i] = out[i-1] ^ bits[i]
    return out


# ─────────────────────────────────────────────
#  REED-SOLOMON + INTERLEAVING
# ─────────────────────────────────────────────

INTERLEAVE_DEPTH = 16

class TapeECC:
    def __init__(self, cfg: FSK8Config):
        self.cfg = cfg
        self.rsc = RSCodec(cfg.RS_ECC_LEN) if _RS_OK else None

    def encode(self, data: bytes) -> bytes:
        if not self.rsc: return data
        stride = self.cfg.RS_DATA_LEN
        pad    = (-len(data)) % stride
        data  += bytes(pad)
        out    = bytearray()
        for i in range(0, len(data), stride):
            out.extend(self.rsc.encode(data[i:i+stride]))
        return self._il(bytes(out))

    def decode(self, data: bytes) -> bytes:
        if not self.rsc: return data
        data   = self._dil(data)
        stride = self.cfg.RS_DATA_LEN + self.cfg.RS_ECC_LEN
        out    = bytearray()
        fixed  = corrupt = 0
        for i in range(0, len(data), stride):
            chunk = data[i:i+stride]
            if len(chunk) < stride: continue
            try:
                decoded, _, _ = self.rsc.decode(chunk)
                out.extend(decoded); fixed += 1
            except ReedSolomonError:
                out.extend(chunk[:self.cfg.RS_DATA_LEN]); corrupt += 1
        if corrupt: print(f"[ECC] ⚠ {corrupt}/{fixed+corrupt} blok melebihi RS")
        if fixed:   print(f"[ECC] ✓ {fixed}/{fixed+corrupt} blok dipulihkan")
        return bytes(out)

    def _il(self, data: bytes) -> bytes:
        D=INTERLEAVE_DEPTH; n=len(data); p=(-n)%D
        a=np.zeros(n+p,dtype=np.uint8); a[:n]=np.frombuffer(data,dtype=np.uint8)
        return a.reshape(D,(n+p)//D).T.flatten().tobytes()

    def _dil(self, data: bytes) -> bytes:
        D=INTERLEAVE_DEPTH; n=len(data); p=(-n)%D
        a=np.zeros(n+p,dtype=np.uint8); a[:n]=np.frombuffer(data,dtype=np.uint8)
        return a.reshape((n+p)//D,D).T.flatten().tobytes()


# ─────────────────────────────────────────────
#  GOERTZEL DETECTOR
# ─────────────────────────────────────────────

def goertzel(samples: np.ndarray, freq: float, sr: float) -> float:
    N=len(samples); k=round(N*freq/sr); om=2*np.pi*k/N; co=2*np.cos(om)
    s1=s2=0.0
    for s in samples:
        s0=float(s)+co*s1-s2; s2=s1; s1=s0
    return (s2*s2+s1*s1-co*s1*s2)/(N*N)


def detect_symbol(chunk: np.ndarray, cfg: FSK8Config) -> int:
    """Goertzel averaging: N sub-window untuk akurasi lebih baik."""
    sr=cfg.SAMPLE_RATE; sps=cfg.sps; N=cfg.GOERTZEL_WIN
    energy={idx:0.0 for idx in cfg.FREQS}
    step=sps//N
    for w in range(N):
        win=chunk[w*step:min(w*step+sps,len(chunk))]
        if len(win)<20: continue
        for idx,freq in cfg.FREQS.items():
            energy[idx]+=goertzel(win,freq,sr)
    return max(energy, key=energy.get)


# ─────────────────────────────────────────────
#  TONE GENERATOR
# ─────────────────────────────────────────────

class ToneGen:
    def __init__(self, cfg: FSK8Config):
        self.cfg = cfg
        self.current_phase = 0.0  # Menyimpan fase terakhir secara global

    def reset_phase(self):
        self.current_phase = 0.0

    def tone(self, freq: int, dur: float) -> np.ndarray:
        n = int(dur * self.cfg.SAMPLE_RATE)
        
        # Buat step fase per sampel berdasarkan frekuensi saat ini
        phase_step = 2 * np.pi * freq / self.cfg.SAMPLE_RATE
        
        # Akumulasikan fase dari posisi fase terakhir
        phases = self.current_phase + np.arange(n) * phase_step
        s = self.cfg.AMPLITUDE * np.sin(phases)
        
        # Update fase terakhir untuk simbol berikutnya (+1 step untuk sampel setelahnya)
        self.current_phase = (self.current_phase + n * phase_step) % (2 * np.pi)
        
        return s

    def sync(self) -> np.ndarray:
        sr = self.cfg.SAMPLE_RATE; dur = self.cfg.SYNC_DURATION
        n = int(dur * sr); t = np.linspace(0, dur, n, endpoint=False)
        pilot = np.sin(2 * np.pi * self.cfg.SYNC_TONE_FREQ * t)
        chirp = scipy_signal.chirp(t, f0=self.cfg.SYNC_CHIRP_LOW,
                                  f1=self.cfg.SYNC_CHIRP_HIGH, t1=dur, method='linear')
        s = (pilot * 0.6 + chirp * 0.4) * self.cfg.AMPLITUDE
        fl = int(0.02 * sr); s[:fl] *= np.linspace(0, 1, fl); s[-fl:] *= np.linspace(1, 0, fl)
        
        # Set fase awal generator data setelah sync agar mulus
        self.reset_phase()
        return s

# ─────────────────────────────────────────────
#  ENCODER
# ─────────────────────────────────────────────

class FSK8Encoder:
    def __init__(self, cfg: FSK8Config):
        self.cfg=cfg; self.ecc=TapeECC(cfg); self.gen=ToneGen(cfg)

    def _to_symbols(self, data: bytes) -> list:
        bits=np.unpackbits(np.frombuffer(data,dtype=np.uint8))
        bits_g=gray_enc(bits)
        pad=(-len(bits_g))%3; bits_g=np.append(bits_g,np.zeros(pad,dtype=np.uint8))
        return [(int(bits_g[i])<<2)|(int(bits_g[i+1])<<1)|int(bits_g[i+2])
                for i in range(0,len(bits_g),3)]

    def encode(self, data: bytes) -> np.ndarray:
        print(f"[Encode] Input         : {len(data):,} bytes")
        payload  = struct.pack('>I', len(data)) + data
        ecc_data = self.ecc.encode(payload)
        print(f"[Encode] Setelah ECC   : {len(ecc_data):,} bytes")
        symbols  = self._to_symbols(ecc_data)
        print(f"[Encode] Simbol 8-FSK  : {len(symbols):,} ({len(symbols)*self.cfg.SYMBOL_DURATION:.1f}s)")

        audio = [self.gen.sync()]
        
        # Start marker: MARKER_LEN × simbol START_SYM (12800 Hz)
        for _ in range(self.cfg.MARKER_LEN):
            s = self.gen.tone(self.cfg.FREQS[self.cfg.START_SYM], self.cfg.SYMBOL_DURATION)
            audio.append(s)
            
        # Data (Tanpa fade per simbol agar energi Goertzel maksimal)
        for i, val in enumerate(symbols):
            s = self.gen.tone(self.cfg.FREQS[val], self.cfg.SYMBOL_DURATION)
            audio.append(s)
            if (i + 1) % self.cfg.FRAME_DATA_SYMS == 0:
                # Guard silences menggunakan np.zeros akan memutus fase, 
                # namun karena ini per frame (100 simbol), kaset masih bisa menoleransinya.
                audio.append(np.zeros(int(self.cfg.GUARD_DURATION * self.cfg.SAMPLE_RATE)))
                self.gen.reset_phase() # Reset fase setelah silence

        # End marker: MARKER_LEN × simbol END_SYM (1600 Hz)
        for _ in range(self.cfg.MARKER_LEN):
            s = self.gen.tone(self.cfg.FREQS[self.cfg.END_SYM], self.cfg.SYMBOL_DURATION)
            audio.append(s)
            
        audio.append(np.zeros(int(0.3 * self.cfg.SAMPLE_RATE)))

        result=np.concatenate(audio)
        total=len(result)/self.cfg.SAMPLE_RATE
        print(f"[Encode] Durasi WAV    : {total:.1f}s ({total/60:.1f} menit)")
        return result


# ─────────────────────────────────────────────
#  DECODER
# ─────────────────────────────────────────────

class FSK8Decoder:
    def __init__(self, cfg: FSK8Config):
        self.cfg=cfg; self.ecc=TapeECC(cfg)

    def _find_data_start(self, audio: np.ndarray) -> int:
        sr    = self.cfg.SAMPLE_RATE
        n_pre = int(self.cfg.SYNC_DURATION * sr)
        sps   = self.cfg.sps
        fixed = n_pre + self.cfg.MARKER_LEN * sps

        if len(audio) <= fixed + int(10*sr):
            print(f"[Decode] Mode=fixed, data @ sampel {fixed}")
            return fixed

        # Sinkronisasi Onset Rekaman Fisik (Diselaraskan dengan Frekuensi Baru)
        win = int(0.05 * sr)
        step = int(0.01 * sr)
        for pos in range(0, min(len(audio)-win, int(30*sr)), step):
            chunk = audio[pos:pos+win]
            # Mencari energi pada frekuensi Start Marker (2700 Hz) dan Pilot (1200 Hz)
            e = sum(goertzel(chunk, f, sr) for f in [1200, 2700])
            if e > 1e-4:  
                onset = pos
                ds = onset + n_pre + self.cfg.MARKER_LEN * sps
                ds = max(0, min(ds, len(audio)-1))
                print(f"[Decode] Mode=search, onset={onset/sr:.2f}s, data @ sampel {ds}")
                return ds

        print(f"[Decode] Mode=fallback, data @ sampel {fixed}")
        return fixed

    def decode(self, audio: np.ndarray) -> bytes:
        print(f"[Decode] Input: {len(audio)/self.cfg.SAMPLE_RATE:.1f}s")
        sps   = self.cfg.sps
        gwin  = sps * self.cfg.GOERTZEL_WIN

        data_start = self._find_data_start(audio)
        aud        = audio[data_start:]

        # Demodulasi — berhenti saat end marker terdeteksi
        symbols   = []
        pos       = 0
        streak_0  = 0  # berapa simbol 0 (1600 Hz) berturut-turut

        while pos + sps <= len(aud):
            chunk = aud[pos:min(pos+gwin, len(aud))]
            if len(chunk) < sps: break

            sym = detect_symbol(chunk, self.cfg)
            pos += sps

            # Skip guard silence
            if sym == self.cfg.END_SYM:
                streak_0 += 1
                if streak_0 >= self.cfg.END_STREAK_NEED:
                    print(f"[Decode] End marker terdeteksi, berhenti.")
                    break
            else:
                streak_0 = 0

            symbols.append(sym)

            # Skip guard setiap FRAME_DATA_SYMS
            if len(symbols) % self.cfg.FRAME_DATA_SYMS == 0:
                pos += int(self.cfg.GUARD_DURATION * self.cfg.SAMPLE_RATE)

        print(f"[Decode] Simbol data: {len(symbols):,}")

        # Simbol → bits → Gray decode
        bits=[]
        for val in symbols:
            bits.append((val>>2)&1); bits.append((val>>1)&1); bits.append(val&1)
        bits=np.array(bits,dtype=np.uint8)
        bits=gray_dec(bits)
        pad=(-len(bits))%8; bits=np.append(bits,np.zeros(pad,dtype=np.uint8))
        raw=np.packbits(bits).tobytes()

        # ECC decode
        print("[Decode] Reed-Solomon recovery...")
        cleaned = self.ecc.decode(raw)

        # Header
        if len(cleaned) < 4:
            raise ValueError("Data terlalu pendek — sync meleset?")
        orig_len = struct.unpack('>I', cleaned[:4])[0]
        payload  = cleaned[4:]
        if orig_len > len(payload):
            print(f"[Decode] ⚠ orig_len={orig_len} > {len(payload)}, trimming")
            orig_len = len(payload)
        result = payload[:orig_len]
        print(f"[Decode] Output: {len(result):,} bytes")
        return result


# ─────────────────────────────────────────────
#  SIMULASI TAPE DECK
# ─────────────────────────────────────────────

class TapeSimulator:
    PRESETS = {
        'good':   dict(snr=40, bw_lo=50,  bw_hi=13000, flutter=0.02, drop=0.0001),
        'normal': dict(snr=32, bw_lo=80,  bw_hi=12500, flutter=0.05, drop=0.0003),
        'bad':    dict(snr=24, bw_lo=120, bw_hi=11500, flutter=0.10, drop=0.001),
        'ugly':   dict(snr=18, bw_lo=200, bw_hi=10000, flutter=0.20, drop=0.003),
    }
    def __init__(self, quality: str = 'normal'):
        p=self.PRESETS.get(quality, self.PRESETS['normal'])
        self.snr=p['snr']; self.bw_lo=p['bw_lo']; self.bw_hi=p['bw_hi']
        self.flutter=p['flutter']; self.drop=p['drop']
        print(f"[TapeSim] '{quality}': SNR={self.snr}dB, "
              f"BW={self.bw_lo}–{self.bw_hi}Hz, flutter={self.flutter*100:.1f}%")

    def apply(self, audio: np.ndarray, sr: int = 44100) -> np.ndarray:
        r=audio.copy(); nyq=sr/2
        # Bandpass (respon tape deck)
        b,a=scipy_signal.butter(3,[self.bw_lo/nyq,self.bw_hi/nyq],btype='band')
        r=scipy_signal.filtfilt(b,a,r)
        # Wow & flutter
        t=np.arange(len(r))/sr
        fl=(1.0+self.flutter*0.01*np.sin(2*np.pi*2.3*t)
               +self.flutter*0.005*np.sin(2*np.pi*6.7*t)
               +self.flutter*0.002*np.random.randn(len(t)))
        idx=np.clip(np.cumsum(fl)/sr*sr,0,len(r)-1)
        r=np.interp(idx,np.arange(len(r)),r)
        # AWGN
        pwr=np.mean(r**2)
        r+=np.random.normal(0,np.sqrt(pwr/10**(self.snr/10)),len(r))
        # Dropout
        i=0
        while i<len(r):
            if np.random.random()<self.drop:
                dl=min(int(np.random.exponential(0.03)*sr),int(0.5*sr))
                r[i:i+dl]*=np.random.uniform(0,0.05); i+=dl
            else: i+=1
        return r


# ─────────────────────────────────────────────
#  ANALISIS SPEKTRUM
# ─────────────────────────────────────────────

def analyze_8fsk(audio: np.ndarray, cfg: FSK8Config):
    sr=cfg.SAMPLE_RATE; sps=cfg.sps
    best_e=0.0; best_pos=0
    for pos in range(0, len(audio)-sps, sps*5):
        e=sum(goertzel(audio[pos:pos+sps],f,sr) for f in cfg.FREQ_LIST)
        if e>best_e: best_e=e; best_pos=pos
    chunk=audio[best_pos:best_pos+sps]
    ecc_r=cfg.RS_DATA_LEN/(cfg.RS_DATA_LEN+cfg.RS_ECC_LEN)
    net=cfg.BAUD_RATE*3*ecc_r
    print(f"\n{'='*58}")
    print(f"  Analisis 8-FSK | Baud={cfg.BAUD_RATE} | Raw={cfg.BAUD_RATE*3} bps | Net={net:.0f} bps")
    print(f"  Durasi: {len(audio)/sr:.2f}s | Peak: {np.max(np.abs(audio)):.4f} | ~{net*5400/8/1024:.0f} KB/sisi")
    print(f"\n  Energi per frekuensi (pos terkuat={best_pos/sr:.2f}s):")
    energies={f:goertzel(chunk,f,sr) for f in cfg.FREQ_LIST}
    mx=max(energies.values()) or 1.0
    for f,e in sorted(energies.items()):
        bar=int(e/mx*28); idx=cfg.FREQ_TO_IDX[f]
        print(f"  {f:5d} Hz ({idx:03b}): {'█'*bar:<28} {e:.2e}")
    print(f"{'='*58}\n")


# ─────────────────────────────────────────────
#  WAV I/O
# ─────────────────────────────────────────────

def save_wav(fn,audio,sr=44100):
    i16=(np.clip(audio,-1,1)*32767).astype(np.int16)
    with wave.open(fn,'w') as wf:
        wf.setnchannels(1);wf.setsampwidth(2);wf.setframerate(sr);wf.writeframes(i16.tobytes())
    print(f"[WAV] {fn} ({os.path.getsize(fn)//1024} KB)")

def load_wav(fn):
    with wave.open(fn,'r') as wf:
        sr=wf.getframerate();ch=wf.getnchannels()
        a=np.frombuffer(wf.readframes(wf.getnframes()),dtype=np.int16).astype(float)/32768.0
    if ch==2: a=a[::2]
    print(f"[WAV] {fn} | {sr}Hz | {len(a)/sr:.1f}s"); return a,sr


# ─────────────────────────────────────────────
#  KEAMANAN
# ─────────────────────────────────────────────

class EnigmaConfig:
    def __init__(self,pw):
        d=hashlib.sha256(pw.encode()).digest()
        self.fingerprint=d[:8]; self._seed=int.from_bytes(d[8:16],'big')
    def scramble(self,data):
        rng=np.random.default_rng(self._seed)
        s=bytes(int(x) for x in rng.integers(0,256,len(data),dtype=np.uint8))
        return bytes(a^b for a,b in zip(data,s))
    unscramble=scramble

class FileMetadata:
    @staticmethod
    def wrap(data,fname,key=None):
        fp=key.fingerprint if key else bytes(8)
        nb=os.path.basename(fname).encode()
        raw=key.scramble(data) if key else data
        return fp+struct.pack('>H',len(nb))+nb+raw
    @staticmethod
    def unwrap(payload,key=None):
        if payload[:8]!=(key.fingerprint if key else bytes(8)):
            raise ValueError("Fingerprint mismatch! Password salah.")
        nl=struct.unpack('>H',payload[8:10])[0]
        name=payload[10:10+nl].decode()
        raw=payload[10+nl:]
        return name,(key.unscramble(raw) if key else raw)


# ─────────────────────────────────────────────
#  TAPE DECK I/O
# ─────────────────────────────────────────────

def tape_play(wav_file):
    if not _PA_OK: print("[TapeDeck] pip install pyaudio"); return
    input("  Posisikan tape deck ke RECORD, lalu tekan ENTER...")
    with wave.open(wav_file,'r') as wf:
        p=pyaudio.PyAudio()
        st=p.open(format=p.get_format_from_width(wf.getsampwidth()),
                  channels=wf.getnchannels(),rate=wf.getframerate(),output=True)
        d=wf.readframes(1024)
        while d: st.write(d); d=wf.readframes(1024)
        st.stop_stream();st.close();p.terminate()
    print("[TapeDeck] Selesai.")

def tape_record(out,sr=44100):
    if not _PA_OK: print("[TapeDeck] pip install pyaudio"); return
    p=pyaudio.PyAudio(); info=p.get_host_api_info_by_index(0)
    print("\n  Input device:")
    for i in range(info.get('deviceCount')):
        dev=p.get_device_info_by_host_api_device_index(0,i)
        if dev.get('maxInputChannels',0)>0: print(f"    [{i}] {dev['name']}")
    dev_id=int(input("  Device ID: "))
    chunk=1024; thr=-48.0; sil_n=int(3.5*sr/chunk)
    st=p.open(format=pyaudio.paInt16,channels=1,rate=sr,
              frames_per_buffer=chunk,input=True,input_device_index=dev_id)
    frames,rec,quiet=[],False,0
    input("\n  ENTER → putar kaset...")
    print("[TapeDeck] Standby...")
    try:
        while True:
            data=st.read(chunk,exception_on_overflow=False)
            n=len(data)//2; sh=struct.unpack(f'{n}h',data[:n*2])
            rms=math.sqrt(sum((s/32768)**2 for s in sh)/n) if n else 0
            db=20*math.log10(rms) if rms>1e-10 else -999
            if db>thr:
                if not rec: print(f"\n[TapeDeck] Rekam ({db:.1f}dB)..."); rec=True
                frames.append(data);quiet=0
                print(f"\r  {len(frames)*chunk/sr:.1f}s|{db:.1f}dB",end='',flush=True)
            elif rec:
                frames.append(data);quiet+=1
                if quiet>=sil_n: print(f"\n[TapeDeck] Stop."); break
            else:
                print(f"\r  Standby {db:.1f}dB",end='',flush=True)
    except KeyboardInterrupt: print("\n  Dibatalkan.")
    st.stop_stream();st.close();p.terminate()
    if not frames: return
    trim=max(0,len(frames)-sil_n)
    with wave.open(out,'wb') as wf:
        wf.setnchannels(1);wf.setsampwidth(2);wf.setframerate(sr)
        wf.writeframes(b''.join(frames[:trim] if trim else frames))
    print(f"[TapeDeck] {out}")


# ─────────────────────────────────────────────
#  SELF TEST
# ─────────────────────────────────────────────

def run_self_test():
    import tempfile
    print("\n"+"="*58+"\n  8-FSK TAPE SELF-TEST\n"+"="*58)
    cfg=FSK8Config(); enc=FSK8Encoder(cfg); dec=FSK8Decoder(cfg)
    msg=(b"Halo! Ini uji 8-FSK tape deck modern 12.8kHz. "
         b"8 frekuensi = 3 bit/simbol. Reed-Solomon + Gray coding. "
         b"400 baud | 1200 bps raw | ~618 KB per sisi kaset 90 menit.")
    print(f"\n[Test] {len(msg)} bytes: {msg[:52].decode()}...")
    audio=enc.encode(msg)
    wp=os.path.join(tempfile.gettempdir(),"test_8fsk.wav")
    save_wav(wp,audio,cfg.SAMPLE_RATE)
    analyze_8fsk(audio,cfg)

    tests=[
        ("TANPA noise",          audio.copy()),
        ("Tape 'good' SNR=40dB", TapeSimulator('good').apply(audio,cfg.SAMPLE_RATE)),
        ("Tape 'normal' SNR=32", TapeSimulator('normal').apply(audio,cfg.SAMPLE_RATE)),
        ("Tape 'bad' SNR=24",    TapeSimulator('bad').apply(audio,cfg.SAMPLE_RATE)),
    ]
    for label, na in tests:
        print(f"\n{'-'*40}\n[Test] {label}")
        try:
            rec=dec.decode(na)
            errs=sum(a!=b for a,b in zip(rec[:len(msg)],msg))
            ber=errs/len(msg)
            st='✓ OK' if ber<0.01 else '⚠ RS recover' if ber<0.10 else '✗ Gagal'
            print(f"  {st} — BER={ber*100:.1f}% ({errs}/{len(msg)} byte)")
        except Exception as e: print(f"  Error: {e}")
    print(f"\n[Test] WAV: {wp}\n"+"="*58)


# ─────────────────────────────────────────────
#  MENU INTERAKTIF
# ─────────────────────────────────────────────

def menu_encode(cfg):
    print("\n"+"-"*58)
    in_f=input("  File yang mau disimpan ke kaset  : ").strip()
    out_f=input("  Nama file output WAV             : ").strip()
    pw=input("  Password keamanan (kosong = skip): ").strip()
    if not os.path.exists(in_f): print("[Error] File tidak ditemukan!"); return
    key=EnigmaConfig(pw) if pw else None
    pl=FileMetadata.wrap(open(in_f,'rb').read(),in_f,key)
    audio=FSK8Encoder(cfg).encode(pl); save_wav(out_f,audio,cfg.SAMPLE_RATE)
    dur=len(audio)/cfg.SAMPLE_RATE
    print(f"\n  ✓ {dur:.1f}s ({dur/60:.1f} menit)"+(" | Terenkripsi" if key else ""))

def menu_decode(cfg):
    print("\n"+"-"*58)
    in_f=input("  File WAV hasil rekam kaset       : ").strip()
    pw=input("  Password keamanan (kosong = skip): ").strip()
    if not os.path.exists(in_f): print("[Error] File tidak ditemukan!"); return
    try:
        audio,_=load_wav(in_f); payload=FSK8Decoder(cfg).decode(audio)
        key=EnigmaConfig(pw) if pw else None
        fname,data=FileMetadata.unwrap(payload,key)
        open(fname,'wb').write(data)
        print(f"\n  ✓ '{fname}' ({len(data):,} bytes)")
    except Exception as e:
        print(f"\n  ✗ Gagal: {e}")
        print("  Tips: cek password, level audio, kebersihan head tape")

def menu_analyze(cfg):
    print("\n"+"-"*58)
    f=input("  File WAV: ").strip()
    if not os.path.exists(f): print("[Error] Tidak ditemukan!"); return
    audio,_=load_wav(f); analyze_8fsk(audio,cfg)

def menu_simulate(cfg):
    print("\n"+"-"*58)
    f=input("  File yang mau disimulasikan: ").strip()
    if not os.path.exists(f): print("[Error] Tidak ditemukan!"); return
    print("  [1] good  [2] normal  [3] bad  [4] ugly")
    q={'1':'good','2':'normal','3':'bad','4':'ugly'}.get(input("  Pilih: ").strip(),'normal')
    data=open(f,'rb').read(); audio=FSK8Encoder(cfg).encode(data)
    noisy=TapeSimulator(q).apply(audio,cfg.SAMPLE_RATE)
    save_wav("8fsk_clean.wav",audio,cfg.SAMPLE_RATE)
    save_wav(f"8fsk_{q}.wav",noisy,cfg.SAMPLE_RATE)
    print(f"\n  Clean: 8fsk_clean.wav  |  Noisy: 8fsk_{q}.wav")
    try:
        rec=FSK8Decoder(cfg).decode(noisy)
        errs=sum(a!=b for a,b in zip(rec[:len(data)],data)); ber=errs/len(data)
        print(f"  BER: {ber*100:.2f}% — {'✓ OK' if ber<0.01 else '⚠ RS' if ber<0.10 else '✗ Gagal'}")
    except Exception as e: print(f"  Error: {e}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    if len(sys.argv) > 1:
        cmd=sys.argv[1].lower(); cfg=FSK8Config()
        if   cmd=='test':     run_self_test()
        elif cmd=='encode':
            if len(sys.argv)<4: print("Usage: encode input.bin output.wav"); sys.exit(1)
            save_wav(sys.argv[3],FSK8Encoder(cfg).encode(open(sys.argv[2],'rb').read()),cfg.SAMPLE_RATE)
        elif cmd=='decode':
            if len(sys.argv)<4: print("Usage: decode input.wav output.bin"); sys.exit(1)
            audio,_=load_wav(sys.argv[2])
            open(sys.argv[3],'wb').write(FSK8Decoder(cfg).decode(audio))
        elif cmd=='analyze':
            audio,_=load_wav(sys.argv[2]); analyze_8fsk(audio,cfg)
        elif cmd=='simulate':
            q=sys.argv[3] if len(sys.argv)>3 else 'normal'
            data=open(sys.argv[2],'rb').read(); audio=FSK8Encoder(cfg).encode(data)
            noisy=TapeSimulator(q).apply(audio,cfg.SAMPLE_RATE)
            save_wav("8fsk_clean.wav",audio,cfg.SAMPLE_RATE)
            save_wav(f"8fsk_{q}.wav",noisy,cfg.SAMPLE_RATE)
            rec=FSK8Decoder(cfg).decode(noisy)
            errs=sum(a!=b for a,b in zip(rec[:len(data)],data))
            print(f"[Simulate] BER: {errs/len(data)*100:.2f}%")
        else: print(f"Command tidak dikenal: {cmd}")
        return

    cfg=FSK8Config()
    while True:
        print("\n"+"="*58)
        print("    8-FSK TAPE STORAGE SYSTEM v2.0")
        print("    Tape Deck 12.8 kHz | ~1.2 MB/kaset")
        print("="*58)
        print("  [1] Encode File → WAV  (simpan ke kaset)")
        print("  [2] Decode WAV  → File (pulihkan dari kaset)")
        print("  [3] TapeDeck: Putar WAV ke Kaset (Play Out)")
        print("  [4] TapeDeck: Rekam dari Kaset ke WAV (Record In)")
        print("  [5] Analisis Spektrum WAV")
        print("  [6] Simulasi Noise Tape Deck")
        print("  [7] Self-Test Internal")
        print("  [0] Keluar")
        print("="*58)
        p=input("  Pilih [0-7]: ").strip()
        if   p=='0': print("  Sampai jumpa!"); break
        elif p=='1': menu_encode(cfg)
        elif p=='2': menu_decode(cfg)
        elif p=='3':
            f=input("  File WAV: ").strip()
            if os.path.exists(f): tape_play(f)
            else: print("[Error] File tidak ditemukan!")
        elif p=='4':
            f=input("  Simpan sebagai: ").strip()
            if f: tape_record(f,cfg.SAMPLE_RATE)
        elif p=='5': menu_analyze(cfg)
        elif p=='6': menu_simulate(cfg)
        elif p=='7': run_self_test()
        else: print("  Pilihan tidak valid.")
        input("\n  Tekan ENTER untuk kembali ke menu...")

if __name__=='__main__':
    main()