# OFDM QAM-64 Tape Storage

Sistem enkripsi dan penyimpanan data ke kaset pita audio menggunakan modulasi **OFDM QAM-64** — teknologi yang sama dipakai di DSL dan Wi-Fi, diterapkan ke medium kaset analog.

---

## Daftar Isi

1. [Cara Kerja](#cara-kerja)
2. [Persiapan Hardware](#persiapan-hardware)
3. [Instalasi Software (Windows)](#instalasi-software-windows)
4. [Penggunaan Dasar](#penggunaan-dasar)
5. [Enkripsi dengan Key (Enigma Mode)](#enkripsi-dengan-key-enigma-mode)
6. [Tape Deck — Rekam & Putar](#tape-deck--rekam--putar)
7. [Workflow Lengkap: Simpan File ke Kaset](#workflow-lengkap-simpan-file-ke-kaset)
8. [Workflow Lengkap: Baca File dari Kaset](#workflow-lengkap-baca-file-dari-kaset)
9. [Tips Level Audio](#tips-level-audio)
10. [Troubleshooting](#troubleshooting)
11. [Referensi Teknis](#referensi-teknis)

---

## Cara Kerja

```
File apa pun (PDF, MP3, ZIP, ...)
        │
        ▼
  [Metadata wrap]  ←── nama file asli + fingerprint key
        │
        ▼
  [ECC encoding]   ←── tambah parity untuk deteksi error
        │
        ▼
  [OFDM QAM-64]   ←── modulate ke 193 subcarrier, 300–14700 Hz
        │
        ▼
   File .WAV (audio standar 44100 Hz)
        │
        ▼
  [Tape Deck Play] ←── putar ke kaset via Line Out
```

Proses decode adalah kebalikannya. Kapasitas efektif: **~424 KB/menit** per sisi kaset (~37 MB untuk kaset 90 menit).

---

## Persiapan Hardware

### Koneksi Kabel

```
                    REKAM KE KASET
┌─────────────┐   kabel 3.5mm ke RCA   ┌──────────────┐
│     PC      │ ──── Line Out (hijau) ─▶│  TAPE DECK   │
│             │                         │  AUX IN /    │
└─────────────┘                         │  LINE IN     │
                                        └──────────────┘

                   BACA DARI KASET
┌─────────────┐   kabel RCA ke 3.5mm   ┌──────────────┐
│     PC      │◀─── Line In  (biru) ── │  TAPE DECK   │
│             │                         │  LINE OUT /  │
└─────────────┘                         │  PLAY OUT    │
                                        └──────────────┘
```

### Kabel yang Dibutuhkan

| Keperluan         | Kabel                                               |
| ----------------- | --------------------------------------------------- |
| Putar ke kaset    | 3.5mm stereo (jack hijau PC) → 2× RCA (merah+putih) |
| Rekam dari kaset  | 2× RCA (merah+putih) → 3.5mm stereo (jack biru PC)  |
| Alternatif laptop | USB Audio Interface (disarankan)                    |

> **Laptop tanpa Line In?**
> Sebagian besar laptop hanya punya Mic In (pink/hitam) yang kurang ideal karena impedansi berbeda dan sering noise. Gunakan **USB Audio Interface** seperti Behringer UMC22 atau Focusrite Scarlett Solo. Hubungkan tape deck ke input RCA/TRS pada interface tersebut.

### Level Audio yang Tepat

- **Playback ke kaset**: volume output PC di 70–80%, hindari clipping
- **Record dari kaset**: level input -10 dB sampai -3 dB (jarum VU meter hampir maks tapi tidak merah)

---

## Instalasi Software (Windows)

### Langkah 1 — Install Python

1. Buka [python.org/downloads](https://python.org/downloads)
2. Download **Python 3.11** atau **3.12** (versi stabil terbaru)
3. Jalankan installer — **centang "Add Python to PATH"** sebelum klik Install

Verifikasi di Command Prompt:

```
python --version
```

Harus muncul `Python 3.11.x` atau lebih baru.

### Langkah 2 — Download Proyek

Taruh folder proyek ini di lokasi yang mudah diakses, misalnya `C:\ofdm-tape\`.

### Langkah 3 — Install Dependencies

Buka **Command Prompt** atau **PowerShell** di folder proyek:

```powershell
cd C:\ofdm-tape
pip install numpy scipy
pip install pyaudio
```

Jika `pip install pyaudio` gagal (error tentang compiler):

```powershell
pip install pipwin
pipwin install pyaudio
```

### Langkah 4 — Verifikasi Instalasi

```powershell
python ofdm_qam64.py test
```

Output yang diharapkan (di baris terakhir):

```
[Test] ✓ BERHASIL - Data match: True
```

---

## Penggunaan Dasar

Semua perintah dijalankan dari Command Prompt / PowerShell di folder proyek.

### Encode File ke WAV (tanpa key)

```powershell
python ofdm_qam64.py encode-meta INPUT_FILE OUTPUT.wav
```

Contoh:

```powershell
python ofdm_qam64.py encode-meta C:\Users\kamu\foto.jpg foto_encoded.wav
```

### Decode WAV ke File Asli (tanpa key)

```powershell
python ofdm_qam64.py decode-meta INPUT.wav .
```

Titik `.` berarti simpan file di folder saat ini. Nama file dikembalikan ke nama aslinya (`foto.jpg`).

```powershell
python ofdm_qam64.py decode-meta foto_encoded.wav C:\hasil\
```

---

## Enkripsi dengan Key (Enigma Mode)

Dengan key, file hanya bisa di-decode oleh orang yang tahu key-nya. Key yang salah langsung ditolak.

### Encode dengan Key

```powershell
python ofdm_qam64.py encode-meta dokumen.pdf dokumen.wav KUNCI_RAHASIA
```

### Decode dengan Key Benar

```powershell
python ofdm_qam64.py decode-meta dokumen.wav KUNCI_RAHASIA C:\hasil\
# → C:\hasil\dokumen.pdf berhasil dikembalikan
```

### Decode dengan Key Salah

```powershell
python ofdm_qam64.py decode-meta dokumen.wav KEY_LAIN C:\hasil\
# → ValueError: Key salah atau data corrupt — fingerprint tidak cocok. Decode dibatalkan.
```

### Cara Kerja Key

Key di-hash dengan SHA-256. Hasilnya menghasilkan:

- **Fingerprint** (8 byte): disimpan dalam header WAV, diverifikasi saat decode
- **XOR stream** (panjang = ukuran file): men-scramble seluruh isi file

Tanpa key yang benar, bahkan jika WAV berhasil di-decode dari noise, isi file tetap acak tidak bermakna.

---

## Tape Deck — Rekam & Putar

### Setting Audio Windows (wajib sebelum pertama kali)

1. Klik kanan ikon speaker di taskbar → **Sounds** → **Sound Control Panel**

2. **Tab Playback**:
   - Klik kanan perangkat yang terhubung ke tape deck → **Set as Default Device**
   - Double-click → tab **Levels** → set ke **70%**

3. **Tab Recording**:
   - Klik kanan di area kosong → **Show Disabled Devices**
   - Jika **Line In** tidak muncul, klik kanan → **Enable**
   - Klik kanan **Line In** → **Set as Default Device**
   - Double-click → tab **Levels** → set ke **80%**, pastikan tidak ada tanda "boost"

### Putar WAV ke Kaset

```powershell
python ofdm_qam64.py tapedeck play OUTPUT.wav
```

Program akan tampilkan:

```
Tekan ENTER untuk mulai playback (tahan tombol RECORD pada kaset dulu)...
```

Urutan yang benar:

1. Masukkan kaset kosong ke tape deck
2. Tekan dan **tahan tombol RECORD** di tape deck
3. Tekan **ENTER** di program

Progress bar muncul selama playback:

```
  |████████████████████████████────────────────────| 60%
```

### Rekam dari Kaset

```powershell
python ofdm_qam64.py tapedeck record hasil.wav
```

Program akan:

1. Tampilkan daftar audio input device:
   ```
   [TapeDeck] Pilih input device (dari tape deck / line-in):
     [0] Microphone Array (Realtek)
     [1] Line In (Realtek HD Audio)
     [2] USB Audio CODEC
   Device ID:
   ```
2. Masukkan nomor device yang sesuai (biasanya **Line In** atau USB Audio)
3. Tekan ENTER → program mulai mendengarkan
4. **Putar kaset** — program auto-start rekam saat sinyal terdeteksi
5. Program **auto-stop** setelah 2 detik hening di akhir recording

Selama rekam, level ditampilkan real-time:

```
  Level:  -12.3 dB | 45.2s direkam
```

---

## Workflow Lengkap: Simpan File ke Kaset

```powershell
# 1. Encode file ke WAV dengan key
python ofdm_qam64.py encode-meta "C:\Dokumen\laporan.pdf" laporan.wav PASSWORD123

# 2. Cek durasi WAV yang dihasilkan (pastikan cukup masuk di sisi kaset)
python ofdm_qam64.py analyze laporan.wav

# 3. Putar ke kaset
python ofdm_qam64.py tapedeck play laporan.wav
#    → Tekan RECORD di tape deck → Tekan ENTER
#    → Tunggu sampai selesai
#    → Hentikan rekaman di tape deck
```

---

## Workflow Lengkap: Baca File dari Kaset

```powershell
# 1. Rekam dari kaset
python ofdm_qam64.py tapedeck record rekaman.wav
#    → Pilih device Line In
#    → Tekan ENTER
#    → Putar kaset dari awal
#    → Tunggu auto-stop

# 2. (Opsional) Cek kualitas sinyal rekaman
python ofdm_qam64.py analyze rekaman.wav

# 3. Decode ke file asli
python ofdm_qam64.py decode-meta rekaman.wav PASSWORD123 "C:\Hasil\"
#    → C:\Hasil\laporan.pdf dikembalikan
```

---

## Tips Level Audio

### Masalah: BER Tinggi / Decode Gagal

BER (Byte Error Rate) > 20% artinya terlalu banyak bit error. Penyebab umum:

| Penyebab                      | Solusi                                                         |
| ----------------------------- | -------------------------------------------------------------- |
| Level rekam terlalu rendah    | Naikan volume output tape deck atau level Line In di Windows   |
| Level rekam clipping          | Turunkan level Line In Windows ke 50–60%                       |
| Kaset berkualitas rendah      | Gunakan kaset Type I (Ferric) baru, hindari kaset bekas        |
| Head kotor                    | Bersihkan head tape deck dengan cotton bud + alkohol isopropil |
| Kabel terlalu panjang / murah | Ganti kabel, hindari kabel lebih dari 2 meter                  |
| Laptop mic-in bukan line-in   | Gunakan USB Audio Interface                                    |

### Cek Level sebelum Rekam

Putar WAV di PC, buka **Sound Settings → Volume Mixer** atau gunakan software seperti Audacity untuk monitor level. Target: puncak sinyal di -6 dB sampai -3 dB, tidak pernah menyentuh 0 dB (clipping).

### Mengatur Threshold Deteksi Otomatis

Jika rekaman tidak mulai otomatis (tape terlalu pelan), edit `tape_record()` di `ofdm_qam64.py`:

```python
# Cari baris ini di fungsi tape_record, ubah threshold_db:
def tape_record(output_wav: str, sample_rate: int = 44100,
                threshold_db: float = -50.0,   # ← turunkan dari -40 ke -50
                silence_sec: float = 2.0):
```

---

## Troubleshooting

### `pip install pyaudio` gagal

```powershell
# Coba cara alternatif:
pip install pipwin
pipwin install pyaudio
```

Jika tetap gagal, download wheel manual dari:
`https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio`
Pilih versi sesuai Python dan arsitektur (cp311-win_amd64 untuk Python 3.11 64-bit).

```powershell
pip install PyAudio‑0.2.14‑cp311‑cp311‑win_amd64.whl
```

### `python` tidak dikenali di Command Prompt

Python belum di PATH. Buka kembali installer Python → **Modify** → centang **Add Python to environment variables**.

Atau jalankan dengan path penuh:

```powershell
C:\Users\kamu\AppData\Local\Programs\Python\Python311\python.exe ofdm_qam64.py test
```

### Device ID untuk Line In tidak ada di daftar

1. Buka Sound Control Panel → Recording → klik kanan → **Show Disabled Devices**
2. Klik kanan Line In → **Enable**
3. Jalankan ulang `tapedeck record`

### Decode hasil dari kaset: `orig_len ... melebihi data tersedia`

Header rusak karena noise terlalu tinggi. Langkah debug:

```powershell
# Cek visual sinyal rekaman
python ofdm_qam64.py analyze rekaman.wav
```

Jika energi di band Mid dan High sangat kecil: level rekam terlalu rendah atau head kotor. Ulangi rekam dengan level lebih tinggi.

### `ValueError: Key salah atau data corrupt`

- Pastikan key yang diketik **sama persis** (huruf besar/kecil dibedakan)
- Jika encode tanpa key, decode juga harus tanpa key: `python ofdm_qam64.py decode-meta file.wav .`

---

## Referensi Teknis

| Parameter                | Nilai                                         |
| ------------------------ | --------------------------------------------- |
| Sample rate              | 44100 Hz                                      |
| Rentang frekuensi        | 300 – 14700 Hz                                |
| Jumlah subcarrier        | 193 (192 data + 1 pilot)                      |
| Modulasi                 | QAM-64 (6 bit/simbol)                         |
| Cyclic prefix            | 12.5% dari durasi simbol                      |
| Preamble                 | Chirp sweep 300→14700 Hz + pilot 1000 Hz      |
| ECC                      | XOR-parity block (15 data + 5 parity byte)    |
| Header protection        | 3 salinan independen + majority vote per byte |
| Raw bitrate              | ~77 kbps                                      |
| Net bitrate (ECC)        | ~58 kbps                                      |
| Kapasitas per menit      | ~424 KB                                       |
| Kapasitas kaset 90 menit | ~37 MB (1 sisi)                               |

### Format File WAV Output

WAV mono, 16-bit, 44100 Hz — kompatibel dengan semua pemutar audio (Windows Media Player, VLC, Audacity, dll.).

### Struktur Payload dalam WAV

```
[header ECC copy 0 — 20 byte]
[header ECC copy 1 — 20 byte]   ← 3 salinan independen untuk majority vote
[header ECC copy 2 — 20 byte]
[data ECC — variabel]
    └── [fingerprint key  8 byte]
        [panjang nama file 2 byte]
        [nama file asli   N byte]
        [isi file XOR'd   sisa  ]
```
