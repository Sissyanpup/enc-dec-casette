# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OFDM Tape Storage Encoder/Decoder — stores arbitrary binary data on standard audio cassette tape using OFDM modulation. Current production version uses **QPSK + Reed-Solomon ECC** for maximum robustness on real tape. Core: `ofdm_qam64.py`; visualizer: `ofdm_qam64_visualizer.html` (served via nginx).

**Planned (see `progress.md`):** DOSBox autorun from decoded tape (LTO-style concept).

## Commands

```bash
python ofdm_qam64.py           # menu interaktif (encode/decode/tapedeck)
python ofdm_qam64.py test      # self-test non-interaktif
```

Via Docker/Make (no local deps):

```bash
make build && make test
make viz                        # visualizer di http://localhost:8080
```

Direct encode/decode via menu (pilih 1–4):

- **1** — Encode file → WAV + password
- **2** — Decode WAV → file + password
- **3** — TapeDeck: putar WAV ke kaset
- **4** — TapeDeck: rekam dari kaset ke WAV

Install deps: `pip install numpy scipy reedsolo; pip install pyaudio` (pyaudio opsional, hanya untuk tapedeck).

## Architecture

```
bytes → FileMetadata.wrap → [header×3 RS blocks] + data → ReedSolomonECC.encode
     → OFDMModulator.encode → WAV

WAV → OFDMDemodulator.decode → ReedSolomonECC.decode
    → majority vote header → FileMetadata.unwrap → bytes
```

**Key classes:**

| Class                                     | Role                                                                                                                                                                                                                                                                                            |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OFDMConfig`                              | All parameters in one place. `SUBCARRIER_SPACING=40Hz`, `FREQ_LOW=400Hz`, `FREQ_HIGH=5500Hz`, `CYCLIC_PREFIX_RATIO=0.25`, `BITS_PER_SYMBOL=2` (QPSK), `RS_DATA_LEN=100`, `RS_ECC_LEN=40`.                                                                                                       |
| `QPSKModulator`                           | Gray-coded QPSK (2 bit/subcarrier). More noise-tolerant than QAM-64.                                                                                                                                                                                                                            |
| `ReedSolomonECC`                          | Wraps `reedsolo.RSCodec`. Each 100-byte block gets 40 parity bytes → can correct up to 20 byte errors/block.                                                                                                                                                                                    |
| `OFDMModulator`                           | `encode(bytes)` → float audio. RS-encode → interleave → OFDM. Prepends chirp+pilot preamble (0.3s), training symbol, then QPSK data symbols with guard intervals every 20 symbols.                                                                                                              |
| `OFDMDemodulator`                         | `decode(audio)` → bytes. Sliding-window preamble search → channel est. → equalize → silence-detect → trim → de-interleave → RS-decode.                                                                                                                                                          |
| `interleave_bytes` / `deinterleave_bytes` | Reorder RS-encoded bytes with `INTERLEAVE_DEPTH=200` so burst errors on tape hit different RS blocks. Key invariant: decode must trim `raw_bytes` to nearest multiple of `INTERLEAVE_DEPTH` before de-interleaving (OFDM bit-padding adds ≤31 extra bytes that shift the de-interleave matrix). |
| `EnigmaConfig`                            | SHA-256 passphrase → 8-byte fingerprint + XOR stream. Wrong key → `ValueError` at `FileMetadata.unwrap`.                                                                                                                                                                                        |
| `FileMetadata`                            | `wrap()`/`unwrap()`: `[fingerprint 8B][filename_len 2B][filename][data XOR'd]`.                                                                                                                                                                                                                 |

**OFDM frame layout:**

```
[preamble 0.3s] [training symbol] [data sym 0..19] [guard 0.05s] [data sym 20..] ...
                 ↑ H_eff estimate   ↑ RS-encoded payload starts here
```

**Payload layout inside RS stream:**

```
[header_block_0 — 100B (bytes 0–3 = orig_len, rest zero-padded)]
[header_block_1 — 100B (same)]
[header_block_2 — 100B (same)]
[data — variable bytes]
```

The 3 header blocks are **independently RS-encoded** (each in its own 100-byte RS block). At decode, majority vote per byte over the 3 recovered blocks ensures the correct `orig_len` even if 1 RS block fails entirely. `OFDMModulator.HDR_BLOCK = 100` is the shared constant — do not change independently in encode vs decode.

## Known Limitations

1. **RS corrects up to 20 byte errors per block.** If tape SNR is too low, some RS blocks may fail. When a block fails, `ReedSolomonECC.decode` returns the raw corrupt data for that block rather than crashing. The header is protected by 3 independent blocks + majority vote, so it survives if at most 2 of the 3 header blocks fail beyond RS repair.

2. **Preamble sliding window is 5s per chunk.** `_detect_preamble` searches the full audio length. For very long recordings (>30 min), this can be slow since it iterates 5s chunks with preamble-length overlap.

3. **Format incompatibility with old QAM-64 version.** WAVs encoded with the old `SimpleECC + QAM-64` version cannot be decoded with this QPSK + RS version. Re-encode and re-record to tape when upgrading.

4. **`tape_record` default threshold is −40 dB.** For quiet tape output or laptop mic-in, lower to `−50` or `−55` in the `tape_record()` function signature.

5. **QPSK throughput is ~29.4 kbps net** (vs old ~58 kbps QAM-64). Lower data rate but significantly more robust on real tape.

## Reference

`contoh-projek/pyKCS_Utility.py` — Windows-only PyAudio + dB threshold + progress bar pattern; UX model for the planned autorun feature.

## Hasil dan Evaluasi

- Semua metode fsk gagal karena keterbatasan kaset pita pasaran
- Hanya KCS dengan metode CUTS berhasil dengan 1200
- Ada alternatif :
  ==================================================================== HIGH-SPEED PWM CASSETTE INTERACTION SYSTEM (NATIVE PYTHON) ==================================================================== Alternatif KCS: Jauh lebih cepat, efisien, tanpa emulator DOSBox. Menggunakan prinsip deteksi Zero-Crossing / Pulse-Width Tarbell Style. Aman dijalankan pada kecepatan 1500-2400 bps di kaset pita murah.
