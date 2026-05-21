DATA_DIR := $(shell pwd)/data

.PHONY: build test encode decode analyze viz help

build:
	docker build -t enc-dec-cli .

test: build
	docker run --rm enc-dec-cli test

encode: build
	@[ -n "$(IN)" ] && [ -n "$(OUT)" ] || (echo "Usage: make encode IN=input.bin OUT=output.wav" && exit 1)
	docker run --rm -v $(DATA_DIR):/data enc-dec-cli encode /data/$(IN) /data/$(OUT)

decode: build
	@[ -n "$(IN)" ] && [ -n "$(OUT)" ] || (echo "Usage: make decode IN=input.wav OUT=output.bin" && exit 1)
	docker run --rm -v $(DATA_DIR):/data enc-dec-cli decode /data/$(IN) /data/$(OUT)

analyze: build
	@[ -n "$(IN)" ] || (echo "Usage: make analyze IN=input.wav" && exit 1)
	docker run --rm -v $(DATA_DIR):/data enc-dec-cli analyze /data/$(IN)

viz:
	@echo "Visualizer berjalan di http://localhost:8080"
	docker compose --profile viz up -d viz

help:
	@echo "OFDM QAM-64 — Perintah yang tersedia:"
	@echo ""
	@echo "  make build                          — Build Docker image"
	@echo "  make test                           — Jalankan self-test"
	@echo "  make encode IN=file.bin OUT=out.wav — Encode file ke WAV"
	@echo "  make decode IN=out.wav  OUT=file.bin — Decode WAV ke file"
	@echo "  make analyze IN=out.wav             — Analisis spektrum WAV"
	@echo "  make viz                            — Buka visualizer di browser (port 8080)"
	@echo ""
	@echo "  File input/output diletakkan di folder ./data/"
