NVCC ?= nvcc
TECTONIC ?= tectonic

.PHONY: build selftest verify figures paper

build:
	$(NVCC) -O3 -arch=native -Xcompiler -pthread -o solver_free_gpu src/solver_free_gpu.cu

selftest:
	python3 scripts/verify_free_barcodes.py --selftest

verify:
	python3 scripts/verify_external_compat.py

figures:
	python3 scripts/make_pub_figures.py

paper:
	cd paper && $(TECTONIC) manuscript.tex
