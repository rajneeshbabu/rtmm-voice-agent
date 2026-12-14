PY ?= python3
export PYTHONPATH := $(CURDIR)

.PHONY: setup models serve test bench bench-quick eval charts demo docker
setup:            ## install deps + models
	$(PY) -m pip install -r requirements.txt
	./scripts/download_models.sh
models:
	./scripts/download_models.sh
serve:            ## http://localhost:8765
	$(PY) -m agent.server
test:
	$(PY) -m pytest -q tests
eval:             ## Phase 1 + Phase 2 offline evaluations
	$(PY) -m bench.eval_vad
	$(PY) -m bench.eval_vision
bench-quick:      ## one 74 s simulated session
	$(PY) -m bench.run_benchmark --quick --out results/benchmark_quick.json
bench:            ## full suite (~16 min on 2 CPU cores)
	$(PY) -m bench.run_benchmark
charts:
	$(PY) -m bench.charts
demo:             ## renders demo/demo.mp4 from a recorded simulated session
	$(PY) -m demo.make_demo
docker:
	docker compose up --build
