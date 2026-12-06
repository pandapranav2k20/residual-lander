PY ?= python

.PHONY: install test data train vision evaluate figures firmware all

install:
	pip install -e ".[dev,mujoco]"

test:
	$(PY) -m pytest -q

data:            ## ~10 min on 2 cores: 40 scripted near-ground flights
	$(PY) scripts/collect_data.py --episodes 40

train:           ## ~1 min: PyTorch residual MLP + C header
	$(PY) scripts/train_residual.py

vision:          ## ~3 min: render 43k views, train MarkerNet, export ONNX
	$(PY) scripts/train_vision.py

evaluate:        ## ~4 min: 20 landings x 3 controllers
	$(PY) scripts/evaluate.py --episodes 20
	$(PY) scripts/evaluate.py --episodes 10 --backend mujoco
	$(PY) scripts/evaluate.py --episodes 10 --config configs/ood_payload.yaml

figures:
	$(PY) scripts/make_figures.py

firmware:
	mkdir -p build
	gcc -O2 -std=c99 -Wall -Wextra firmware/residual_mlp.c firmware/test_residual_mlp.c -lm -o build/test_mlp

all: data train vision evaluate figures test
