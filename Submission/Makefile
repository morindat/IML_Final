.PHONY: all setup data prepare train sample figures clean

PYTHON ?= python

all: data prepare train sample figures

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m musicgen.download

prepare:
	$(PYTHON) -m musicgen.data

train:
	$(PYTHON) -m musicgen.train --runs gru_s32 gru_s64 gru_s128 mlp_s64

sample:
	$(PYTHON) -m musicgen.sampling --run gru_s64 --seeds 3 --notes 160

figures:
	$(PYTHON) -m musicgen.plots --all

clean:
	rm -rf outputs/models/*.pt outputs/metrics/* outputs/generated_midi/* outputs/figures/*
