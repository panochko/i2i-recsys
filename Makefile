DATA ?= data
PY ?= python3

.PHONY: install all readme test

install:
	$(PY) -m pip install -r requirements.txt

# признаки -> обучение -> ответ: outputs/answer.csv и outputs/answer_extra.csv
all:
	$(PY) -m i2i all --data-dir $(DATA)

# подставить метрики из reports/metrics.json в README.md
readme:
	$(PY) -m i2i readme

test:
	$(PY) -m pytest -q
