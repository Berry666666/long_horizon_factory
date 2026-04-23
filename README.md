# long_horizon_factory

Synthetic data pipeline for long-horizon planning QA generation.

## What it builds

Given a small seed-domain list, the pipeline automatically produces:
- 50 cross-domain scenario topics (Topic Generator)
- A hard multi-domain question (`seed_query`)
- A detailed long-horizon planning blueprint
- Hard + soft quality inspection results

All accepted/rejected samples are appended to `output/planning_dataset.jsonl`.

## Architecture (four workshops)

1. Topic Generator (seed domain fission)
2. Task Synthesizer
3. Planning Synthesizer
4. Quality Inspector (hard rules + LLM judge)

The pipeline flow is:
- `seed_domains.yaml/.txt` -> Topic Generator -> generated scenario topics -> Task Synthesizer -> Planning Synthesizer -> Quality Inspector -> JSONL dataset

## Quick start

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Set env:
   - copy `.env.example` to `.env`
   - fill `OPENAI_API_KEY`
3. Run:
   - `python main_pipeline.py --seed-domains-file seed_domains.yaml --generated-topics-count 50 --samples-per-topic 1 --concurrency 4`

Generated topics are persisted to `output/generated_topics.txt` for audit/debug.

## Data contracts

All payloads use strict Pydantic models in `schemas.py`.

## Output schema

Each JSONL line is a `QAItem` with:
- task question (`question` + `task.seed_query`)
- planning (`planning`)
- inspection (`inspection`)
- final status (`status`)
