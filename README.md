# Exact multi-vector top-K search

Exact top-K retrieval for multi-vector (ColBERTv2) documents. It runs a threshold algorithm on per-query-vector
HNSW lists, then an exact check with compressed copies of the vectors. Recall is 100% by proof.

Best so far, exact top-10: **9.3%** (LoTTE) and **8.9%** (MS MARCO) of a linear scan's work.

- `METHOD.md`: the method in three stages, and how work is counted
- `RESULTS.md`: numbers and run times
- `DATASETS.md`: data and how to make it
- `AGENTS.md`: layout, how to run, rules (for people and coding agents)

Quick start:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/data/download.sh && scripts/data/encode.sh lotte
scripts/run_local.sh data/emb/lotte_lifestyle_dev runs/lotte
```

## Phase 0 on Nibi

Phase 0 runs this repo on mvr-bench's ArguAna embeddings (ColBERTv2, 8,674 documents, 1,210,768 vectors,
1,406 queries) and answers three questions:

- **Check A:** do the work numbers hold on this data? The whole pipeline, unchanged (`scripts/run_local.sh`).
- **Check B:** does stage 1 stop as early under ColBERT's MaxSim? `hnsw_ta.py --score maxsim` (METHOD.md §2,
  "MaxSim variant"; stage 1 only).
- **Check C:** how far apart are the exact top-k under Eq. 1 and under MaxSim? `src/exact_run.py`, evaluated with
  mvr-bench.

Choices: IVF center counts 2^10 and 2^11 (`IVF_CS=10,11`; 2^11 is about 590 vectors per center, like 2^16 on
LoTTE's 40.8M vectors). Queries are searched with their own document in the corpus, as in ArguAna; only Check C
removes it (mvr-bench's `--remove-self`). faiss and numpy come from the cluster (faiss 1.12.0, numpy 1.26.4), not
from `requirements.txt`: work is counted, not timed, but HNSW graphs can differ slightly between faiss versions.

Set these first, in every shell (they are not in git):

```bash
export SBATCH_ACCOUNT=<your Slurm account>   # sbatch reads it
MVR=~/projects/<account>/<user>              # holds mvr-bench's mvr-data/ and mvr-results/
```

**Once** (login node):

```bash
module load StdEnv/2023 gcc/12.3 cuda/12.6 python/3.11 faiss/1.12.0
python -m venv ~/envs/mvs && source ~/envs/mvs/bin/activate
pip install --no-index torch numpy==1.26.4 pandas matplotlib
git clone git@github.com:iraklis07/multi-vector-search.git ~/multi-vector-search
cd ~/multi-vector-search && git checkout phase0
python -c "import faiss, torch, pandas; print(faiss.__version__, torch.__version__)"
```

faiss is found through `PYTHONPATH`, so load the modules **before** activating the virtualenv, every time. If
`pip install --no-index` cannot find a package, stop and note which one; do not install it from PyPI.

**Convert** (login node, ArguAna is 310 MB, seconds):

```bash
cd ~/multi-vector-search
python src/prep/from_mvrbench.py --docs ~/scratch/mvr-emb/arguana/docs \
  --queries ~/scratch/mvr-emb/arguana/queries-test --out ~/scratch/mvs-emb/arguana
```

**One GPU job** with the three checks, shortest first (C, B, A), so that a time-out still leaves results. Each
check prints its run time; a check whose output exists is skipped, and `run_local.sh` resumes per step, so after a
time-out the same job can be submitted again. The time limit is a generous guess: the logs give an ETA.

```bash
mkdir -p ~/scratch/mvs-runs/arguana
sbatch --job-name=phase0 --gpus=h100:1 --cpus-per-task=16 --mem=64G --time=4:00:00 \
  --output=$HOME/scratch/mvs-runs/arguana/phase0_%j.out <<'EOF'
#!/bin/bash
module load StdEnv/2023 gcc/12.3 cuda/12.6 python/3.11 faiss/1.12.0   # before set -u: Lmod is not -u clean
source ~/envs/mvr-encode/bin/activate
set -euo pipefail
cd ~/multi-vector-search
E=~/scratch/mvs-emb/arguana; W=~/scratch/mvs-runs/arguana
mkdir -p $W/maxsim/logs
python -c "import faiss, torch; print('faiss', faiss.__version__, 'torch', torch.__version__, torch.cuda.get_device_name())"

SECONDS=0; echo "== Check C: exact top-1001, both scores"
for s in l2 maxsim; do
  [ -f $W/exact_$s.trec ] || python src/exact_run.py --emb $E --score $s --depth 1001 --out $W/exact_$s.trec
done
echo "== Check C done in ${SECONDS}s"

SECONDS=0; echo "== Check B: stage 1 with MaxSim, all queries"
[ -f $W/maxsim/hnsw.faiss ] || python src/hnsw_ta.py build --emb $E --index $W/maxsim/hnsw.faiss \
  --log $W/maxsim/logs/hnsw_build.log --score maxsim --threads 16
[ -f $W/maxsim/results/hnsw_ta/run_meta.json ] || python src/hnsw_ta.py run --emb $E --index $W/maxsim/hnsw.faiss \
  --out $W/maxsim/results/hnsw_ta --log $W/maxsim/logs/hnsw_ta.log --f 1m1024 --score maxsim --threads 16
echo "== Check B done in ${SECONDS}s"

SECONDS=0; echo "== Check A: the whole pipeline, l2, all queries"
PY=$(which python) IVF_CS=10,11 scripts/run_local.sh $E $W/l2
echo "== Check A done in ${SECONDS}s"
EOF
```

`run_local.sh` takes no thread count: inside it, `hnsw_ta.py` uses its default of 32 threads and `pq_check.py` /
`ta_state.py` use every CPU of the node, more than the 16 allocated. That can slow the CPU (faiss) steps; it does
not change the counted work. `exact_run.py` runs on the GPU and takes no `--threads`. Progress:
`$W/phase0_<job>.out`, `$W/maxsim/logs/`, and `$W/l2/logs/pipeline.log` plus one log per step.

**Then evaluate Check C** in a separate shell, with mvr-bench's `~/envs/mvr` (not `~/envs/mvs`):

```bash
R=$MVR/mvr-results; D=$MVR/mvr-data; W=~/scratch/mvs-runs/arguana
for s in l2 maxsim; do for k in 10 100 1000; do
  echo "== $s k$k"
  mvrbench-eval --run $W/exact_$s.trec --k $k --remove-self --qrels $D/arguana/qrels/test.tsv \
    --exact-run $R/exact/arguana/k$k/run.trec
done; done
```

`maxsim` must give ExactR@k ≥ 0.999 at every k (ties between duplicate ArguAna documents explain the rest:
mvr-bench's own CPU and GPU exact runs differ by 0.0004). Anything lower means the conversion or the IDs are
wrong: stop there. `l2` is the answer to Check C.

**Then** the Phase 0 tables (`~/envs/mvs`, modules loaded):

```bash
cd ~/multi-vector-search
python src/report/phase0.py --l2 ~/scratch/mvs-runs/arguana/l2 --maxsim ~/scratch/mvs-runs/arguana/maxsim
```

Paste back: the Check C evaluations, `phase0.py`'s output, the run time of each check (the `== Check … done`
lines of `phase0_<job>.out`), and the faiss and torch versions printed at setup.
