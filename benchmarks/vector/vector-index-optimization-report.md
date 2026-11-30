# Vector index build and query optimization report

Measured on 2026-12-01 (Asia/Shanghai). This report is intended as evidence for a later PR.

## Revisions and scope

- Current-stage baseline: `4044515ce3cf5b4cd240e86f39484dd7f76ab589`.
- Final retained code: `6513e892ec32929a9e3d896586ea8d7835a465f7`.
- Query/repeated-100K measurement revision: `17c323b06a5aac611f043398e30c259994b1123e`. Retained source code and the rebuilt extension hash match this measurement revision; the later PQ scheduling candidate was reverted.
- COHERE construction measurement revision: `1f1b3ed87a349767d82b78fdb00b24291a1251eb`. The subsequent scalar-query specialization does not change construction.
- Earlier build-stage baseline: `2a467b7038ca40978acbff6b2c91b1294201a65e`; use this column only for the cumulative build comparison.
- Host: macOS 26.6.2, arm64 (Apple M3 user hardware). Release build, `-O3 -DNDEBUG -march=armv8`, Python binding LTO, Python 3.10.20, NumPy 2.2.6.
- Four query/optimize threads, 8,192 MiB configured memory limit, insert batches of 512; `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=4`.
- Production changes: exact KMeans nearest-centroid selection without the redundant NaN-aware reduction, and bounded resident-only RaBitQ candidate views plus per-query ID scratch reuse.
- Index parameters, distance formulas, precision, scan limits and refinement defaults were retained. No third-party files were changed.

## Measurement boundaries

- Construction: fresh process and fresh collection for every trial; create + public Python insert conversion/native insert + flush + optimize + close. Input and Doc preparation, verification and recall calculation are excluded.
- Query: public Python `Collection.query`, one client, top-k 50, no vector output, default query parameters. Each process warms all 200 held-out queries, then executes 20 shuffled cycles (4,000 measured calls). The same persisted graph is shared by the two binaries, opened read-only.
- Seven interleaved query rounds and three interleaved build rounds; order reverses on alternate rounds. Tables use medians of process measurements, including separate per-process P50/P95/P99. QPS is measured directly over the timed loop.
- Formal timings do not overlap compilation, native tests, correctness checks or profiling. Warm-up is deliberate; OS caches were not flushed. These are warm-query results, not cold-disk or IOPS measurements.
- RSS is whole-process peak, including Python/NumPy inputs and benchmark bookkeeping; it is not algorithm-only memory.

## Inputs

- COHERE: 10,000 FP32 vectors, 768 dimensions, Cosine. Training file `cohere_train_vector_10k.zvec.vecs`, SHA-256 `403c28205f11d47f1a4e11fc4886f52cbe10dc7986cdc5f5ef8cb081e19d544d`; fixed dense offset 4295. IDs are remapped to row numbers. Queries are the first 200 rows of `cohere_test_vector_1000.new.txt`.
- Clustered synthetic data: 100,000 FP32 vectors, 128 dimensions, L2; 256 Gaussian centers plus noise 0.25, data seed 20261128; held-out query seed 20261129.
- Exact ground truth is computed from the original FP32 inputs. COHERE uses normalized dot-product ranking; the synthetic input uses squared L2. Payload, query and module hashes accompany the raw JSON. Superseded exploratory COHERE query files used a default `n=100000` metadata field; final query files record the actual 10000 rows, and construction source files always record the correct count.

## Default parameters

| Index | Build parameters | Query parameters |
| --- | --- | --- |
| Flat | FP32, no quantization | exact scan |
| HNSW | m=50, ef_construction=500 | ef=300, default refiner off |
| HNSW-RaBitQ | m=50, ef_construction=500, 7 bits, 16 centroids, auto samples | ef=300, refiner off |
| IVF | n_list=1024, n_iters=10, use_soar=false, FP32 | nprobe=10 |
| IVF-RaBitQ | nlist=1024, 7 bits, auto samples | nprobe=10 |
| DiskANN | max_degree=100, list_size=50, PQ chunks auto | list_size=300 |
| Vamana | max_degree=64, build list=100, alpha=1.2, two-pass | ef=200 |

## Final retained construction results

COHERE 10K x 768D, default index parameters, three fresh builds per binary/backend.

| Index / backend | Baseline (s) | Candidate (s) | Time reduction | Faster pairs | Peak RSS before / after (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| diskann/buffer | 36.6848 | 19.9837 | 45.53% | 3/3 | 579.45 / 579.25 |
| diskann/mmap | 25.9505 | 9.4653 | 63.53% | 3/3 | 496.44 / 496.44 |
| hnsw/buffer | 2.2661 | 2.3056 | -1.75% | 1/3 | 493.98 / 494.08 |
| hnsw/mmap | 2.3632 | 2.2037 | 6.75% | 3/3 | 491.03 / 490.81 |
| hnsw_rabitq/buffer | 2.3240 | 2.3459 | -0.94% | 1/3 | 588.06 / 587.72 |
| hnsw_rabitq/mmap | 2.1790 | 2.1978 | -0.86% | 2/3 | 583.81 / 583.78 |
| ivf/buffer | 1.9380 | 1.9594 | -1.10% | 1/3 | 565.23 / 565.39 |
| ivf/mmap | 1.9753 | 2.0410 | -3.33% | 1/3 | 563.56 / 563.48 |
| ivf_rabitq/buffer | 2.6876 | 2.5778 | 4.08% | 2/3 | 627.19 / 628.02 |
| ivf_rabitq/mmap | 2.6835 | 2.3553 | 12.23% | 3/3 | 626.52 / 628.41 |

Positive reductions mean less time; negative reductions mean longer time. Small control-case differences should be treated as noise, not separate optimizations.

## Query results on fixed graphs

| Data / backend | P50 before / after (us) | P95 before / after (us) | P99 before / after (us) | P50 reduction | QPS before / after | Faster P50 pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cluster/hnsw_rabitq/buffer | 324.90 / 268.65 | 458.56 / 341.97 | 533.18 / 382.25 | 17.31% | 2969.7 / 3646.3 | 7/7 |
| cluster/hnsw_rabitq/mmap | 232.58 / 226.96 | 306.00 / 299.01 | 350.13 / 344.84 | 2.42% | 4213.0 / 4308.2 | 7/7 |
| cohere/hnsw_rabitq/buffer | 1320.21 / 1065.42 | 1681.95 / 1377.33 | 2002.25 / 1782.84 | 19.30% | 743.2 / 892.6 | 7/7 |
| cohere/hnsw_rabitq/mmap | 1015.23 / 985.96 | 1317.20 / 1238.39 | 1817.83 / 1573.23 | 2.88% | 945.4 / 980.2 | 6/7 |

mmap is a control for the resident-page optimization. Its small differences do not establish a general mmap speedup. Per-round values, tail percentiles and every individual latency remain in `final-query/`.

## Query correctness

| Fixed graph | Recall@10 before / after | Recall@50 before / after | Ordered IDs identical |
| --- | ---: | ---: | --- |
| cluster / buffer | 90.650% / 90.650% | 93.850% / 93.850% | Yes |
| cluster / mmap | 90.300% / 90.300% | 93.980% / 93.980% | Yes |
| cohere / buffer | 98.450% / 98.450% | 98.440% / 98.440% | Yes |
| cohere / mmap | 97.900% / 97.900% | 97.880% / 97.880% | Yes |

- All 18 additional persisted API graphs matched exactly between binaries: L2/IP/Cosine x 1/7/9 bits x mmap/BufferPool. Each graph covered 16 queries, unfiltered/filtered searches, refiner off/on, vector output, cold/warm reads, and four concurrent clients.
- Native regression covers NaN/infinity, signed zero, equal distances within/across centroid blocks, trailing centers and scalar versus matrix assignments; existing FP32/FP16/integer KMeans and all three PQ code widths also pass.
- Resident views are enabled only for unfiltered searches; arbitrary filter callbacks keep the original scalar read lifetime. Resident-view regression covers duplicate IDs, multiple chunks, cross-page bytes, mmap refusal, oversize/empty refusal, cold reopen, scalar fallback, rewarming and pin release. The underlying scope tests additionally cover pressure, partial failure, stale generations and lifetimes.

## Quality of independent builds

Build randomness and thread scheduling remain unfixed. These are samples from three separately built graphs, not proof that rebuilt ANN graphs have identical recall.

| Data / index / backend / version | Recall@10 mean (range) | Recall@50 mean (range) | Builds |
| --- | ---: | ---: | ---: |
| cluster/diskann/mmap/after | 100.000% (100.000–100.000) | 100.000% (100.000–100.000) | 3 |
| cluster/diskann/mmap/before | 100.000% (100.000–100.000) | 100.000% (100.000–100.000) | 3 |
| cohere/diskann/buffer/after | 100.000% (100.000–100.000) | 99.987% (99.980–100.000) | 3 |
| cohere/diskann/buffer/before | 100.000% (100.000–100.000) | 99.980% (99.980–99.980) | 3 |
| cohere/diskann/mmap/after | 100.000% (100.000–100.000) | 99.987% (99.980–100.000) | 3 |
| cohere/diskann/mmap/before | 100.000% (100.000–100.000) | 99.993% (99.980–100.000) | 3 |
| cohere/hnsw/buffer/after | 100.000% (100.000–100.000) | 99.960% (99.960–99.960) | 3 |
| cohere/hnsw/buffer/before | 100.000% (100.000–100.000) | 99.960% (99.960–99.960) | 3 |
| cohere/hnsw/buffer/build-before | 100.000% (100.000–100.000) | 99.960% (99.960–99.960) | 3 |
| cohere/hnsw/mmap/after | 100.000% (100.000–100.000) | 99.960% (99.960–99.960) | 3 |
| cohere/hnsw/mmap/before | 100.000% (100.000–100.000) | 99.960% (99.960–99.960) | 3 |
| cohere/hnsw/mmap/build-before | 100.000% (100.000–100.000) | 99.960% (99.960–99.960) | 3 |
| cohere/hnsw_rabitq/buffer/after | 97.700% (97.200–98.500) | 98.207% (97.440–98.620) | 3 |
| cohere/hnsw_rabitq/buffer/before | 97.433% (97.100–97.800) | 98.047% (97.880–98.160) | 3 |
| cohere/hnsw_rabitq/buffer/build-before | 97.633% (96.700–98.200) | 98.207% (97.880–98.640) | 3 |
| cohere/hnsw_rabitq/mmap/after | 97.500% (96.700–98.100) | 98.207% (97.820–98.540) | 3 |
| cohere/hnsw_rabitq/mmap/before | 97.433% (96.400–98.600) | 98.033% (97.400–98.540) | 3 |
| cohere/hnsw_rabitq/mmap/build-before | 97.333% (97.000–97.900) | 98.033% (97.860–98.200) | 3 |
| cohere/ivf/buffer/after | 75.433% (74.500–76.200) | 57.747% (56.640–58.680) | 3 |
| cohere/ivf/buffer/before | 74.167% (72.900–75.400) | 57.540% (56.400–58.340) | 3 |
| cohere/ivf/mmap/after | 74.567% (72.500–75.800) | 57.460% (55.720–58.460) | 3 |
| cohere/ivf/mmap/before | 74.367% (73.500–75.200) | 57.247% (56.680–57.960) | 3 |
| cohere/ivf_rabitq/buffer/after | 75.333% (75.000–75.900) | 57.347% (56.280–57.920) | 3 |
| cohere/ivf_rabitq/buffer/before | 76.033% (73.500–78.900) | 58.093% (57.300–59.380) | 3 |
| cohere/ivf_rabitq/mmap/after | 74.367% (73.500–74.800) | 57.633% (57.320–57.980) | 3 |
| cohere/ivf_rabitq/mmap/before | 76.200% (76.000–76.300) | 57.127% (56.060–57.900) | 3 |

Quality checks use 100 held-out queries per independent build, outside construction timing. Compare current-stage `before` and `after` directly; `build-before` belongs to the earlier stage.

## Cumulative build comparison

The earlier baseline predates the retained BufferPool bulk construction and immutable source-view changes. This table reruns all three versions in this campaign; gains are not multiplied from earlier reports.

| Index / backend | Earlier baseline (s) | Current-stage baseline (s) | Candidate (s) | Cumulative time reduction |
| --- | ---: | ---: | ---: | ---: |
| hnsw/buffer | 5.7962 | 2.2661 | 2.3056 | 60.22% |
| hnsw/mmap | 2.1840 | 2.3632 | 2.2037 | -0.90% |
| hnsw_rabitq/buffer | 4.6936 | 2.3240 | 2.3459 | 50.02% |
| hnsw_rabitq/mmap | 4.5242 | 2.1790 | 2.1978 | 51.42% |

## 100K construction scale check

Default DiskANN, mmap output, 100K x 128D L2, three fresh builds per binary: **44.2309 s → 25.7027 s (41.89% less time)**. Whole-process peak RSS: 860.05 → 859.58 MiB.

## Default-index coverage

Exploratory COHERE results for seven default FP32 indexes, each in mmap/BufferPool mode, are retained in `baseline/`: Flat, IVF, IVF-RaBitQ, HNSW, HNSW-RaBitQ, DiskANN and Vamana. These establish working build/reopen/query paths and locate likely costs; single-trial baseline observations are not treated as optimization gains.

## Sparse control coverage

Sparse Flat and sparse HNSW were also checked on 10K normalized random sparse vectors (vocabulary 16384, 32 nonzeros, IP), in both storage modes. The fixed in-corpus query controls use 200 queries and exact FP32 dot-product ground truth. Single paired runs are exploratory controls and do not establish a performance gain. Raw builds, latency, recall and cross-binary ordered-ID assertions are in `sparse-coverage/`.

## Validation

- **682 native tests passed; 13 tests skipped** by existing platform/configuration guards. Exact per-target counts and raw logs: `test-counts.json`, `tests/`, `native/`, `scope-test.log`.
- Final production files pass clang-format 20 and `git diff --check`.
- Local validation is macOS arm64. Linux, Windows, Android and iOS CI, x86 ISA performance, sanitizer validation and constrained-memory end-to-end throughput are not claimed by this report.

## Candidates and stopping point

- Retained: KMeans assignment reduction; RaBitQ resident candidate views with one storage-capability dispatch, a separate scalar instantiation, bounded per-expansion pins and scalar fallback; reuse of per-query candidate IDs.
- Rejected after scale validation: inline PQ chunk training gave an additional 10K improvement (9.53 s versus 8.54 s in the component screen), but the 100K paired median was 1.55% slower, with only 1/3 pairs faster. The candidate was reverted. Its isolated trial, 10K final-candidate trials and paired scale counterexample are retained in `combined-screen/`, `inline-final/`, `inline-quality/` and `scale-component/`; none are final retained results.
- Refined before final timing: the first resident-view candidate probed unsupported storage on every expansion. An intermediate probe-once variant still carried the resident workspace in scalar queries. The final code compiles separate scalar and resident-view loops. `candidate-initial-query/` and `candidate-probed-query/` are archived and excluded from final tables.
- Diagnostic profiles are kept separately from timing results. Remaining work includes graph search/distance evaluation, RaBitQ full-bit estimates and storage/I/O costs. Further gains would need a separate kernel/layout/algorithm experiment and wider platform validation; no claim of mathematically exhausted optimization space is made.
- Sparse controls do not have the repeat count of the formal dense matrix. Other quantizers, dimensions, filters, concurrent client counts and cold-cache conditions are not exhaustively benchmarked. No universal speedup is claimed.

## Reproduction

The repository vector benchmark README describes core-level `local_builder`, `recall` and `bench` tools. This campaign measures public collection creation, flush/optimize and Python query overhead, so it uses the attached collection-level harness rather than presenting core-only times as end-to-end results.

1. Build each revision with the same Release configuration and Python environment. Run `freeze.py --repo /path/to/checkout --variant before` on the current-stage baseline, then `--variant after` on the candidate; snapshots contain an independent Python package and extension.
2. Point `ZVEC_COHERE_DIR` at the exact dataset directory above. Keep the same thread and BLAS settings.
3. Use a fresh output JSON path for every build. Retain collections for cross-binary queries.
4. Run comparisons sequentially, reversing binary order on alternate repetitions. Perform quality/profiling checks outside timing. Match every worker module SHA to `final-provenance.json` or the baseline provenance.

```bash
export ZVEC_COHERE_DIR=/path/to/cohere/data
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=4
PYTHONPATH=before/python python cohere_build.py --index diskann --mode mmap --out trial-before.json
PYTHONPATH=after/python python cohere_build.py --index diskann --mode mmap --out trial-after.json
PYTHONPATH=before/python python query.py --path trial-before.collection --index diskann --mode mmap --dataset cohere --cycles 20 --out query-before.json --quality
PYTHONPATH=after/python python query.py --path trial-before.collection --index diskann --mode mmap --dataset cohere --cycles 20 --out query-after.json --quality
```

The campaign scripts and raw command files preserve the original run paths. Use the direct worker commands above, with fresh output paths, when reproducing on another machine. Random build seeds are not serialized by this harness; rebuilt graph bytes and recall can vary.

## Evidence inventory

- `final-provenance.json`: code commit, source/module hashes and both baseline revisions.
- `current-changes.patch`, `cumulative-changes.patch`: current-stage and cumulative source/test changes.
- `final-query/`, `build-final/`, `scale-build/`: all formal timings; `build-quality/`, `api/`: separate correctness evidence.
- `profiles/`, `profiles-after/`: diagnostic stacks, with separate symbol summaries; never used as timing samples.
- `baseline/`, `screen/`, `candidate-initial-query/`, `candidate-probed-query/`, `pq-screen/`, `kmin-screen/`: exploratory or superseded samples, excluded from final comparisons.
- Native test logs retain final pass/skip counts. The early cold-reopen fixture failure was corrected by publishing a valid entry point before reopening; it was a test setup failure, not a retained production failure.
