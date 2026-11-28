# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A budgeted provider batch must not silently truncate graph construction."""

import platform
import subprocess
import sys

import pytest


SUPPORTED = (
    sys.platform in ("linux", "darwin", "win32")
    and platform.machine().lower() in ("x86_64", "amd64", "arm64", "aarch64")
    and not (
        sys.platform == "win32"
        and platform.machine().lower() in ("arm64", "aarch64")
    )
)


@pytest.mark.skipif(not SUPPORTED, reason="RaBitQ is unavailable on this target")
@pytest.mark.parametrize("enable_mmap", [True, False], ids=["mmap", "buffer"])
def test_budgeted_build_keeps_early_vectors_reachable(tmp_path, enable_mmap):
    # init is process-wide. Use a fresh process to guarantee a nonzero budget
    # even if another test initialized zvec with different settings.
    program = r"""
import random
import sys
import zvec

zvec.init(memory_limit_mb=1024, query_threads=4, optimize_threads=4)
rng = random.Random(76)
centers = [[rng.gauss(0, 1) for _ in range(128)] for _ in range(16)]
vectors = [[x + rng.gauss(0, 0.15) for x in centers[i % 16]] for i in range(2048)]
schema = zvec.CollectionSchema(name="budgeted_rabitq", vectors=[
    zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, dimension=128,
        index_param=zvec.HnswRabitqIndexParam(metric_type=zvec.MetricType.L2,
            num_clusters=8, m=16, ef_construction=100))])
path = sys.argv[2]
coll = zvec.create_and_open(path=path, schema=schema,
    option=zvec.CollectionOption(enable_mmap=sys.argv[1] == "True"))

def check(collection):
    assert collection.stats.doc_count == len(vectors)
    assert collection.stats.index_completeness["v"] == 1
    for i in (0, 127, 255, 511, 1023, 1535, 2047):
        hits = collection.query(queries=zvec.Query(field_name="v", vector=vectors[i],
            param=zvec.HnswRabitqQueryParam(ef=512, is_using_refiner=True)), topk=10)
        assert hits and hits[0].id == str(i), (i, [(h.id, h.score) for h in hits])

try:
    for start in range(0, len(vectors), 256):
        statuses = coll.insert([zvec.Doc(id=str(i), vectors={"v": vectors[i]})
            for i in range(start, min(start + 256, len(vectors)))])
        assert all(s.ok() for s in statuses)
    coll.flush()
    coll.optimize(zvec.OptimizeOption(concurrency=4))
    check(coll)
finally:
    coll.close()
coll = zvec.open(path=path, option=zvec.CollectionOption(read_only=True))
try:
    check(coll)
finally:
    coll.close()
"""
    subprocess.run(
        [sys.executable, "-c", program, str(enable_mmap), str(tmp_path / "collection")],
        check=True,
        timeout=120,
    )
