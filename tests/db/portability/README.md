# Collection 跨平台读写验证

目标是把同一份已关闭的 Collection 从 A 复制到 B，在 B 查询和修改，再带回 A 验证并继续写入。每个执行端使用本机编译的 Zvec，交换的只有数据目录。测试从公共 C++ Collection API 进入，覆盖 manifest、主键映射、删除记录、标量列、向量索引和写入段。

## 首批验证范围

| 项目 | 范围 |
| --- | --- |
| 运行环境 | 同一版本或同一提交，64 位小端，x86_64 或 ARM64，本地文件系统 |
| 集合 | 字符串主键、一个 INT32 标量、一个 128 维稠密 VECTOR_FP32 字段 |
| 索引 | FLAT 或 HNSW（M=16，efConstruction=200，efSearch=200），MetricType::L2，QuantizeType::UNDEFINED，use_contiguous_memory=false |
| 存储 | 创建时 enable_mmap=true，普通文件映射。重开时从 manifest 恢复 |
| 交接 | 停写，检查 flush 和 close 均成功，复制完整目录，目标端在独立副本上打开 |

FLAT 做精确扫描，便于和独立计算的距离逐条对照。适合可接受全量扫描成本的数据集。128 维是首批验证范围。其他维度、量化方式和存储模式分别验收。该流程不覆盖热拷贝、共享目录并发写、未完成 WAL 恢复、跨版本降级或大端机器。

实际迁移时保留源端副本。传输要保留空目录、零字节文件和所有子目录。只读打开前若有待恢复的 WAL，先在源端正常读写打开并关闭。切勿只复制 `.proxima` 文件。迁入后首次检查前不执行重建或 `optimize`。

## 构建和运行

在各平台沿用已有的 CMake 配置，单独构建测试工具。工具不进入默认构建或安装包。

```sh
cmake --build build --config Release --target collection_portability --parallel
```

从仓库根目录使用 Python 3.12 可直接运行本地演练。脚本使用标准库，每个操作在独立的 C++ 进程中执行。默认查找 `build/bin/collection_portability`（Windows 加 `.exe`），也可用 `--probe` 指定位置。

```sh
python3 -m unittest discover -s tests/db/portability
python3 tests/db/portability/run.py local --root build/portability/loopback
```

本地报告写入上述目录的 `report.md` 和 `report.json`。四个同机用例使用不同目录执行打包、解包和回迁，结果仅填入本机所在的对角线。跨平台结果必须来自不同运行端。

手动复现单个用例时，各操作的第三个参数选择 `flat`（默认）或 `hnsw`。以下示例在本机运行。在不同平台执行时，按注释在交接点复制已关闭的完整目录。

```sh
set -eu
probe=build/bin/collection_portability
index=hnsw
work=$(mktemp -d)
for mode in create create-optimized; do
  db="$work/$mode"
  "$probe" "$mode" "$db" "$index"          # A 创建
  "$probe" check "$db" "$index"            # A 只读重开
  # A → B，向每个 B 发送独立副本
  "$probe" check "$db" "$index"            # B 只读验证
  "$probe" mutate "$db" "$index"           # B 读写验证，插入、更新和删除
  "$probe" check-changed "$db" "$index"    # B 只读重开
  # B → A，接收修改后的目录，解包到新路径
  "$probe" check-changed "$db" "$index"    # A 验证回迁数据
  "$probe" append "$db" "$index"           # A 读写验证并再插入一条
  "$probe" check-returned "$db" "$index"   # A 再次只读重开
done
```

`create` 只 flush 和 close，保留原写入段。`create-optimized` 额外执行 optimize 并检查索引完成度，覆盖已封存段和后续增量写入。首次导出后两端都不再 optimize。

工具对 1,024 条初始记录做全量 fetch，并核对 schema、主键、标量、向量、删除可见性、存储模式与有效行数。第二阶段插入 `pk_1024`、修改 `pk_1`、删除 `pk_2`，有效行数仍为 1,024。最后追加 `pk_1025` 后应为 1,025。每次校验都跑六组查询，分别带和不带标量过滤。

参考结果从固定种子独立生成，以 FP64 计算平方 L2。样本各分量为小整数除以 128，平方差的任意部分和均可由 FP32 精确表示，且检查了前十名和第十一名之间的分差。FLAT 严格比较 Top‑10 主键、顺序和分数。HNSW 验证每条命中的可见性、分数、唯一性和距离顺序，分别计算无过滤和 `category = 2` 下的 Recall@10。每组 6 次查询的 60 个名额至少命中 57 个。95% 是本测试数据集的门槛。对普通浮点数据应另外设置误差容限和同分规则，不要求跨 CPU 逐位一致。

## 三端 CI 与报告

在 GitHub Actions 中手动运行 [Index Portability](../../../.github/workflows/10-index-portability.yml)。每次只验证一个提交。Linux x64、macOS ARM64、Windows x64 各自作为源端和目标端，6 个有向组合 × 2 个索引 × 2 种初始状态，共 24 个回迁用例。Android 和 iOS 留待后续加入。

每个平台只申请一台 Runner。三个 Job 并行启动，各自在原机编译一次并依次执行 generate、cross 和 return。Linux 同时执行脚本单元测试和最终报告汇总。等待其他平台时会占用当前 Runner。

| 阶段 | 每个运行端的工作 | Actions 产物 |
| --- | --- | --- |
| generate | 各生成并只读验证 4 份集合 | `a<attempt>-data-generate-<host>` |
| cross | 下载另两端生成的集合，分别验证、修改、重开 | `a<attempt>-data-cross-<host>`，每端 8 条结果 |
| return | 验证两端返回的修改，追加数据后重开 | `a<attempt>-data-return-<host>`，每端 8 条结果 |
| report | Linux 收齐回迁结果，逐条核对 24 个用例并发布 Job Summary | `a<attempt>-index-portability-report`，含 Markdown 和 JSON |

每端先上传本阶段产物，再用 GitHub CLI 读取同一次运行的其他平台产物。首次等待最多 90 分钟，涵盖排队和编译，后续每个阶段最多等 15 分钟。对已结束且没有对应产物的任务提前结束等待，刚成功的任务额外轮询一次。其他端继续验证可用方向，缺失项会阻止汇总通过。

每份集合用 tar.gz 保留空目录和零字节文件，清单位于集合之外。每次解包到新的本地临时目录后核对相对路径和文件 SHA-256，只读打开前后再核对一次。修改后重新计算清单。不同机器独立构建的索引无须哈希一致。

### 只重跑失败的 Job

在原运行中选择 **Re-run failed jobs**，或使用 `gh run rerun <run-id> --failed`。GitHub 负责调度未成功的 Job，脚本从上一次可用的报告中筛选已通过的完整往返用例，跳过它们的生成、迁入和回迁任务。若某份原始集合仍有其他待测目标，源端仍需提供这份集合。

例如 Linux 和 Windows 已完成双向 8 项、macOS 未获分配时，三端仍须申请 Runner 执行余下 16 项。Linux 和 Windows 先等 macOS 获得 Runner，确认后再下载构建依赖、编译并各自执行与 macOS 相关的 4 次迁入和 4 次回迁。若 macOS 仍未获分配，两端跳过编译，报告保留 8 项已通过、16 项缺测，新增通过为 0，CI 仍判为未完成。等候期间仍占用两端的 Runner。

需要另起一次运行时，手动触发可将 `resume_from` 填为 `运行编号/轮次`，例如 `123456/2`。仅接受同一仓库、同一工作流、同一被测提交的已结束运行。只从指定报告读取已通过的完整用例，不跨运行下载集合。留空并启动新运行可全量验证。原运行的 **Re-run all jobs** 仍会复用已通过的用例。

- 用 Actions 的执行时间定位本轮沿用的成功 Job，精确读取它实际执行的轮次。仍在排队或运行的 Job 只接受本轮上传的产物。
- 重跑端从本次运行恢复已通过的原始集合及沿用端已经验证过的修改，重新执行其余跨端修改和本机回迁。每个阶段核对运行编号、提交、方向、索引、状态与命令记录。后两阶段用 `input_sha256` 绑定上一阶段的 JSON（含集合清单），汇总时再校验整条链。
- 报告中 `PASS (reused)` 标出复用项，运行编号和 `a1`、`a2` 标记指向各阶段实际执行的来源。JSON 中的 `reused_passes`、`planned_this_attempt`、`new_passes` 分别记录复用、计划补跑和新增通过数。只有与当前矩阵一致且三个阶段的记录和输入链都通过校验的完整用例才能复用。若指定的报告失效或输入链不匹配，启动新运行并留空 `resume_from`。

### 如何读报告

- 矩阵行是初始创建端 A，列是修改端 B。每格两项，分别对应 writing 和 optimized。通过要求完成 A → B → A 的全部操作。
- 按用例查看源端、迁入后、修改后、回迁后、最后一次追加后的有效行数与索引完成度。HNSW 仅 flush 时可能仍由写入段提供查询，已建图的兼容性要看 optimized。增量写入后完成度可低于 100%。
- Markdown 展示各次测量中最低的普通和过滤 Recall@10。JSON 的 `cases[].phases[].commands[]` 包含每次命令的操作顺序、退出码、耗时、校验行数、索引完成度、两组命中数和只读检查结果。失败时查看首个失败阶段及最后执行的操作。
- 按阶段记录 Runner 名称、编译器、系统页大小、映射分配粒度和 CPU 能力。CPU 能力只说明运行环境。特定 SIMD 内核是否实际执行需另做验证。
- `FAIL` 表示校验未通过，`ERROR` 表示进程异常、超时或产物错误，`MISSING` 表示缺失或被上游阻断。失败用例不阻断其他用例，最终由 report 对所有必测项判定。上游构建失败时还要查看对应构建日志。
