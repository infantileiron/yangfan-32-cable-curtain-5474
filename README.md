# 缆幕展陈·悬挂织幕张力预调

为缩比展幕找到能达到目标垂量的台架档位，生成逐档试调卡。

缆幕展陈打样组 · 6 人，每周为室内装置制作小型织幕台架标样。美术组交尺幅和目标垂量，台架工按过往的力计和垂尺读数逐幅试，遇到限力夹具就缩短试样跨距重挂。

- 张力增加后的垂量下降先快后慢，线性外推会跳过低力可用档。
- 不同张力上限的台架共用试单，容易把不可操作的档位发给试条工。
- 只有目标垂量没有逐档停止口径，工人之间重测结果难比较。

**上游** 接收缩比标样的跨度、面密度、卷边、布种、实测张力与垂量及待调目标和台架限力。

**下游** 台架工按试调卡至多升到建议档，观察实测垂量进入目标带后停止；改跨与补曲线样件转美术组。

## 业务接口

| 模块 | 接口 |
|---|---|
| 台架张力批 | `GET /api/datasets` 查询，`POST /api/datasets` 按内容哈希登记 CSV |
| 织幕预调单 | `POST /api/runs` 提交异步计算，`GET /api/runs/{id}` 读取状态、结果和指标 |
| 试调张力档 | `GET /api/domain/curtain-trial/{run_id}` 提供下游结构化数据，`GET /api/runs/{id}/csv` 导出明细 |
| 试条试调卡 | `POST /api/runs/{id}/review` 复核签发，`GET /api/runs/{id}/handoff.csv` 导出已签发项目 |
| 曲线试比 | `POST /api/curve-trials` 提交候选曲线与现行样条的分段试比，`GET /api/curve-trials/{id}` 查询换用结论与各段依据，`POST /api/curve-trials/{id}/resume` 续跑未算完区间，`GET /api/curve-trials/{id}/segments` 只读分段依据 |
| 审计 | `GET /api/audit` 读取导入、计算、签发、退回记录 |

## 模型与输入

**三次 B 样条变换、岭回归与张力档位反求**

对台架实测张力做 6 个等距节点的三次 B 样条展开，拼入跨度、布重、卷边与布种编码。以训练集标准化和 α=0.15 的岭回归估算垂量。独立留出比较相同条件下的线性张力基线，并取绝对残差 P90。待调扫描台架限值和训练范围内每 0.5 N 一档，取预测垂量上下各加 P90 后仍落入目标带的最小档位。

| CSV 字段 | 含义 | 格式 |
|---|---|---|
| `sample_id` | 台架标样编号 | text |
| `split` | 记录用途 | 训练 / 留出 / 待调 |
| `exhibit` | 幕条标样 | text |
| `fabric` | 布种 | 细绢 / 仿麻 / 短绒 |
| `span_cm` | 横向跨度（cm） | 15–120 |
| `cloth_g_m2` | 布重（g/m²） | 40–500 |
| `edge_fold_cm` | 卷边尺寸（cm） | 0–12 |
| `trial_tension_n` | 实测张力（N） | 1–25 · 可空 |
| `measured_drop_mm` | 垂尺垂量（mm） | 1–120 · 可空 |
| `target_drop_mm` | 美术目标垂量（mm） | 3–100 · 可空 |
| `rack_limit_n` | 缩比台架限张力（N） | 1–25 · 可空 |

运行参数 `drop_tolerance_mm` 默认 2，范围 0.5–8。目标值两侧允许的偏差，须同时容纳留出误差 P90。

数据不足或输入口径不成立时，任务返回 `failed` 及诊断信息。演示使用固定种子；可用数据版本 SHA-256、运行参数与依赖版本复现。

## 候选曲线试比（换用裁决）

想把一条候选曲线与现行三次 B 样条放在同一口径下试比时，使用曲线试比单。核心实现位于 `backend/src/business/curve_compare.py`（纯计算、可离线单测），持久化与续跑位于 `backend/src/services/curve_trials.py`，接口位于 `backend/src/routes/curve_trials.py`。

**裁决口径（与业务约定逐条对应）**

1. 两条曲线用**同一数据版本的同批训练读数**（CSV `split=训练`）拟合；现行曲线就是线上 `DropCurve`（6 等距节点三次 B 样条 + 标准化岭回归 α=0.15），候选支持 `exp_decay_ridge`（指数衰减张力基，默认）、`linear_ridge`（线性张力基线）、`spline_ridge`（可调节点 B 样条），也可在核心层注入任意带 `predict_rows/predict_at` 的曲线。
2. 对同一挂样（默认取跨度最接近训练中位数的训练行，可用 `reference_sample_id` 指定任意登记挂样），在训练标定范围 `[tension_min, tension_max]` 上按 `grid_points`（默认 61）加密加力扫描；候选预测垂量一旦正向回升超过 `monotonic_tolerance_mm`（默认 1e-6 mm），判为 `monotonicity_rejected`，不得换用。
3. 按请求中**预定张力区间**（`intervals`，省略时在标定范围等宽切 4 段并在落库时冻结；区间按左闭右开分配、末段右端闭合），把**同批留出读数**（`split=留出`）归入各段，分别计算两条曲线的 MAE，并保留逐条预测与绝对误差作为依据。
4. 区间内没有留出读数（空区间），或任一方在该段拟合/预测漏算、出现非有限值，该段状态标 `missing`（**缺证**），不拖垮其它段。
5. 仅当**各段证据齐全**、候选在每一段 `candidate_mae ≤ current_mae`（1e-9 mm 浮点容差内视为持平）且**至少一段严格变好**时，结论才是 `recommend_switch`（建议换用）；任一区间变差或全部持平为 `keep_current`；存在缺证段或回升检查未完成是 `insufficient_evidence`；候选回升是 `monotonicity_rejected`。响应中的 `conclusion_label` 与 `reasons` 给出中文依据，`segments[].records` 给出逐读数依据，`monotonicity.grid` 给出扫描曲线。

**中断续跑与不可变口径**

创建试比单时，训练/留出样本编号、全量行指纹（SHA-256）、区间、候选规格与单调性配置全部冻结写入 `curve_trials` / `curve_segments`。执行按区间逐段计算、逐段提交：`complete`/`missing` 是终态证据，中断时未提交的区间保持 `pending`。`POST /api/curve-trials/{id}/resume` 只拾取 `pending` 段续算，且**不接收任何批次或区间参数**；重复续跑对已完成段零重算，指纹与冻结区间保持不变。

**接口示例**（先登录拿到 `token`）

```bash
# 提交试比（同步算完返回完整结论；201）
curl -fsS http://127.0.0.1:19521/api/curve-trials \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{
    "dataset_id": "<GET /api/datasets 中的 id>",
    "label": "候选指数曲线 vs 现行样条",
    "candidate": {"kind": "exp_decay_ridge", "alpha": 0.15, "rates": [0.1, 0.2, 0.4]},
    "intervals": [{"start_n": 4, "end_n": 8}, {"start_n": 8, "end_n": 12},
                  {"start_n": 12, "end_n": 16}, {"start_n": 16, "end_n": 20}],
    "grid_points": 61
  }'

# 查询换用结论与各段依据
curl -fsS http://127.0.0.1:19521/api/curve-trials/<trial_id> -H "Authorization: Bearer $TOKEN"

# 中断后续跑（只算 pending 区间，冻结批次/区间不变）
curl -fsS -X POST http://127.0.0.1:19521/api/curve-trials/<trial_id>/resume \
  -H "Authorization: Bearer $TOKEN"

# 只看分段依据
curl -fsS http://127.0.0.1:19521/api/curve-trials/<trial_id>/segments -H "Authorization: Bearer $TOKEN"
```

路径别名 `/api/curve-comparisons`（及单数 `/api/curve-comparison`）、`/api/domain/curve-trials/{id}` 语义相同。创建与续跑仅分析员（`analyst`）可调用，登录角色均可只读。容器启动且 `SEED_DEMO=true` 时会幂等登记一条演示试比单（标签「候选指数曲线 vs 现行样条·预定四段试比（2026-11-29 班次）」，四段口径下候选两段变好、两段略差，结论为「维持现行样条」）；也可在容器内执行 `python -m scripts.seed_curve_trial` 单独重播。

本地测试：`cd backend && python -m pytest tests -q`（核心决策矩阵用桩曲线精确覆盖，API/续跑用 SQLite + TestClient + 种子数据）。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19521/healthz
```

API `http://127.0.0.1:19521`，OpenAPI 入口 `/docs`，数据库端口 `18021`（loopback）。
网关、FastAPI、计算 worker、MySQL 8、Redis 均由 Compose 管理。SQLAlchemy 负责持久化，scikit-learn/NumPy 与 SciPy 用于计算。

默认演示账号的邮箱为 `analyst@demo.local`、`reviewer@demo.local` 和 `viewer@demo.local`，统一密码 `Yangfan-demo-2026`。

| 角色 | 权限 |
|---|---|
| 分析员 `analyst` | 导入 CSV、提交计算、读取结果与导出 |
| 复核员 `reviewer` | 检查业务结果、签发或退回复核 |
| 观察员 `viewer` | 读取数据、计算、交接与审计 |

```bash
curl -fsS http://127.0.0.1:19521/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"analyst@demo.local","password":"Yangfan-demo-2026"}'
```

携带返回的 `token`，以 `Authorization: Bearer <token>` 访问业务接口。

## 演示班次

种子数据 `缆幕_缩比挂样织条_2026-11-29.csv` 的文件可从数据版本接口导出。

1. 09:00 台架工导出缆幕_缩比挂样织条_2026-11-29.csv。
2. 09:05 分析员核收 112 条训练、36 条留出、5 幅待调。
3. 09:15 输入 2 mm 目标公差，提交试调计算。
4. 09:20 检查留出误差与线性张力基线。
5. 09:30 将背投厚幕转缩跨，折返长跨转补做标样曲线。
6. 09:40 签发回廊细绢，在台架逐档测量直到垂量达标。

## 维护

- 在容器内重播 seed，执行 `docker compose exec -T backend python -m scripts.seed_demo`。同内容只登记一次。
- 本地开发可安装 `backend/requirements.txt`，进入 `backend/` 后为 API 与 worker 设置相同的数据库和 Redis 连接，再分别运行 `uvicorn src.main:app` 和 `python -m src.worker`。
- `backend/src/business` 存放数据生成、核心算法和业务交接，`models/routes/services` 管理存储、认证、任务和复核，`scripts/seed_demo.py` 与 `migrations` 负责初始化。
- `BACKEND_PORT`、`DB_PORT` 控制本机端口，`SEED_DEMO` 控制启动演示数据，`DB_PASSWORD` 和 `JWT_SECRET` 配置连接与签名。部署时使用独立签名密钥及数据库密码，并关闭演示数据。
- `Role`、`Stage`、`Decision` 位于 `src/constants/workflow.py`，用于 JWT、运行响应和复核接口。
- 停止本项目用 `docker compose down`，保留数据库与计算产物命名卷。

本项目采用 MIT 许可，详见 LICENSE。
