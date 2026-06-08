# RAG Chunk Eval Demo

用于评估 RAG 系统召回 chunks 质量的离线评测示例项目。

项目提供以下能力：

- 读取 `xlsx` 格式的评测 case 文件
- 计算经典检索指标：`Recall@K`、`Precision@K`、`HitRate@K`、`MRR@K`、`NDCG@K`、`MAP@K`
- 在 `RAGAS` 可用时，计算 `IDBasedContextRecall` 和 `IDBasedContextPrecision`
- 输出 `xlsx` 格式的评测报告

## 环境要求

- Python 3.11

## 安装依赖

```bash
pip install -r requirements.txt
```

## 目录结构

```text
ragas_chunk_eval_demo/
├── README.md
├── requirements.txt
├── eval_cases.xlsx
├── ragas_chunk_eval.py
└── outputs/
```

## 输入文件格式

输入文件为 `xlsx`，默认文件名为 `eval_cases.xlsx`。  
每一行代表一条评测样本。

常用字段如下：

| 字段 | 说明 |
|---|---|
| `case_id` | 样本 ID |
| `business_type` | 业务类型 |
| `question` | 用户问题 |
| `retrieved_context_ids` | 系统召回的 chunk id 列表 |
| `gold_chunk_ids` | 人工标注的标准 chunk id 列表 |
| `retrieved_contexts` | 系统召回的 chunk 正文列表 |
| `gold_chunks` | 人工标注的标准 chunk 正文列表 |

其中以下字段需要在 Excel 单元格中以 **JSON 数组字符串** 保存：

- `retrieved_context_ids`
- `gold_chunk_ids`
- `retrieved_contexts`
- `gold_chunks`

示例：

```text
retrieved_context_ids = ["C008","C005","C003","C010","C002"]
gold_chunk_ids = ["C005","C002"]
```

## 运行方式

```bash
python ragas_chunk_eval.py --input eval_cases.xlsx --top-k 5 --output-dir outputs
```

参数说明：

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--input` | 输入 case 文件路径 | `eval_cases.xlsx` |
| `--top-k` | 评测使用的 TopK 截断值 | `5` |
| `--output-dir` | 输出目录 | `outputs` |

## 输出结果

脚本执行后会生成：

- `outputs/ragas_eval_report.xlsx`

报告中包含以下 sheet：

| Sheet | 说明 |
|---|---|
| `总体汇总` | 总体指标汇总 |
| `case` | 输入的原始 case 数据 |
| `逐条样本明细` | 每条样本的评测指标 |
| `结果解读` | 自动生成的简要结果解读 |

控制台会同时打印一份总体指标摘要。

## 指标说明

项目当前输出的经典检索指标包括：

- `Recall@K`
- `Precision@K`
- `HitRate@K`
- `MRR@K`
- `NDCG@K`
- `MAP@K`

在 `RAGAS` 依赖可用时，还会输出：

- `ragas_id_based_context_recall`
- `ragas_id_based_context_precision`

## 说明

- `gold_chunk_ids` 用于 ID 级评测，是当前项目的主评测口径。
- `gold_chunks` 主要用于补充上下文信息，并为 RAGAS 数据集构造提供文本字段。
- 如果 `RAGAS` 或其依赖导入失败，脚本会跳过 RAGAS 指标，仅输出经典检索指标。

## 常见问题

### 1. `ImportError: Import openpyxl failed`

当前 Python 环境缺少 `openpyxl`，重新安装依赖即可：

```bash
pip install -r requirements.txt
```

### 2. `No module named 'ragas'`

当前 Python 环境未安装 `ragas`，或安装依赖的解释器与执行脚本的解释器不是同一个。

建议先检查：

```bash
python -c "import sys; print(sys.executable)"
python -m pip show ragas
```

### 3. `No module named 'langchain_community.chat_models.vertexai'`

通常是 `ragas` 与 `langchain` 相关依赖版本不兼容。  
项目已在 `requirements.txt` 中固定一组可运行版本，建议在干净的 Python 3.11 环境中重新安装依赖。
