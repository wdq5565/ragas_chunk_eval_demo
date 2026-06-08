#!/usr/bin/env python3
"""Evaluate chunk retrieval quality with classic IR metrics and optional RAGAS metrics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import warnings
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval chunks with classic IR metrics and RAGAS ID metrics."
    )
    parser.add_argument(
        "--input",
        default="eval_cases.xlsx",
        help="Path to the input XLSX evaluation file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-K cutoff used for classic IR metrics.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory used to save the XLSX evaluation report.",
    )
    return parser.parse_args()


def parse_list_cell(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    if isinstance(value, list):
        return [str(item) for item in value]

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"List-like cell must be a JSON array string, but got: {text}"
        ) from exc

    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON array string, but got: {text}")

    return [str(item) for item in parsed]


def load_cases_xlsx(path: Path) -> list[dict[str, Any]]:
    df = pd.read_excel(path)
    if df.empty:
        raise ValueError(f"No valid samples found in {path}")

    list_fields = {
        "retrieved_context_ids",
        "gold_chunk_ids",
        "retrieved_contexts",
        "gold_chunks",
    }

    cases: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        record: dict[str, Any] = {}
        for column, value in row.to_dict().items():
            if column in list_fields:
                record[column] = parse_list_cell(value)
            elif value is None or (isinstance(value, float) and pd.isna(value)):
                record[column] = ""
            else:
                record[column] = value
        cases.append(record)
    return cases


def normalize_ids(values: list[Any] | None) -> list[str]:
    return [str(value) for value in (values or [])]


def precision_at_k(retrieved: list[str], references: set[str], k: int) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in references)
    return hits / len(top_k)


def recall_at_k(retrieved: list[str], references: set[str], k: int) -> float:
    if not references:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in references)
    return hits / len(references)


def hit_rate_at_k(retrieved: list[str], references: set[str], k: int) -> float:
    return float(any(item in references for item in retrieved[:k]))


def reciprocal_rank_at_k(retrieved: list[str], references: set[str], k: int) -> float:
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in references:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(retrieved: list[str], references: set[str], k: int) -> float:
    if not references:
        return 0.0
    top_k = retrieved[:k]
    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in references:
            hits += 1
            precision_sum += hits / rank
    denominator = min(len(references), len(top_k))
    return precision_sum / denominator if denominator else 0.0


def ndcg_at_k(retrieved: list[str], references: set[str], k: int) -> float:
    top_k = retrieved[:k]
    gains = [1.0 if item in references else 0.0 for item in top_k]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal_hits = min(len(references), len(top_k))
    ideal_gains = [1.0] * ideal_hits
    idcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(ideal_gains))
    return dcg / idcg if idcg else 0.0


def compute_case_metrics(case: dict[str, Any], top_k: int) -> dict[str, Any]:
    retrieved_ids = normalize_ids(case.get("retrieved_context_ids"))
    reference_ids = set(normalize_ids(case.get("gold_chunk_ids")))

    row: dict[str, Any] = {
        "case_id": case.get("case_id", ""),
        "business_type": case.get("business_type", ""),
        "question": case.get("question", ""),
        f"recall_at_{top_k}": round(recall_at_k(retrieved_ids, reference_ids, top_k), 6),
        f"precision_at_{top_k}": round(
            precision_at_k(retrieved_ids, reference_ids, top_k), 6
        ),
        f"hit_rate_at_{top_k}": round(
            hit_rate_at_k(retrieved_ids, reference_ids, top_k), 6
        ),
        f"mrr_at_{top_k}": round(
            reciprocal_rank_at_k(retrieved_ids, reference_ids, top_k), 6
        ),
        f"ndcg_at_{top_k}": round(ndcg_at_k(retrieved_ids, reference_ids, top_k), 6),
        f"map_at_{top_k}": round(
            average_precision_at_k(retrieved_ids, reference_ids, top_k), 6
        ),
    }
    return row


def compute_group_summary(rows: list[dict[str, Any]], metric_keys: list[str]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        group = row.get("business_type") or "UNKNOWN"
        if group not in grouped:
            grouped[group] = {metric: [] for metric in metric_keys}
        for metric in metric_keys:
            grouped[group][metric].append(float(row[metric]))

    summary: dict[str, Any] = {}
    for group, metric_values in grouped.items():
        summary[group] = {
            metric: round(statistics.mean(values), 6) if values else 0.0
            for metric, values in metric_values.items()
        }
    return summary


def run_ragas_id_metrics(
    cases: list[dict[str, Any]], top_k: int
) -> tuple[list[dict[str, Any]], dict[str, float]] | None:
    try:
        from ragas import EvaluationDataset, evaluate
        try:
            from ragas.metrics.collections import (
                IDBasedContextPrecision,
                IDBasedContextRecall,
            )
        except ImportError:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import RAGAS or one of its dependencies. "
            f"Original error: {exc}"
        ) from exc

    ragas_cases: list[dict[str, Any]] = []
    for case in cases:
        ragas_case = dict(case)
        ragas_case["retrieved_context_ids"] = normalize_ids(
            case.get("retrieved_context_ids")
        )[:top_k]
        ragas_case["reference_context_ids"] = normalize_ids(case.get("gold_chunk_ids"))
        ragas_case["reference_contexts"] = [
            str(value) for value in (case.get("gold_chunks") or [])
        ]
        ragas_cases.append(ragas_case)

    try:
        dataset = EvaluationDataset.from_list(ragas_cases)
        result = evaluate(
            dataset=dataset,
            metrics=[IDBasedContextRecall(), IDBasedContextPrecision()],
            show_progress=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "RAGAS was imported successfully, but evaluation failed. "
            f"Original error: {exc}"
        ) from exc
    df = result.to_pandas()
    records = df.to_dict(orient="records")
    summary = {
        "ragas_id_based_context_recall": round(
            float(df["id_based_context_recall"].mean()), 6
        ),
        "ragas_id_based_context_precision": round(
            float(df["id_based_context_precision"].mean()), 6
        ),
    }
    return records, summary


def merge_ragas_metrics(
    rows: list[dict[str, Any]], ragas_rows: list[dict[str, Any]] | None
) -> None:
    if not ragas_rows:
        return

    for index, row in enumerate(rows):
        ragas_row = ragas_rows[index]
        row["ragas_id_based_context_recall"] = round(
            float(ragas_row["id_based_context_recall"]), 6
        )
        row["ragas_id_based_context_precision"] = round(
            float(ragas_row["id_based_context_precision"]), 6
        )


def build_interpretation_rows(
    summary: dict[str, Any], top_k: int, ragas_error: str | None
) -> list[dict[str, str]]:
    overall = summary["overall"]
    recall = overall.get(f"recall_at_{top_k}", 0.0)
    precision = overall.get(f"precision_at_{top_k}", 0.0)
    mrr = overall.get(f"mrr_at_{top_k}", 0.0)
    ndcg = overall.get(f"ndcg_at_{top_k}", 0.0)
    sample_count = summary.get("sample_count", 0)

    rows = [
        {
            "focus": "总体结论",
            "comment": (
                f"本次共评测 {sample_count} 条样本。当前版本在 Top{top_k} 下的 "
                f"Recall={recall:.2f}，说明关键证据整体覆盖较好。"
            ),
        },
        {
            "focus": "噪声水平",
            "comment": (
                f"Precision={precision:.2f}。如果该值明显低于 0.5，通常意味着召回结果中"
                "仍混入较多无关 chunk，需要继续优化去噪或 rerank。"
            ),
        },
        {
            "focus": "排序质量",
            "comment": (
                f"MRR={mrr:.2f}，NDCG={ndcg:.2f}。这两个指标越高，说明正确证据越靠前，"
                "对生成模型越友好。"
            ),
        },
        {
            "focus": "RAGAS 状态",
            "comment": (
                "RAGAS 指标已成功计算，可与传统 IR 指标一起用于版本回归。"
                if not ragas_error
                else f"RAGAS 指标未产出，原因是：{ragas_error}"
            ),
        },
        {
            "focus": "使用建议",
            "comment": (
                "建议优先关注 Recall@K、Precision@K、MRR 等核心指标，再结合低分样本"
                "定位切块、召回或排序问题。"
            ),
        },
    ]
    return rows


def autosize_worksheet(worksheet) -> None:
    for column_cells in worksheet.columns:
        values = [str(cell.value) for cell in column_cells if cell.value is not None]
        if not values:
            continue
        width = min(max(len(value) for value in values) + 2, 60)
        worksheet.column_dimensions[column_cells[0].column_letter].width = width


def write_excel_report(
    path: Path,
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    top_k: int,
    ragas_error: str | None,
) -> None:
    overall_rows = [{"指标": "sample_count", "数值": summary["sample_count"]}]
    overall_rows.extend(
        {"指标": key, "数值": value} for key, value in summary["overall"].items()
    )
    overall_df = pd.DataFrame(overall_rows)
    case_df = pd.DataFrame(cases).copy()
    for column in [
        "retrieved_context_ids",
        "gold_chunk_ids",
        "retrieved_contexts",
        "gold_chunks",
    ]:
        if column in case_df.columns:
            case_df[column] = case_df[column].apply(
                lambda value: json.dumps(value, ensure_ascii=False)
                if isinstance(value, list)
                else value
            )
    per_case_df = pd.DataFrame(rows)
    interpretation_df = pd.DataFrame(build_interpretation_rows(summary, top_k, ragas_error))
    interpretation_df = interpretation_df.rename(
        columns={"focus": "关注点", "comment": "解读"}
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet_input_case = "case"
        sheet_overall = "总体汇总"
        sheet_case = "逐条样本明细"
        sheet_interpretation = "结果解读"

        overall_df.to_excel(writer, index=False, sheet_name=sheet_overall, startrow=1)
        case_df.to_excel(writer, index=False, sheet_name=sheet_input_case)
        per_case_df.to_excel(writer, index=False, sheet_name=sheet_case)
        interpretation_df.to_excel(writer, index=False, sheet_name=sheet_interpretation)

        overall_ws = writer.book[sheet_overall]
        overall_ws["A1"] = "总体指标"

        for worksheet in writer.book.worksheets:
            autosize_worksheet(worksheet)


def build_summary(
    rows: list[dict[str, Any]],
    metric_keys: list[str],
    ragas_summary: dict[str, float] | None,
) -> dict[str, Any]:
    overall = {
        metric: round(statistics.mean(float(row[metric]) for row in rows), 6)
        for metric in metric_keys
    }

    summary: dict[str, Any] = {
        "sample_count": len(rows),
        "overall": overall,
        "by_business_type": compute_group_summary(rows, metric_keys),
    }
    if ragas_summary:
        summary["ragas_overall"] = ragas_summary
    return summary


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases_xlsx(input_path)
    rows = [compute_case_metrics(case, args.top_k) for case in cases]

    ragas_error: str | None = None
    try:
        ragas_result = run_ragas_id_metrics(cases, args.top_k)
    except RuntimeError as exc:
        ragas_result = None
        ragas_error = str(exc)
    ragas_rows: list[dict[str, Any]] | None = None
    ragas_summary: dict[str, float] | None = None
    if ragas_result is not None:
        ragas_rows, ragas_summary = ragas_result
        merge_ragas_metrics(rows, ragas_rows)
    else:
        print(
            f"RAGAS metrics were skipped. {ragas_error or 'Unknown reason.'} "
            "Only classic IR metrics were computed."
        )

    metric_keys = [
        f"recall_at_{args.top_k}",
        f"precision_at_{args.top_k}",
        f"hit_rate_at_{args.top_k}",
        f"mrr_at_{args.top_k}",
        f"ndcg_at_{args.top_k}",
        f"map_at_{args.top_k}",
    ]
    if ragas_summary:
        metric_keys.extend(
            [
                "ragas_id_based_context_recall",
                "ragas_id_based_context_precision",
            ]
        )

    summary = build_summary(rows, metric_keys, ragas_summary)
    report_path = output_dir / "ragas_eval_report.xlsx"
    write_excel_report(
        report_path,
        cases,
        rows,
        summary,
        args.top_k,
        ragas_error,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved XLSX report to: {report_path}")


if __name__ == "__main__":
    main()
