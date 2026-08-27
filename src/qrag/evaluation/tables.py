"""Table builders (re-export layer for paper tables)."""

from qrag.evaluation.reports import (
    build_ablation_rows,
    build_combined_summary_rows,
    build_generation_comparison_rows,
    build_hotpot_support_rows,
    build_retrieval_comparison_rows,
    build_runtime_rows,
    export_report_bundle,
    write_qualitative_bundle,
    write_table_bundle,
)

__all__ = [
    "build_ablation_rows",
    "build_combined_summary_rows",
    "build_generation_comparison_rows",
    "build_hotpot_support_rows",
    "build_retrieval_comparison_rows",
    "build_runtime_rows",
    "export_report_bundle",
    "write_qualitative_bundle",
    "write_table_bundle",
]
