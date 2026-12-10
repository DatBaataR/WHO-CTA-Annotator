"""
annotate_cli.py — Command-Line Batch Annotation & Symptom Extraction Tool for WHO Datasets.

Examples:
  # Annotate with Pareto-optimal RECA + ArcheType-Gemini Hybrid routing (Column-Wise):
  python annotate_cli.py --input sample_data/cholera_sample.csv --output cholera_annotated.csv --mode reca_pareto

  # Annotate using Table-Wise ArcheType-Gemini prompt strategy:
  python annotate_cli.py --input sample_data/cholera_sample.csv --output cholera_annotated.csv --mode reca_pareto --prompt-strategy table_wise

  # Annotate on lightweight hardware using Pruned Random Forest + Hybrid routing and split Symptoms:
  python annotate_cli.py --input sample_data/hepatitis_sample.csv --output hepatitis_expanded.csv --mode rf_pareto --expand-symptoms
"""

import os
import sys
import argparse
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.hybrid_router import HybridAnnotatorEngine, HYPERPARAMETER_PRESETS
from src.symptom_pipeline import expand_symptoms_dataframe


def main():
    parser = argparse.ArgumentParser(description="Annotate epidemiological CSV tables via Hybrid RECA / RF + ArcheType-Gemini + Symptom Pipeline")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--output", "-o", type=str, required=True, help="Path to output annotated CSV file")
    parser.add_argument(
        "--mode",
        type=str,
        default="reca_pareto",
        choices=list(HYPERPARAMETER_PRESETS.keys()),
        help="Routing preset (default: reca_pareto)",
    )
    parser.add_argument("--conf-threshold", type=float, default=None, help="Override confidence threshold theta_conf")
    parser.add_argument("--ensemble-tolerance", type=int, default=None, help="Override ensemble tolerance tau_ens (1..5)")
    parser.add_argument(
        "--prompt-strategy",
        type=str,
        default="column_wise",
        choices=["column_wise", "table_wise"],
        help="ArcheType-Gemini prompting strategy for escalated columns: 'column_wise' (default) or 'table_wise'",
    )
    parser.add_argument("--llm-model", type=str, default=None, help="Exact Gemini model ID (default: GEMINI_MODEL from .env or gemini-4-argon)")
    parser.add_argument("--thinking-level", type=str, default="medium", help="Gemini thinking level: minimal, low, medium, high, none (default: medium)")
    parser.add_argument("--expand-symptoms", action="store_true", help="Automatically expand any column predicted as 'Symptoms' into boolean symptom columns (in place)")
    parser.add_argument("--api-key", type=str, default=None, help="Optional Google Gemini API key (defaults to GOOGLE_API_KEY in .env)")
    args = parser.parse_args()

    df = pd.read_csv(args.input, dtype=str)
    engine = HybridAnnotatorEngine(base_dir=BASE_DIR)
    table_name = os.path.splitext(os.path.basename(args.input))[0]

    model_display = args.llm_model or engine.get_hardware_status().get("default_llm_model", "gemini-4-argon")
    print(f"Running annotation on '{args.input}' ({len(df)} rows, {len(df.columns)} columns) with mode='{args.mode}', prompt_strategy='{args.prompt_strategy}', llm_model='{model_display}'...")
    res = engine.annotate_dataframe(
        df,
        mode=args.mode,
        conf_threshold=args.conf_threshold,
        ensemble_tolerance=args.ensemble_tolerance,
        api_key=args.api_key,
        llm_model=args.llm_model,
        prompt_strategy=args.prompt_strategy,
        thinking_level=args.thinking_level,
        table_name=table_name,
    )

    if res["fallback_notice"]:
        print(f"[Notice] {res['fallback_notice']}")
    if res.get("llm_error_notice"):
        print(f"[Gemini Warning] {res['llm_error_notice']}")

    print(f"\n{'#':<4} | {'Original Header':<32} | {'Predicted Class':<26} | {'Conf':<6} | {'Route'}")
    print("-" * 98)
    new_headers = []
    for c in res["columns"]:
        print(
            f"{c['col_index']+1:<4} | {c['original_header'][:30]:<32} | "
            f"{c['predicted_label']:<26} | {c['confidence']*100:>4.0f}%  | {c['routed_to']}"
        )
        new_headers.append(c["predicted_label"])

    out_df = df.copy()
    out_df.columns = new_headers

    if args.expand_symptoms:
        # Expand all columns predicted as 'Symptoms' in-place (right-to-left to preserve indices)
        sym_positions = [i for i, h in enumerate(out_df.columns) if str(h).strip() == "Symptoms"]
        for pos in reversed(sym_positions):
            print(f"\n[Symptom Pipeline] Expanding 'Symptoms' column at position #{pos + 1} into boolean symptom columns in-place...")
            out_df = expand_symptoms_dataframe(out_df, target_col_index=pos, drop_original=True, base_dir=BASE_DIR)
        if sym_positions:
            sym_cols = [col for col in out_df.columns if str(col).startswith("symptom:")]
            print(f"[Symptom Pipeline] Generated {len(sym_cols)} boolean symptom columns: {sym_cols}")

    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved annotated CSV to: {args.output}")


if __name__ == "__main__":
    main()
