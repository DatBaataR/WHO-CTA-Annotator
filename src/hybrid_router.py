"""
Hybrid Routing Engine for WHO Epidemiological Column Type Annotation (CTA).

Combines:
  1. Primary 5-Member RECA Ensemble (or 5-Subforest Pruned Random Forest Substitute)
  2. Three-Trigger Escalation Router:
       - Trigger 1 (Disagreement)   : N_diff > tau_ens
       - Trigger 2 (Low Confidence) : p_max < theta_conf
       - Trigger 3 (Weak Classes)   : top1_class in WEAK_CLASSES (23 hard domain classes)
  3. ArcheType-Gemini Prompting Strategy (Column-Wise & Table-Wise modes, v1beta/interactions
     + v1beta/models/:generateContent, ArcheType deterministic rules, and fuzzy label matching
     with resampling fallback)
  4. Table-Level Greedy Soft-Penalty Heuristic (default_penalty=0.05, date_penalty=0.10)
"""

import os
import re
import json
import time
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import joblib
import requests
import numpy as np

from src.rf_features import (
    CharRatioExtractor,
    NumericalStatsExtractor,
    DateStatsExtractor,
    space_tokenizer,
)
from src.reca_model import RECAEnsemblePredictor, check_reca_available

DEFAULT_GEMINI_API_KEY = ""
DEFAULT_GEMINI_MODEL = "gemini-4-argon"
SUGGESTED_GEMINI_MODELS = [
    "gemini-4-argon",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-pro",
    "gemini-2.5-pro",
]
_TOKEN_LOCK = threading.Lock()


class AnnotationCancelledError(Exception):
    """Raised when an in-flight annotation job is cancelled or superseded."""
    pass

WEAK_CLASSES = {
    "Pathogen", "Pathogen_status", "Ethnicity", "Healthcare_worker", "Previous_infection",
    "Pregnancy_status", "Vaccine_name", "Date_onset", "Confirmation_method", "Hospitalised",
    "Intensive_care", "Date_isolation", "Date_death", "Contact_animal", "Travel_history",
    "Travel_history_entry", "Travel_history_start", "Travel_history_location",
    "Genomics_Metadata", "Date_entry", "Date_last_modified", "Recovered", "Name_of_family_head"
}

BOOLEAN_SET = {"0", "1", "true", "false", "yes", "no", "y", "n", "t", "f", "True", "False", "TRUE", "FALSE", "Yes", "No", "YES", "NO"}

HYPERPARAMETER_PRESETS = {
    "reca_pareto": {
        "name": "RECA + ArcheType-Gemini Hybrid — Pareto Optimal (Thresh = 0.50, Tol = 2)",
        "backbone": "reca",
        "hybrid": True,
        "conf_threshold": 0.50,
        "ensemble_tolerance": 2,
        "use_weak_classes": True,
        "use_soft_penalty": True,
        "default_penalty": 0.05,
        "date_penalty": 0.10,
        "description": "Optimal Pareto knee-point from thesis: escalates ~25.0% of columns to ArcheType-Gemini (0.7289 Macro F1 / 0.8588 Micro F1).",
    },
    "reca_max_f1": {
        "name": "RECA + ArcheType-Gemini Hybrid — Max Macro F1 (Thresh = 0.50, Tol = 1)",
        "backbone": "reca",
        "hybrid": True,
        "conf_threshold": 0.50,
        "ensemble_tolerance": 1,
        "use_weak_classes": True,
        "use_soft_penalty": True,
        "default_penalty": 0.05,
        "date_penalty": 0.10,
        "description": "Maximum overall accuracy from thesis: requires unanimous 5/5 RECA agreement (Tol=1, Thresh=0.50, 0.7610 Macro F1 / 0.8699 Micro F1).",
    },
    "rf_pareto": {
        "name": "RF Substitute + ArcheType-Gemini Hybrid — Pareto Optimal (Thresh = 0.30, Tol = 2)",
        "backbone": "rf",
        "hybrid": True,
        "conf_threshold": 0.30,
        "ensemble_tolerance": 2,
        "use_weak_classes": True,
        "use_soft_penalty": False,
        "default_penalty": 1.0,
        "date_penalty": 1.0,
        "description": "Best Pareto balance for CPU-only hardware: 5 sub-forests with Thresh=0.30, Tol=2 (~44.6% routed to ArcheType-Gemini, 0.6828 Macro F1 / 0.7820 Micro F1).",
    },
    "rf_max_f1": {
        "name": "RF Substitute + ArcheType-Gemini Hybrid — Max Macro F1 (Thresh = 0.55, Tol = 1)",
        "backbone": "rf",
        "hybrid": True,
        "conf_threshold": 0.55,
        "ensemble_tolerance": 1,
        "use_weak_classes": True,
        "use_soft_penalty": False,
        "default_penalty": 1.0,
        "date_penalty": 1.0,
        "description": "Highest accuracy for RF Hybrid substitute: Thresh=0.55, Tol=1 with ArcheType-Gemini escalation (0.7636 Macro F1 / 0.8433 Micro F1).",
    },
    "pure_reca": {
        "name": "Pure RECA Ensemble (100% Local Deep Learning)",
        "backbone": "reca",
        "hybrid": False,
        "conf_threshold": 0.0,
        "ensemble_tolerance": 5,
        "use_weak_classes": False,
        "use_soft_penalty": True,
        "default_penalty": 0.05,
        "date_penalty": 0.10,
        "description": "Runs 100% locally using the 5-member fine-tuned multilingual BERT RECA ensemble + table-level soft-penalty heuristic.",
    },
    "pure_rf": {
        "name": "Pure Random Forest Substitute (100% Local, Fast CPU)",
        "backbone": "rf",
        "hybrid": False,
        "conf_threshold": 0.0,
        "ensemble_tolerance": 5,
        "use_weak_classes": False,
        "use_soft_penalty": False,
        "default_penalty": 1.0,
        "date_penalty": 1.0,
        "description": "Runs 100% locally in milliseconds on any CPU without GPU or PyTorch, using the pruned 10,004-dim Random Forest ensemble.",
    },
}


def _load_dotenv_var(var_name, base_dir=None, default=""):
    """Reads an environment variable or project-local `.env` setting."""
    env_val = os.environ.get(var_name, "").strip()
    if env_val:
        return env_val

    dotenv_candidates = []
    if base_dir:
        dotenv_candidates.append(os.path.join(base_dir, ".env"))
    dotenv_candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env")))

    for env_path in dotenv_candidates:
        if os.path.isfile(env_path):
            try:
                with open(env_path, "r", encoding="utf-8-sig") as f:
                    for line in f:
                        line = line.lstrip("\ufeff").strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        key_part, val_part = line.split("=", 1)
                        if key_part.strip() == var_name:
                            val = val_part.strip().strip("'\"")
                            if val:
                                os.environ[var_name] = val
                                return val
            except Exception:
                pass

    return default


def normalize_gemini_model_name(model_name, fallback=DEFAULT_GEMINI_MODEL):
    """Normalizes a user-provided Gemini model string (strips whitespace and optional 'models/' prefix)."""
    name = str(model_name or "").strip()
    if name.startswith("models/"):
        name = name[len("models/"):].strip()
    return name or fallback


def load_dotenv_key(base_dir=None):
    """Loads GOOGLE_API_KEY (or GEMINI_API_KEY) from environment or project-local .env."""
    for var_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        val = _load_dotenv_var(var_name, base_dir=base_dir, default="")
        if val and not val.lower().startswith("your_") and "placeholder" not in val.lower():
            return val
    return DEFAULT_GEMINI_API_KEY


def load_default_gemini_model(base_dir=None):
    """Loads default Gemini model name from GEMINI_MODEL env/.env or DEFAULT_GEMINI_MODEL."""
    raw = _load_dotenv_var("GEMINI_MODEL", base_dir=base_dir, default=DEFAULT_GEMINI_MODEL)
    return normalize_gemini_model_name(raw)


def load_vocab(base_dir=None):
    """Loads the 74 epidemiological semantic classes from type_vocab.txt."""
    candidates = []
    if base_dir:
        candidates.append(os.path.join(base_dir, "type_vocab.txt"))
    candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "type_vocab.txt")))

    vocab = {}
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        vocab[int(parts[0])] = " ".join(parts[1:])
            return vocab
    raise FileNotFoundError("Could not locate type_vocab.txt.")


def apply_soft_penalty(table_probs_matrix, vocab, default_penalty=0.05, date_penalty=0.10):
    probs = table_probs_matrix.copy()
    num_cols, num_classes = probs.shape
    allow_repeat_classes = {"Location_information", "Cases", "Deaths", "Boolean", "Symptom"}
    anchored_classes = set()

    all_probs = []
    for c in range(num_cols):
        for k in range(num_classes):
            all_probs.append((c, k, float(probs[c, k])))

    all_probs.sort(key=lambda x: x[2], reverse=True)

    for col_idx, class_idx, _ in all_probs:
        if class_idx not in anchored_classes:
            anchored_classes.add(class_idx)
            class_name = vocab.get(class_idx, "")
            if class_name.startswith("Date_"):
                current_penalty = date_penalty
            elif class_name in allow_repeat_classes:
                current_penalty = 1.00
            else:
                current_penalty = default_penalty

            if current_penalty < 1.0:
                for other_col in range(num_cols):
                    if other_col != col_idx:
                        probs[other_col, class_idx] *= current_penalty

    return probs


class RFEnsemblePredictor:
    def __init__(self, base_dir=None, n_classes=74, fold_idx=0):
        self.base_dir = base_dir
        self.n_classes = n_classes
        self.fold_idx = fold_idx
        self.pipeline = None
        self._loaded = False

    def load(self):
        if self._loaded and self.pipeline is not None:
            return True

        import sys
        main_mod = sys.modules.get("__main__")
        if main_mod is not None:
            for cls_name, cls_obj in [
                ("CharRatioExtractor", CharRatioExtractor),
                ("NumericalStatsExtractor", NumericalStatsExtractor),
                ("DateStatsExtractor", DateStatsExtractor),
                ("space_tokenizer", space_tokenizer),
            ]:
                if not hasattr(main_mod, cls_name):
                    setattr(main_mod, cls_name, cls_obj)

        candidates = []
        if self.base_dir:
            candidates.append(os.path.join(self.base_dir, "checkpoints_rf", f"rf_hybrid_fold_{self.fold_idx}.pkl"))
        candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints_rf", f"rf_hybrid_fold_{self.fold_idx}.pkl")))

        for path in candidates:
            if os.path.isfile(path):
                self.pipeline = joblib.load(path)
                self._loaded = True
                return True

        raise FileNotFoundError("Random Forest checkpoint not found in 'checkpoints_rf/'.")

    def predict_columns(self, col_texts):
        self.load()
        features_step = self.pipeline.named_steps["features"]
        clf = self.pipeline.named_steps["clf"]
        classes = clf.classes_

        X_te = features_step.transform(col_texts)
        rf_proba_raw = clf.predict_proba(X_te)

        n_cols = len(col_texts)
        subforest_preds = np.zeros((n_cols, 5), dtype=int)
        for sf_idx in range(5):
            sub_trees = clf.estimators_[sf_idx::5]
            sub_prob = np.mean([t.predict_proba(X_te) for t in sub_trees], axis=0)
            sub_cls_idx = np.argmax(sub_prob, axis=1)
            subforest_preds[:, sf_idx] = classes[sub_cls_idx]

        results = []
        for idx in range(n_cols):
            full_probs = np.zeros(self.n_classes, dtype=np.float32)
            for c_pos, cls_id in enumerate(classes):
                if 0 <= cls_id < self.n_classes:
                    full_probs[cls_id] = rf_proba_raw[idx, c_pos]

            top1_idx = int(np.argmax(full_probs))
            top1_prob = float(np.max(full_probs))
            indiv_preds = [int(x) for x in subforest_preds[idx]]
            num_diff = len(set(indiv_preds))

            results.append({
                "probs": full_probs,
                "top1_idx": top1_idx,
                "top1_prob": top1_prob,
                "individual_preds": indiv_preds,
                "num_different_answers": num_diff,
            })
        return results


# ==============================================================================
# ARCHETYPE + GEMINI PROMPTING & API IMPLEMENTATION
# (Implements the ArcheType column-wise and table-wise prompting & fuzzy matching strategy)
# ==============================================================================

def apply_archetype_basic_rules(limited_context, valid_labels):
    """
    ArcheType deterministic rule check (`apply_basic_rules` from ArcheType/src/match.py)
    executed prior to querying the LLM.
    """
    if not limited_context or not isinstance(limited_context, list):
        return None
    vals = limited_context[2:] if (len(limited_context) > 2 and limited_context[1] == ":") else limited_context
    clean_vals = [str(v).strip() for v in vals if str(v).strip()]
    if not clean_vals:
        return None

    lower_map = {lbl.lower(): lbl for lbl in valid_labels}
    if all(s in BOOLEAN_SET for s in clean_vals) and "boolean" in lower_map:
        return lower_map["boolean"]
    return None


def archetype_prompt_context_insert(
    context_labels_str,
    context_list,
    table_name=None,
    other_context_samples=None,
    kshot="",
):
    """
    Exact ArcheType prompt construction (`prompt_context_insert` from ArcheType/src/data.py):
      SYSTEM: Please select the class from {context_labels} which best describes the context{table_src_str}. Please respond only with the name of the class.
      Context: {context}
      {ocs}
      Response:
    """
    addl_instr = "Please respond only with the name of the class." + (kshot or "")
    table_src_str = f" sourced from the table named {table_name}" if table_name else ""
    if other_context_samples:
        ocs = "For additional context, here are some entries from other columns in the table: " + ", ".join(other_context_samples) + "\n"
    else:
        ocs = ""

    prompt = (
        f"SYSTEM: Please select the class from {context_labels_str} which best describes the context{table_src_str}. {addl_instr} \n"
        f" Context: {context_list} \n"
        f"{ocs} \n"
        f" Response: \n"
    )
    return prompt


def build_archetype_table_prompt(context_labels_str, table_columns, table_name=None):
    """
    Exact ArcheType table-wise prompt construction (`get_model_table_resp` from ArcheType/src/model.py):
    Marks escalated columns with `[TARGET]` and non-escalated columns with `[CONTEXT ONLY]`.
    """
    table_src_str = f" sourced from the table named {table_name}" if table_name else ""
    has_context_only = any(not col.get("is_target", True) for col in table_columns)

    table_lines = []
    expected_keys = []
    for col in table_columns:
        col_key = col["col_key"]
        is_target = col.get("is_target", True)
        if is_target:
            expected_keys.append(f'"{col_key}"')
        marker = "[TARGET] " if is_target else "[CONTEXT ONLY] "
        prefix = marker if has_context_only else ""
        col_name = col.get("col_name", "")
        vals_str = " | ".join(str(v) for v in col.get("values", []))
        if col_name:
            table_lines.append(f"{prefix}{col_key} ({col_name}): {vals_str}")
        else:
            table_lines.append(f"{prefix}{col_key}: {vals_str}")

    table_context_str = "\n".join(table_lines)
    expected_keys_str = ", ".join(expected_keys)

    if has_context_only:
        prompt = (
            f"SYSTEM: Please select the class from {context_labels_str} which best describes each [TARGET] column in the table{table_src_str}. "
            f"Columns marked [CONTEXT ONLY] are provided solely as surrounding table context to help you disambiguate the [TARGET] columns; do not classify [CONTEXT ONLY] columns. "
            f"Please respond ONLY with a valid JSON object mapping each [TARGET] column key ({expected_keys_str}) to the name of its class.\n"
            f"Table:\n{table_context_str}\n\n"
            f"Response:\n"
        )
    else:
        prompt = (
            f"SYSTEM: Please select the class from {context_labels_str} which best describes each column in the table{table_src_str}. "
            f"Please respond ONLY with a valid JSON object mapping each column key ({expected_keys_str}) to the name of its class.\n"
            f"Table:\n{table_context_str}\n\n"
            f"Response:\n"
        )
    return prompt


def call_gemini_raw(
    prompt,
    api_key=None,
    model=None,
    temperature=0.0,
    thinking_level="medium",
    max_output_tokens=0,
    max_retries=4,
    token_tracker=None,
    error_tracker=None,
):
    """
    Gemini API client supporting any exact user-specified Gemini model ID (including future releases):
      1. Calls `https://generativelanguage.googleapis.com/v1beta/interactions` with `x-goog-api-key`,
         `model`, `input`, and optional `generation_config.thinking_level`.
      2. Falls back to standard `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`
         using the exact same requested model name (never silently substituting a different model).
    """
    def _record_error(msg, fatal=False):
        if error_tracker is not None and msg:
            with _TOKEN_LOCK:
                if not error_tracker.get("last_error"):
                    error_tracker["last_error"] = msg
                if fatal:
                    error_tracker["fatal"] = True

    if error_tracker is not None and error_tracker.get("fatal"):
        return ""

    effective_key = (api_key or load_dotenv_key()).strip()
    if not effective_key:
        _record_error("No GOOGLE_API_KEY configured. Add your key in .env or under Routing Options.", fatal=True)
        return ""

    target_model = normalize_gemini_model_name(model or load_default_gemini_model())
    interactions_url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    headers = {
        "x-goog-api-key": effective_key,
        "Content-Type": "application/json",
    }

    def _extract_error_message(resp):
        try:
            ej = resp.json()
            err_obj = ej.get("error", {})
            if isinstance(err_obj, dict) and err_obj.get("message"):
                return f"HTTP {resp.status_code}: {err_obj['message']}"
        except Exception:
            pass
        return f"HTTP {resp.status_code}"

    # 1. Try v1beta/interactions (supports thinking_level & newer Gemini endpoints)
    include_thinking = bool(thinking_level and str(thinking_level).lower() != "none")
    interactions_err = None
    interactions_status = None
    for use_thinking in ([True, False] if include_thinking else [False]):
        data = {
            "model": target_model,
            "input": prompt,
        }
        generation_config = {}
        if use_thinking:
            generation_config["thinking_level"] = thinking_level
        if max_output_tokens and int(max_output_tokens) > 0:
            generation_config["max_output_tokens"] = int(max_output_tokens)
        if generation_config:
            data["generation_config"] = generation_config

        ans = ""
        retry_without_thinking = False
        for attempt in range(max_retries):
            try:
                response = requests.post(interactions_url, headers=headers, json=data, timeout=90)
                if response.status_code == 429 or response.status_code >= 500:
                    time.sleep((2 ** attempt) + random.uniform(0.5, 1.5))
                    continue
                if response.status_code == 200:
                    response_json = response.json()
                    if token_tracker is not None:
                        usage = response_json.get("usage", {})
                        with _TOKEN_LOCK:
                            token_tracker["input"] = token_tracker.get("input", 0) + usage.get(
                                "input_tokens", usage.get("prompt_tokens", usage.get("promptTokenCount", usage.get("total_input_tokens", 0)))
                            )
                            token_tracker["output"] = token_tracker.get("output", 0) + usage.get(
                                "output_tokens", usage.get("completion_tokens", usage.get("candidatesTokenCount", usage.get("total_output_tokens", 0)))
                            )
                            token_tracker["thought"] = token_tracker.get("thought", 0) + usage.get(
                                "thought_tokens", usage.get("thoughtTokenCount", usage.get("total_thought_tokens", 0))
                            )
                    if "steps" in response_json:
                        for step in response_json["steps"]:
                            if step.get("type") == "model_output":
                                for content in step.get("content", []):
                                    if content.get("type") == "text":
                                        ans += content.get("text", "")
                    if not ans.strip() and "outputs" in response_json:
                        for out_item in response_json.get("outputs", []):
                            if isinstance(out_item, dict):
                                if out_item.get("type") == "text":
                                    ans += out_item.get("text", "")
                                elif "text" in out_item:
                                    ans += str(out_item.get("text", ""))
                    if ans.strip():
                        return ans.strip()
                else:
                    interactions_status = response.status_code
                    interactions_err = _extract_error_message(response)
                    if response.status_code == 400 and use_thinking:
                        retry_without_thinking = True
                break
            except requests.exceptions.RequestException as exc:
                interactions_err = str(exc)
                if attempt < max_retries - 1:
                    time.sleep((2 ** attempt) + random.uniform(0.5, 1.5))
            except Exception as exc:
                interactions_err = str(exc)
                break

        if not retry_without_thinking:
            break

    # 2. Fallback to standard v1beta/models/{exact_model}:generateContent for the exact requested model
    gen_err = None
    gen_status = None
    gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": float(temperature)},
    }
    if max_output_tokens and int(max_output_tokens) > 0:
        payload["generationConfig"]["maxOutputTokens"] = int(max_output_tokens)

    for attempt in range(max_retries):
        try:
            resp = requests.post(gen_url, headers=headers, json=payload, timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep((2 ** attempt) + random.uniform(0.5, 1.5))
                continue
            if resp.status_code == 200:
                rjson = resp.json()
                if token_tracker is not None:
                    usage = rjson.get("usageMetadata", {})
                    with _TOKEN_LOCK:
                        token_tracker["input"] = token_tracker.get("input", 0) + usage.get("promptTokenCount", 0)
                        token_tracker["output"] = token_tracker.get("output", 0) + usage.get("candidatesTokenCount", 0)
                        token_tracker["thought"] = token_tracker.get("thought", 0) + usage.get("thoughtsTokenCount", 0)
                candidates = rjson.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    ans = "".join(p.get("text", "") for p in parts).strip()
                    if ans:
                        return ans
            else:
                gen_status = resp.status_code
                gen_err = _extract_error_message(resp)
            break
        except requests.exceptions.RequestException as exc:
            gen_err = str(exc)
            if attempt < max_retries - 1:
                time.sleep((2 ** attempt) + random.uniform(0.5, 1.5))
        except Exception as exc:
            gen_err = str(exc)
            break

    final_err = gen_err or interactions_err
    if final_err:
        is_fatal = (gen_status in (401, 403, 404)) or (gen_status is None and interactions_status in (401, 403, 404))
        _record_error(f"Gemini request to model '{target_model}' failed ({final_err}).", fatal=is_fatal)
    return ""


def archetype_basic_contains(ans_str, valid_labels, method=("ans_contains_gt", "gt_contains_ans")):
    if not ans_str:
        return None
    clean_ans = ans_str.strip("`'\"\n\r\t .").lower()
    if not clean_ans:
        return None

    sorted_labels = sorted(valid_labels, key=len, reverse=True)
    lower_to_orig = {lbl.lower(): lbl for lbl in sorted_labels}

    if clean_ans in lower_to_orig:
        return lower_to_orig[clean_ans]

    if "ans_contains_gt" in method:
        for lbl in sorted_labels:
            if lbl.lower() in clean_ans:
                return lbl

    if "gt_contains_ans" in method:
        for lbl in sorted_labels:
            if clean_ans in lbl.lower():
                return lbl

    return None


def parse_table_json_response(raw_text):
    if not raw_text:
        return {}
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if v is not None}
    except Exception:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items() if v is not None}
        except Exception:
            pass

    fallback = {}
    for k, v in re.findall(r'["\']([^"\']+)["\']\s*:\s*["\']([^"\']+)["\']', cleaned):
        fallback[k.strip()] = v.strip()
    return fallback


def query_archetype_gemini_column(
    col_header,
    sample_values,
    other_col_samples,
    valid_labels,
    table_name=None,
    api_key=None,
    model_name=None,
    thinking_level="medium",
    ollama_url=None,
    enable_resample=True,
    token_tracker=None,
    error_tracker=None,
):
    """
    Full ArcheType Column-Wise Gemini Pipeline (`get_model_resp` + `fuzzy_label_match` from ArcheType):
      1. Builds `context_list = [col_header, ':', val_1, ..., val_k]` (up to 100 items) and
         `limited_context = context_list[:5]`.
      2. Checks `apply_archetype_basic_rules(limited_context, valid_labels)`.
      3. Inserts context and cross-column samples into `archetype_prompt_context_insert` with
         labels sorted by length descending.
      4. Queries Gemini via `call_gemini_raw` (`v1beta/interactions` -> `generateContent` fallback).
      5. Applies `archetype_basic_contains` (`ans_contains_gt` -> `gt_contains_ans`), and if unmatched,
         runs ArcheType's resampling loop (`k in range(2, 6)` with `temperature = k/10`) or fuzzy Levenshtein match.
    """
    context_list = [str(col_header), ":"] + [str(v) for v in sample_values[:98]]
    limited_context = context_list[:5]

    rule_match = apply_archetype_basic_rules(limited_context, valid_labels)
    if rule_match:
        return rule_match

    fixed_labels = sorted(list(set(valid_labels)), key=len, reverse=True)
    context_labels_str = ", ".join(fixed_labels)

    prompt = archetype_prompt_context_insert(
        context_labels_str=context_labels_str,
        context_list=context_list,
        table_name=table_name,
        other_context_samples=other_col_samples,
    )

    raw_ans = call_gemini_raw(
        prompt=prompt,
        api_key=api_key,
        model=model_name,
        temperature=0.0,
        thinking_level=thinking_level,
        token_tracker=token_tracker,
        error_tracker=error_tracker,
    )

    if not raw_ans and ollama_url:
        try:
            url = ollama_url.rstrip("/") + "/api/generate"
            resp = requests.post(
                url,
                json={"model": model_name or "qwen2.5:32b", "prompt": prompt, "stream": False, "options": {"temperature": 0.0}},
                timeout=60,
            )
            if resp.status_code == 200:
                raw_ans = resp.json().get("response", "").strip()
        except Exception:
            pass

    if not raw_ans:
        return None

    matched = archetype_basic_contains(raw_ans, fixed_labels)
    if matched:
        return matched

    if enable_resample:
        for k in range(2, 4):
            resample_ans = call_gemini_raw(
                prompt=prompt,
                api_key=api_key,
                model=model_name,
                temperature=k / 10.0,
                thinking_level=thinking_level,
                token_tracker=token_tracker,
                error_tracker=error_tracker,
            )
            matched = archetype_basic_contains(resample_ans, fixed_labels)
            if matched:
                return matched

    try:
        from thefuzz import process
        best_match, score = process.extractOne(raw_ans.strip(), fixed_labels)
        if score >= 60:
            return best_match
    except Exception:
        pass

    return None


def query_archetype_gemini_table(
    table_columns,
    valid_labels,
    table_name=None,
    api_key=None,
    model_name=None,
    thinking_level="medium",
    token_tracker=None,
    error_tracker=None,
):
    """
    Full ArcheType Table-Wise Gemini Pipeline (`get_model_table_resp` from ArcheType/src/model.py):
    Sends all columns of the table in a single prompt where escalated columns are marked `[TARGET]`
    and already-confident local columns are marked `[CONTEXT ONLY]`.
    """
    fixed_labels = sorted(list(set(valid_labels)), key=len, reverse=True)
    context_labels_str = ", ".join(fixed_labels)

    prompt = build_archetype_table_prompt(
        context_labels_str=context_labels_str,
        table_columns=table_columns,
        table_name=table_name,
    )

    raw_resp = call_gemini_raw(
        prompt=prompt,
        api_key=api_key,
        model=model_name,
        temperature=0.0,
        thinking_level=thinking_level,
        token_tracker=token_tracker,
        error_tracker=error_tracker,
    )
    if not raw_resp:
        return {}

    pred_map = parse_table_json_response(raw_resp)
    pred_map_lower = {k.lower().strip(): v for k, v in pred_map.items()}

    resolved = {}
    for col in table_columns:
        if not col.get("is_target", True):
            continue
        col_key = col["col_key"]
        col_idx = col["col_idx"]
        col_name = col.get("col_name", "")

        candidate_keys = [
            col_key,
            f"[TARGET] {col_key}",
            str(col_idx),
            f"{col_key} ({col_name})" if col_name else "",
            f"[TARGET] {col_key} ({col_name})" if col_name else "",
            col_name,
        ]
        raw_ans = ""
        for ck in candidate_keys:
            if not ck:
                continue
            if ck in pred_map:
                raw_ans = pred_map[ck]
                break
            if ck.lower().strip() in pred_map_lower:
                raw_ans = pred_map_lower[ck.lower().strip()]
                break

        if raw_ans:
            matched = archetype_basic_contains(raw_ans, fixed_labels)
            if not matched:
                try:
                    from thefuzz import process
                    best_match, score = process.extractOne(raw_ans.strip(), fixed_labels)
                    if score >= 60:
                        matched = best_match
                except Exception:
                    pass
            if matched:
                resolved[col_idx] = matched

    return resolved


query_archetype_llm_column = query_archetype_gemini_column


class HybridAnnotatorEngine:
    """
    Main annotation facade used by the Web GUI and CLI.
    Provides column-level predictions, confidence scores, consensus counts, routing triggers,
    ArcheType-Gemini escalation, and top-4 alternative candidate classes for user overrides.
    """
    def __init__(self, base_dir=None):
        self.base_dir = base_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        load_dotenv_key(self.base_dir)
        self.vocab = load_vocab(self.base_dir)
        self.rev_vocab = {v: k for k, v in self.vocab.items()}
        self.valid_labels = [v for v in self.vocab.values() if v.lower() != "skip"]
        self.rf_predictor = RFEnsemblePredictor(base_dir=self.base_dir, n_classes=len(self.vocab), fold_idx=0)
        self.reca_predictor = RECAEnsemblePredictor(base_dir=self.base_dir, n_classes=len(self.vocab), data_fold=0)

    def get_hardware_status(self):
        reca_ok, reca_info, n_reca_ckpts = check_reca_available(self.base_dir)
        rf_ok = False
        try:
            self.rf_predictor.load()
            rf_ok = True
        except Exception:
            rf_ok = False

        active_key = load_dotenv_key(self.base_dir)
        default_model = load_default_gemini_model(self.base_dir)
        suggested = list(SUGGESTED_GEMINI_MODELS)
        if default_model and default_model not in suggested:
            suggested.insert(0, default_model)
        return {
            "reca_available": reca_ok,
            "reca_device": reca_info,
            "reca_checkpoints": n_reca_ckpts,
            "rf_available": rf_ok,
            "llm_api_configured": bool(active_key),
            "default_llm_model": default_model,
            "suggested_llm_models": suggested,
            "presets": HYPERPARAMETER_PRESETS,
            "all_classes": sorted(self.valid_labels),
        }

    def annotate_dataframe(
        self,
        df,
        mode="reca_pareto",
        conf_threshold=None,
        ensemble_tolerance=None,
        use_weak_classes=None,
        use_soft_penalty=None,
        default_penalty=0.05,
        date_penalty=0.10,
        api_key=None,
        llm_model=None,
        prompt_strategy="column_wise",
        thinking_level="medium",
        table_name=None,
        progress_callback=None,
        cancel_event=None,
        max_llm_workers=8,
    ):
        def _check_cancelled():
            if cancel_event is not None and cancel_event.is_set():
                raise AnnotationCancelledError("Annotation job was cancelled.")

        def _report(done, total, phase, message):
            if progress_callback is not None:
                try:
                    progress_callback(done, total, phase, message)
                except Exception:
                    pass

        _check_cancelled()
        preset = HYPERPARAMETER_PRESETS.get(mode, HYPERPARAMETER_PRESETS["reca_pareto"]).copy()
        backbone = preset["backbone"]
        is_hybrid = preset["hybrid"]
        effective_llm_model = normalize_gemini_model_name(
            llm_model or load_default_gemini_model(self.base_dir)
        )

        th = float(conf_threshold) if conf_threshold is not None else preset["conf_threshold"]
        tol = int(ensemble_tolerance) if ensemble_tolerance is not None else preset["ensemble_tolerance"]
        weak_active = bool(use_weak_classes) if use_weak_classes is not None else preset["use_weak_classes"]
        penalty_active = bool(use_soft_penalty) if use_soft_penalty is not None else preset["use_soft_penalty"]

        fallback_notice = None
        if backbone == "reca":
            reca_ok, reca_reason, _ = check_reca_available(self.base_dir)
            if not reca_ok:
                backbone = "rf"
                if conf_threshold is None:
                    th = 0.30 if tol >= 2 else 0.55
                penalty_active = False
                fallback_notice = (
                    f"RECA Ensemble unavailable on this hardware ({reca_reason}). "
                    f"Automatically switched to the Pruned Random Forest substitute (Thresh={th:.2f}, Tol={tol})."
                )

        col_names = list(df.columns)
        col_texts = []
        col_sample_vals = []
        other_samples_all = []

        for col_idx, col in enumerate(col_names):
            vals = df.iloc[:, col_idx].dropna().astype(str).tolist()
            sampled = vals[:500]
            col_sample_vals.append(sampled[:100])
            text_repr = f"{str(col)} : " + " ".join(sampled)
            col_texts.append(text_repr)
            if sampled:
                other_samples_all.append(f"{str(col)} : " + " ".join(sampled[:5]))

        _check_cancelled()
        backbone_label = "RECA 5-Member Ensemble" if backbone == "reca" else "Pruned Random Forest"
        _report(0, len(col_names), "local", f"Running {backbone_label} on {len(col_names)} columns...")

        if backbone == "reca":
            base_outputs = self.reca_predictor.predict_columns(col_texts)
        else:
            base_outputs = self.rf_predictor.predict_columns(col_texts)

        _check_cancelled()
        n_cols = len(col_names)
        n_classes = len(self.vocab)
        hybrid_probs_matrix = np.zeros((n_cols, n_classes), dtype=np.float32)

        routing_details = []
        routed_llm_count = 0
        routed_local_count = 0
        token_tracker = {"input": 0, "output": 0, "thought": 0}
        error_tracker = {}

        escalated_indices = set()
        for idx, res in enumerate(base_outputs):
            probs = res["probs"].copy()
            if 7 in self.vocab and self.vocab[7].lower() == "skip":
                probs[7] = 0.0

            top1_idx = int(np.argmax(probs))
            top1_prob = float(np.max(probs))
            num_diff = int(res["num_different_answers"])
            candidate_class = self.vocab.get(top1_idx, "Unknown")

            triggers = []
            if num_diff > tol:
                triggers.append(f"Disagreement (N_diff={num_diff} > {tol})")
            if top1_prob < th:
                triggers.append(f"Low Confidence ({top1_prob:.2f} < {th:.2f})")
            if weak_active and candidate_class in WEAK_CLASSES:
                triggers.append(f"Weak Domain Class ({candidate_class})")

            needs_escalation = is_hybrid and (len(triggers) > 0)
            if needs_escalation:
                escalated_indices.add(idx)

            indiv = res.get("individual_preds", [])
            if indiv:
                top_votes = Counter(indiv).most_common(1)[0][1]
                agreement_str = f"{top_votes}/{len(indiv)}"
            else:
                agreement_str = f"{6 - num_diff}/5" if num_diff <= 5 else "1/5"

            routing_details.append({
                "col_index": idx,
                "original_header": str(col_names[idx]),
                "local_candidate": candidate_class,
                "confidence": round(top1_prob, 4),
                "num_different_answers": num_diff,
                "ensemble_agreement": agreement_str,
                "triggers": triggers,
                "needs_escalation": needs_escalation,
                "routed_to": "RECA Ensemble" if backbone == "reca" else "Random Forest",
                "llm_overrode": False,
                "raw_probs": probs,
            })

        table_wise_preds = {}
        total_escalated = len(escalated_indices)
        if is_hybrid and escalated_indices and prompt_strategy == "table_wise":
            _check_cancelled()
            _report(
                0,
                total_escalated,
                "llm",
                f"Querying {effective_llm_model} (table-wise JSON) for {total_escalated} escalated columns...",
            )
            table_columns_payload = []
            for idx in range(n_cols):
                table_columns_payload.append({
                    "col_key": f"col_{idx}",
                    "col_idx": idx,
                    "col_name": str(col_names[idx]),
                    "values": col_sample_vals[idx][:20],
                    "is_target": (idx in escalated_indices),
                })
            table_wise_preds = query_archetype_gemini_table(
                table_columns=table_columns_payload,
                valid_labels=self.valid_labels,
                table_name=table_name,
                api_key=api_key,
                model_name=effective_llm_model,
                thinking_level=thinking_level,
                token_tracker=token_tracker,
                error_tracker=error_tracker,
            )
            _check_cancelled()
            _report(
                len(table_wise_preds),
                total_escalated,
                "llm",
                f"{effective_llm_model} (table-wise) classified {len(table_wise_preds)} / {total_escalated} escalated columns",
            )

        # Run column-wise Gemini queries concurrently (instead of sequentially!) so large tables
        # finish in seconds instead of timing out browsers after 5+ minutes.
        col_wise_indices = [
            idx for idx in sorted(escalated_indices)
            if not (prompt_strategy == "table_wise" and idx in table_wise_preds)
        ]
        col_wise_preds = {}
        if is_hybrid and col_wise_indices and not error_tracker.get("fatal"):
            _check_cancelled()
            already_done = len(table_wise_preds) if prompt_strategy == "table_wise" else 0
            _report(
                already_done,
                total_escalated,
                "llm",
                f"Querying {effective_llm_model} ({already_done} / {total_escalated} escalated columns)...",
            )

            def _query_one_column(col_i):
                if cancel_event is not None and cancel_event.is_set():
                    return col_i, None
                other_ctx = [s for j, s in enumerate(other_samples_all) if j != col_i]
                lbl = query_archetype_gemini_column(
                    col_header=str(col_names[col_i]),
                    sample_values=col_sample_vals[col_i],
                    other_col_samples=other_ctx,
                    valid_labels=self.valid_labels,
                    table_name=table_name,
                    api_key=api_key,
                    model_name=effective_llm_model,
                    thinking_level=thinking_level,
                    token_tracker=token_tracker,
                    error_tracker=error_tracker,
                )
                return col_i, lbl

            workers = max(1, min(int(max_llm_workers or 8), len(col_wise_indices)))
            completed_cw = 0
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                future_map = {pool.submit(_query_one_column, ci): ci for ci in col_wise_indices}
                for fut in as_completed(future_map):
                    if cancel_event is not None and cancel_event.is_set():
                        for pending in future_map:
                            pending.cancel()
                        pool.shutdown(wait=False)
                        raise AnnotationCancelledError("Annotation job was cancelled.")
                    ci, lbl = fut.result()
                    col_wise_preds[ci] = lbl
                    completed_cw += 1
                    done_now = already_done + completed_cw
                    _report(
                        done_now,
                        total_escalated,
                        "llm",
                        f"{effective_llm_model} classified {done_now} / {total_escalated} escalated columns...",
                    )
            finally:
                pool.shutdown(wait=False)

        _check_cancelled()
        for idx, detail in enumerate(routing_details):
            probs = detail["raw_probs"]
            if detail["needs_escalation"]:
                llm_label = None
                if prompt_strategy == "table_wise" and idx in table_wise_preds:
                    llm_label = table_wise_preds[idx]
                else:
                    llm_label = col_wise_preds.get(idx)

                if llm_label and llm_label in self.rev_vocab:
                    llm_idx = self.rev_vocab[llm_label]
                    h_probs = np.zeros(n_classes, dtype=np.float32)
                    h_probs[llm_idx] = 1.0
                    hybrid_probs_matrix[idx] = h_probs
                    detail["routed_to"] = "ArcheType-Gemini (Hybrid)"
                    detail["llm_overrode"] = True
                    routed_llm_count += 1
                else:
                    if backbone == "reca":
                        try:
                            rf_res = self.rf_predictor.predict_columns([col_texts[idx]])[0]
                            rf_probs = rf_res["probs"]
                            if 7 in self.vocab:
                                rf_probs[7] = 0.0
                            hybrid_probs_matrix[idx] = 0.65 * probs + 0.35 * rf_probs
                            detail["routed_to"] = "Hybrid Triggered (Local Ensemble Fallback)"
                        except Exception:
                            hybrid_probs_matrix[idx] = probs
                            detail["routed_to"] = "Hybrid Triggered (Retained Local)"
                    else:
                        hybrid_probs_matrix[idx] = probs
                        detail["routed_to"] = "Hybrid Triggered (Retained Local RF)"
                    routed_local_count += 1
            else:
                hybrid_probs_matrix[idx] = probs
                routed_local_count += 1

        if penalty_active and n_cols > 1:
            final_probs_matrix = apply_soft_penalty(
                hybrid_probs_matrix,
                self.vocab,
                default_penalty=default_penalty,
                date_penalty=date_penalty,
            )
        else:
            final_probs_matrix = hybrid_probs_matrix

        final_idxs = np.argmax(final_probs_matrix, axis=1)

        columns_report = []
        for idx in range(n_cols):
            final_idx = int(final_idxs[idx])
            final_label = self.vocab.get(final_idx, "Unknown")
            raw_p = routing_details[idx]["raw_probs"]
            top5_indices = np.argsort(raw_p)[::-1][:5]
            alternatives = []
            for alt_i in top5_indices:
                alt_name = self.vocab.get(int(alt_i), "Unknown")
                if alt_name.lower() == "skip":
                    continue
                alternatives.append({
                    "label": alt_name,
                    "prob": round(float(raw_p[alt_i]), 4),
                })
                if len(alternatives) >= 4:
                    break

            columns_report.append({
                "col_index": idx,
                "original_header": routing_details[idx]["original_header"],
                "predicted_label": final_label,
                "local_candidate": routing_details[idx]["local_candidate"],
                "confidence": routing_details[idx]["confidence"],
                "num_different_answers": routing_details[idx]["num_different_answers"],
                "ensemble_agreement": routing_details[idx]["ensemble_agreement"],
                "triggers": routing_details[idx]["triggers"],
                "needs_escalation": routing_details[idx]["needs_escalation"],
                "routed_to": routing_details[idx]["routed_to"],
                "llm_overrode": routing_details[idx]["llm_overrode"],
                "alternatives": alternatives,
            })

        symptoms_cols = [
            c["col_index"]
            for c in columns_report
            if c["predicted_label"] == "Symptoms" or c["original_header"].strip().lower() == "symptoms"
        ]

        llm_error_notice = None
        if is_hybrid and total_escalated > 0 and routed_llm_count < total_escalated and error_tracker.get("last_error"):
            failed_count = total_escalated - routed_llm_count
            llm_error_notice = (
                f"{error_tracker['last_error']} "
                f"({failed_count} of {total_escalated} escalated column(s) retained local predictions.)"
            )

        return {
            "mode": mode,
            "backbone_used": backbone,
            "hybrid_enabled": is_hybrid,
            "llm_model": effective_llm_model,
            "thinking_level": thinking_level,
            "prompt_strategy": prompt_strategy,
            "conf_threshold": th,
            "ensemble_tolerance": tol,
            "use_weak_classes": weak_active,
            "use_soft_penalty": penalty_active,
            "fallback_notice": fallback_notice,
            "llm_error_notice": llm_error_notice,
            "routed_llm_count": routed_llm_count,
            "routed_local_count": routed_local_count,
            "gemini_tokens": token_tracker,
            "columns": columns_report,
            "detected_symptoms_columns": symptoms_cols,
        }
