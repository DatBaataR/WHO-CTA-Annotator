"""
Symptom Extraction Pipeline for WHO Epidemiological Datasets.
Combines:
  1. Coded-data bypass heuristic (semicolon, pipe, underscore, and short comma-separated codes)
  2. Multilingual translation via M2M100-418M (automatic language detection + translation to English)
  3. Medical NER extraction via HUMADEX/english_medical_ner with custom BIOES full-word span merger
  4. SpaCy lemmatization, severity/filler-adverb filtering
  5. Fuzzy clustering (>85 Levenshtein similarity) to consolidate spelling variations into boolean columns
"""

import math
import os
import re
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import langdetect
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

try:
    from thefuzz import fuzz
    HAS_THEFUZZ = True
except ImportError:
    import difflib
    HAS_THEFUZZ = False

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    HAS_SPACY = True
except Exception:
    nlp = None
    HAS_SPACY = False

_NER_STATE = {"loaded": False, "raw_pipeline": None, "source": None}
_TRANSLATOR_STATE = {"loaded": False, "tokenizer": None, "model": None, "source": None}

NULL_VALUES = {
    "none", "nan", "null", "nothing", "n/a", "na", "nil", "unknown", "other",
    "public information are not available", "public information", "not available",
    "no", "false", "0", "1"
}

SEVERITY_WORDS = {
    "profuse", "intermittant", "intermittent", "modest", "severe", "mild", "acute", "chronic"
}

FILLER_ADVERBS = {
    "very", "quite", "too", "so", "more", "most", "less", "extremely", "highly", "slightly", "really"
}


def _fuzzy_ratio(s1, s2):
    if HAS_THEFUZZ:
        return fuzz.ratio(s1, s2)
    return int(round(difflib.SequenceMatcher(None, s1, s2).ratio() * 100))


def _ensure_ner_loaded(base_dir=None):
    if _NER_STATE["loaded"]:
        return _NER_STATE["raw_pipeline"]
    _NER_STATE["loaded"] = True
    try:
        from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
        try:
            import torch
            device_id = 0 if torch.cuda.is_available() else -1
        except Exception:
            device_id = -1

        candidates = []
        if base_dir:
            candidates.append(os.path.join(base_dir, "models", "english_medical_ner"))
            candidates.append(os.path.join(base_dir, "english_medical_ner"))
        # Local project models/ directory first, then HuggingFace Hub
        candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "english_medical_ner")))
        candidates.append("HUMADEX/english_medical_ner")

        last_err = None
        for model_path in candidates:
            if model_path == "HUMADEX/english_medical_ner" or os.path.isdir(model_path):
                try:
                    tok = AutoTokenizer.from_pretrained(model_path)
                    mod = AutoModelForTokenClassification.from_pretrained(model_path)
                    try:
                        _NER_STATE["raw_pipeline"] = pipeline(
                            "ner", model=mod, tokenizer=tok, aggregation_strategy="none", device=device_id
                        )
                    except Exception:
                        _NER_STATE["raw_pipeline"] = pipeline(
                            "ner", model=mod, tokenizer=tok, aggregation_strategy="none", device=-1
                        )
                    _NER_STATE["source"] = model_path
                    print(f"[SymptomPipeline] Loaded Medical NER model from: {model_path}")
                    break
                except Exception as exc:
                    last_err = exc
                    continue

        if _NER_STATE["raw_pipeline"] is None and last_err is not None:
            print(f"[SymptomPipeline] Warning: Medical NER pipeline unavailable ({last_err}). Using rule/spacy fallback.")
    except Exception as e:
        print(f"[SymptomPipeline] Warning: Medical NER pipeline unavailable ({e}). Using rule/spacy fallback.")
    return _NER_STATE["raw_pipeline"]


def _ensure_translator_loaded(base_dir=None):
    if _TRANSLATOR_STATE["loaded"]:
        return _TRANSLATOR_STATE["model"] is not None
    _TRANSLATOR_STATE["loaded"] = True
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        candidates = []
        if base_dir:
            candidates.append(os.path.join(base_dir, "models", "m2m100_418M"))
            candidates.append(os.path.join(base_dir, "m2m100_418M"))
        candidates.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "m2m100_418M")))
        candidates.append("facebook/m2m100_418M")

        for model_path in candidates:
            if model_path == "facebook/m2m100_418M" or os.path.isdir(model_path):
                try:
                    # Only auto-load local path unless explicitly downloaded via setup_models.py to avoid unexpected 1.6GB wait
                    if model_path == "facebook/m2m100_418M" and not os.environ.get("AUTO_DOWNLOAD_M2M100"):
                        continue
                    tok = AutoTokenizer.from_pretrained(model_path)
                    mod = AutoModelForSeq2SeqLM.from_pretrained(model_path)
                    _TRANSLATOR_STATE["tokenizer"] = tok
                    _TRANSLATOR_STATE["model"] = mod
                    _TRANSLATOR_STATE["source"] = model_path
                    print(f"[SymptomPipeline] Loaded M2M100 Translator from: {model_path}")
                    break
                except Exception:
                    continue
    except Exception:
        pass
    return _TRANSLATOR_STATE["model"] is not None


def _is_valid_symptom_token(word):
    if not word:
        return False
    w_clean = word.strip(" .,;:!?-|_\"'\n\t").lower()
    if len(w_clean) <= 2 or "#" in w_clean:
        return False
    if w_clean in NULL_VALUES:
        return False
    if not any(ch.isalpha() for ch in w_clean):
        return False
    return True


def _is_filler_adv(token):
    if token.pos_ != "ADV":
        return False
    lem = token.lemma_.lower()
    return lem in FILLER_ADVERBS or lem.endswith("ly")


def _clean_with_spacy(raw_word):
    raw_word = raw_word.lower().strip(" .,;:!?-|_\"'\n\t")
    if not _is_valid_symptom_token(raw_word):
        return ""

    if HAS_SPACY and nlp is not None:
        doc = nlp(raw_word)
        cleaned = [
            token.lemma_
            for token in doc
            if token.pos_ not in ["ADJ", "DET", "PUNCT"]
            and not _is_filler_adv(token)
            and not token.is_punct
            and token.lemma_.lower() not in SEVERITY_WORDS
        ]
        while cleaned and cleaned[0].lower() in {"and", "or", "of", "in", "to", "with"}:
            cleaned.pop(0)
        while cleaned and cleaned[-1].lower() in {"and", "or", "of", "in", "to", "with"}:
            cleaned.pop()

        if not cleaned:
            cleaned = [
                token.lemma_
                for token in doc
                if not token.is_punct
                and token.pos_ not in ["PUNCT", "DET"]
                and token.lemma_.lower() not in SEVERITY_WORDS
            ]

        if len(cleaned) == 1 and cleaned[0].endswith("ing") and len(doc) > 1:
            cleaned = [nlp(cleaned[0])[0].lemma_]

        final_word = " ".join(cleaned).strip(" .,;:!?-|_\"'\n\t")
    else:
        tokens = [t for t in raw_word.split() if t not in SEVERITY_WORDS and t not in FILLER_ADVERBS]
        final_word = " ".join(tokens).strip(" .,;:!?-|_\"'\n\t")

    final_word = re.sub(r"\s+", " ", final_word).strip()
    return final_word if _is_valid_symptom_token(final_word) else ""


def _extract_bioes_problem_spans_single(text, base_dir=None):
    raw_ner = _ensure_ner_loaded(base_dir)
    if raw_ner is None:
        # Fallback if NER model is not loaded: split by comma/conjunctions
        parts = re.split(r"[,;]|(?:\band\b)|(?:\bwith\b)", text)
        return [p.strip() for p in parts if p.strip()]

    tokens = raw_ner(text)
    words = []
    for tok in tokens:
        ent = tok["entity"]
        tag, label = (ent.split("-", 1) if "-" in ent else ("O", "O"))
        if label != "PROBLEM":
            continue
        s, e = tok["start"], tok["end"]
        if text[s:e].startswith("#"):
            continue
        while s > 0 and text[s - 1].isalnum():
            s -= 1
        while e < len(text) and text[e].isalnum():
            e += 1
        if words and s <= words[-1]["end"]:
            words[-1]["end"] = max(words[-1]["end"], e)
            if words[-1]["tag"] in ("B", "I") and tag == "E":
                words[-1]["tag"] = "E"
        else:
            words.append({"start": s, "end": e, "tag": tag})

    spans = []
    for w in words:
        between = text[spans[-1]["end"]:w["start"]] if spans else None
        if spans and between is not None and between.strip() == "" and (
            w["tag"] in ("I", "E") or spans[-1]["last_tag"] in ("B", "I")
        ):
            spans[-1]["end"] = max(spans[-1]["end"], w["end"])
            spans[-1]["last_tag"] = w["tag"]
        else:
            spans.append({"start": w["start"], "end": w["end"], "last_tag": w["tag"]})
    return [text[s["start"]:s["end"]] for s in spans]


def _extract_bioes_problem_spans(text, base_dir=None):
    if len(text) <= 400:
        return _extract_bioes_problem_spans_single(text, base_dir=base_dir)

    spans = []
    parts = re.split(r"(?<=[.,;])\s+|\s+", text)
    current = []
    curr_len = 0
    for p in parts:
        if curr_len + len(p) + 1 > 350 and current:
            spans.extend(_extract_bioes_problem_spans_single(" ".join(current), base_dir=base_dir))
            current = [p]
            curr_len = len(p)
        else:
            current.append(p)
            curr_len += len(p) + 1
    if current:
        spans.extend(_extract_bioes_problem_spans_single(" ".join(current), base_dir=base_dir))
    return spans


def _extract_symptoms_with_meta(text, lang="en", base_dir=None):
    """Internal extractor returning (symptoms_list, used_nlp_path)."""
    if text is None or (isinstance(text, float) and math.isnan(text)) or pd.isna(text):
        return [], False

    original_text = str(text).strip()
    if not original_text:
        return [], False

    original_text = re.sub(r'^"?[A-Za-z0-9_ ]+\s+:\s+', '', original_text).strip('"').strip()
    whole_clean = original_text.strip(" .,;:!?-|_\"'\n\t").lower()
    if not whole_clean or whole_clean in NULL_VALUES or not any(ch.isalpha() for ch in whole_clean):
        return [], False

    # 1. Coded Data Bypass Heuristic
    is_coded_data = False
    chunks = []

    if ";" in original_text or "|" in original_text:
        is_coded_data = True
        raw_chunks = re.split(r"[;|,]+", original_text)
        for rc in raw_chunks:
            rc_strip = rc.strip()
            if not rc_strip:
                continue
            if rc_strip.isupper() and len(rc_strip.split()) > 1:
                chunks.extend(rc_strip.split())
            else:
                chunks.append(rc_strip)
    elif "_" in original_text:
        u_parts = [p.strip() for p in original_text.split("_") if p.strip()]
        if u_parts and all(len(p.split()) == 1 for p in u_parts):
            is_coded_data = True
            chunks = u_parts
    elif "," in original_text:
        c_parts = [c.strip() for c in original_text.split(",") if c.strip()]
        if c_parts:
            avg_words = sum(len(c.split()) for c in c_parts) / len(c_parts)
            max_words = max(len(c.split()) for c in c_parts)
            if avg_words < 3 and max_words <= 3:
                is_coded_data = True
                chunks = c_parts
    else:
        words = original_text.split()
        if len(words) <= 3:
            is_coded_data = True
            chunks = [original_text]
        elif original_text.isupper() and len(set(words)) <= max(3, len(words) // 2):
            is_coded_data = True
            chunks = words
        else:
            non_flag_parts = [
                p.strip()
                for p in re.split(r"\b[01]\b|(?=\b[A-Z][a-z]+)", original_text)
                if p.strip()
            ]
            if len(non_flag_parts) > 1 and len(set(non_flag_parts)) == 1 and len(non_flag_parts[0].split()) <= 3:
                is_coded_data = True
                chunks = non_flag_parts

    if is_coded_data:
        symptoms = []
        for c in chunks:
            final_word = _clean_with_spacy(c)
            if final_word:
                symptoms.append(final_word)
        return symptoms, False

    # 2. Natural Language Pipeline
    inline_coded = []
    for match in re.findall(r"\b[A-Z]{3,}(?:_[A-Z]{3,})+\b", original_text):
        for code_part in match.split("_"):
            cleaned_code = _clean_with_spacy(code_part)
            if cleaned_code:
                inline_coded.append(cleaned_code)

    text_norm = original_text.replace(";", ", ").replace("|", ", ").replace("_", ", ").lower()

    if lang != "en" and _ensure_translator_loaded(base_dir):
        try:
            tok = _TRANSLATOR_STATE["tokenizer"]
            mod = _TRANSLATOR_STATE["model"]
            tok.src_lang = lang
            encoded = tok(text_norm, return_tensors="pt")
            generated_tokens = mod.generate(
                **encoded,
                forced_bos_token_id=tok.get_lang_id("en")
            )
            target_text = tok.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        except Exception:
            target_text = text_norm
    else:
        target_text = text_norm

    raw_spans = _extract_bioes_problem_spans(target_text, base_dir=base_dir)
    symptoms = list(inline_coded)
    for span in raw_spans:
        final_word = _clean_with_spacy(span)
        if final_word:
            symptoms.append(final_word)

    return symptoms, True


def extract_symptoms_from_text(text, lang="en", base_dir=None):
    """Extracts normalized symptom names from a single cell value."""
    symptoms, _ = _extract_symptoms_with_meta(text, lang=lang, base_dir=base_dir)
    return symptoms


def _resolve_target_col_index(df, target_col="Symptoms", target_col_index=None):
    """Safely resolves a positional column index, even if column headers are duplicated."""
    if target_col_index is not None:
        idx = int(target_col_index)
        if 0 <= idx < len(df.columns):
            return idx, str(df.columns[idx])
        raise ValueError(f"Column index {idx} out of range (0..{len(df.columns) - 1}).")

    for idx, col in enumerate(df.columns):
        if str(col) == str(target_col):
            return idx, str(col)

    raise ValueError(f"Column '{target_col}' not found in DataFrame.")


def match_custom_symptom_series(series, symptom_name):
    """
    Matches a custom symptom name against a pandas Series of cell values
    using substring + >85% fuzzy token matching.
    Returns (col_title, bool_list, sample_sources).
    """
    custom_clean = str(symptom_name).strip()
    if not custom_clean:
        raise ValueError("Symptom name cannot be empty.")

    if not custom_clean.lower().startswith("symptom:"):
        keyword = custom_clean.lower()
        col_title = f"symptom: {keyword}"
    else:
        keyword = custom_clean.split(":", 1)[1].strip().lower()
        col_title = f"symptom: {keyword}"

    bool_vals = []
    sample_sources = []
    seen_samples = set()
    for _, row_val in series.items():
        if pd.isna(row_val) or not str(row_val).strip():
            bool_vals.append(False)
            continue
        raw_str = str(row_val).strip()
        cell_lower = raw_str.lower()
        matched = (keyword in cell_lower)
        if not matched:
            tokens = re.split(r"[\s,;|_]+", cell_lower)
            matched = any(_fuzzy_ratio(keyword, tok) > 85 for tok in tokens if tok)
        bool_vals.append(bool(matched))
        if matched and raw_str not in seen_samples and len(sample_sources) < 4:
            seen_samples.add(raw_str)
            sample_sources.append(raw_str)

    return col_title, bool_vals, sample_sources


def preview_symptoms_expansion(df, target_col="Symptoms", base_dir=None, target_col_index=None):
    """
    Analyzes a column in `df` and returns the dictionary of proposed symptom boolean columns
    and rich verification context without mutating `df`.
    """
    col_idx, resolved_name = _resolve_target_col_index(df, target_col=target_col, target_col_index=target_col_index)
    col_series = df.iloc[:, col_idx]

    known_symptoms = []
    new_cols_data = {}
    sample_sources = {}
    sample_sources_seen = {}
    extraction_cache = {}
    used_nlp_any = False
    non_empty_rows = 0
    unmatched_row_indices = []

    sample_texts = col_series.dropna().astype(str).head(50).tolist()
    natural_samples = [s for s in sample_texts if not s.isupper()]
    combined_sample = " ".join(natural_samples).replace(";", " ").replace("_", " ").lower()
    column_lang = "en"
    if combined_sample.strip() and HAS_LANGDETECT:
        try:
            column_lang = langdetect.detect(combined_sample)
        except Exception:
            column_lang = "en"

    for pos_idx, (_, row_val) in enumerate(col_series.items()):
        if pd.isna(row_val) or str(row_val).strip() == "":
            continue

        text = str(row_val).strip()
        clean_check = text.strip(" .,;:!?-|_\"'\n\t").lower()
        is_null_like = (not clean_check) or (clean_check in NULL_VALUES) or (not any(ch.isalpha() for ch in clean_check))
        if not is_null_like:
            non_empty_rows += 1

        if text not in extraction_cache:
            extraction_cache[text] = _extract_symptoms_with_meta(text, lang=column_lang, base_dir=base_dir)
        extracted_symptoms, used_nlp = extraction_cache[text]
        if used_nlp:
            used_nlp_any = True

        if not extracted_symptoms:
            if not is_null_like:
                unmatched_row_indices.append(pos_idx)
            continue

        for raw_sym in extracted_symptoms:
            matched_sym = None
            for known in known_symptoms:
                if _fuzzy_ratio(raw_sym, known) > 85:
                    matched_sym = known
                    break

            if not matched_sym:
                matched_sym = raw_sym
                known_symptoms.append(matched_sym)
                col_key = f"symptom: {matched_sym}"
                new_cols_data[col_key] = [False] * len(df)
                sample_sources[col_key] = []
                sample_sources_seen[col_key] = set()
            else:
                col_key = f"symptom: {matched_sym}"

            new_cols_data[col_key][pos_idx] = True
            if text not in sample_sources_seen[col_key] and len(sample_sources[col_key]) < 4:
                sample_sources_seen[col_key].add(text)
                sample_sources[col_key].append(text)

    counts = {col_name: int(sum(bool_list)) for col_name, bool_list in new_cols_data.items()}
    ner_loaded = _NER_STATE["raw_pipeline"] is not None
    translator_loaded = _TRANSLATOR_STATE["model"] is not None
    if not used_nlp_any:
        extraction_mode = "coded_bypass"
    elif ner_loaded:
        extraction_mode = "medical_ner"
    else:
        extraction_mode = "rule_fallback"

    return {
        "target_col": resolved_name,
        "target_col_index": col_idx,
        "detected_language": column_lang,
        "extraction_mode": extraction_mode,
        "ner_loaded": ner_loaded,
        "translator_loaded": translator_loaded,
        "columns": new_cols_data,
        "counts": counts,
        "sample_sources": sample_sources,
        "non_empty_rows": non_empty_rows,
        "unmatched_row_indices": unmatched_row_indices,
    }


def _truthy_bool(val):
    if isinstance(val, bool):
        return val
    if pd.isna(val):
        return False
    return str(val).strip().lower() in ("true", "1", "yes")


def expand_symptoms_dataframe(
    df,
    target_col="Symptoms",
    selected_symptom_cols=None,
    custom_symptom_cols=None,
    drop_original=True,
    base_dir=None,
    target_col_index=None,
    cached_preview=None,
    column_renames=None,
    return_details=False,
):
    """
    Expands `target_col` into boolean `symptom: <name>` columns, inserting them IN PLACE
    at the position of `target_col` (replacing `target_col` when `drop_original=True`, or
    immediately following it when `drop_original=False`).

    If `selected_symptom_cols` is provided, only keeps those generated columns.
    If `custom_symptom_cols` is provided, matches rows via substring + fuzzy (>85%).
    If `cached_preview` is provided, reuses its extracted columns without re-running NER.
    If `column_renames` is provided ({old_name: new_name}), renames generated columns cleanly.
    """
    col_idx, resolved_name = _resolve_target_col_index(df, target_col=target_col, target_col_index=target_col_index)

    if cached_preview is not None and "columns" in cached_preview:
        raw_cols_data = {k: list(v) for k, v in cached_preview["columns"].items()}
    else:
        preview = preview_symptoms_expansion(df, target_col=resolved_name, base_dir=base_dir, target_col_index=col_idx)
        raw_cols_data = preview["columns"]

    # Preserve selection order if selected_symptom_cols is provided
    ordered_cols_data = {}
    if selected_symptom_cols is not None:
        selected_set = set(selected_symptom_cols)
        for k, v in raw_cols_data.items():
            if k in selected_set:
                ordered_cols_data[k] = list(v)
    else:
        for k, v in raw_cols_data.items():
            ordered_cols_data[k] = list(v)

    # Apply optional user renames (merging via logical OR if two names collide)
    renames = column_renames or {}
    final_new_cols = {}
    for orig_name, bool_list in ordered_cols_data.items():
        new_name = str(renames.get(orig_name, orig_name)).strip() or orig_name
        if new_name in final_new_cols:
            final_new_cols[new_name] = [a or b for a, b in zip(final_new_cols[new_name], bool_list)]
        else:
            final_new_cols[new_name] = list(bool_list)

    # Add any custom user-defined symptom columns
    col_series = df.iloc[:, col_idx]
    if custom_symptom_cols:
        for custom_raw in custom_symptom_cols:
            custom_clean = str(custom_raw).strip()
            if not custom_clean:
                continue
            col_title, bool_vals, _ = match_custom_symptom_series(col_series, custom_clean)
            target_title = str(renames.get(col_title, col_title)).strip() or col_title
            if target_title in final_new_cols:
                final_new_cols[target_title] = [a or b for a, b in zip(final_new_cols[target_title], bool_vals)]
            else:
                final_new_cols[target_title] = bool_vals

    # Detect collisions with existing columns outside `col_idx` (e.g. splitting a second Symptoms column)
    existing_lower_to_pos = {}
    for pos, cname in enumerate(df.columns):
        if pos == col_idx:
            continue
        existing_lower_to_pos[str(cname).lower()] = pos

    merged_updates = {}
    to_insert = []
    for cname, bool_list in final_new_cols.items():
        if cname.lower() in existing_lower_to_pos:
            exist_pos = existing_lower_to_pos[cname.lower()]
            old_vals = [_truthy_bool(v) for v in df.iloc[:, exist_pos].tolist()]
            merged_updates[exist_pos] = [a or b for a, b in zip(old_vals, bool_list)]
        else:
            to_insert.append((cname, bool_list))

    # Build output DataFrame positionally so new symptom columns replace/follow `col_idx` IN PLACE
    parts = []
    final_headers = []
    row_index = df.index

    for pos in range(col_idx):
        if pos in merged_updates:
            parts.append(pd.Series(merged_updates[pos], index=row_index))
        else:
            parts.append(df.iloc[:, pos].copy())
        final_headers.append(df.columns[pos])

    if not drop_original:
        parts.append(df.iloc[:, col_idx].copy())
        final_headers.append(df.columns[col_idx])

    insert_pos = len(parts)
    inserted_names = []
    for cname, bool_list in to_insert:
        parts.append(pd.Series(bool_list, index=row_index))
        final_headers.append(cname)
        inserted_names.append(cname)

    for pos in range(col_idx + 1, len(df.columns)):
        if pos in merged_updates:
            parts.append(pd.Series(merged_updates[pos], index=row_index))
        else:
            parts.append(df.iloc[:, pos].copy())
        final_headers.append(df.columns[pos])

    if parts:
        out_df = pd.concat(parts, axis=1)
        out_df.columns = final_headers
    else:
        out_df = pd.DataFrame(index=row_index)

    if return_details:
        details = {
            "target_col_index": col_idx,
            "drop_original": bool(drop_original),
            "insert_pos": insert_pos,
            "inserted_cols": inserted_names,
            "merged_old_positions": sorted(merged_updates.keys()),
        }
        return out_df, details
    return out_df
