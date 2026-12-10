"""
WHO Epidemiological Table Annotator — Web GUI Server.
Zero-dependency HTTP/REST backend using Python's standard library (http.server)
so it runs out-of-the-box on any hardware without extra web framework dependencies.

Features:
  - Upload CSV files or load bundled WHO sample datasets (Cholera, Hepatitis)
  - Annotate with Hybrid Routing (RECA + LLM or RF Substitute + LLM) or Pure Local (RECA / RF)
  - Configurable optimal hyperparameter presets (Pareto knee-point vs Max Macro F1)
  - Non-invasive in-table Symptoms suggestion & side-by-side inline verification preview
  - In-place replacement of Symptoms columns with normalized boolean `symptom: <name>` columns
  - Full state history with Undo / Revert (Ctrl + Z) and Redo (Ctrl + Y)
  - Clean, professional WHO-themed responsive interface with CSV export
"""

import os
import io
import sys
import copy
import json
import time
import uuid
import threading
import webbrowser
import argparse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import pandas as pd

if getattr(sys, "frozen", False):
    BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.hybrid_router import (
    HybridAnnotatorEngine,
    HYPERPARAMETER_PRESETS,
    AnnotationCancelledError,
)
from src.symptom_pipeline import (
    preview_symptoms_expansion,
    expand_symptoms_dataframe,
    match_custom_symptom_series,
)

ENGINE = HybridAnnotatorEngine(base_dir=BASE_DIR)
MAX_PREVIEW_ROWS = 50
SESSION_LOCK = threading.RLock()


def _is_disconnect_error(exc):
    """Returns True when an exception indicates the browser/client already closed the socket."""
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
        return True
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        err = getattr(exc, "errno", None)
        if winerr in (10053, 10054) or err in (32, 54, 104):
            return True
    return False


def _col_fingerprint(df, col_idx):
    """Lightweight fingerprint to validate cached symptom preview against current DataFrame column."""
    sample = df.iloc[:15, col_idx].fillna("").astype(str).tolist()
    return (col_idx, len(df), str(df.columns[col_idx]), tuple(sample))


class SessionStore:
    """Manages active table state and full Undo/Redo snapshot history (Ctrl + Z)."""
    def __init__(self):
        self.filename = None
        self.df = None
        self.columns_meta = []
        self.annotation_info = {}
        self.undo_stack = []
        self.redo_stack = []
        self.last_symptom_preview = None
        self.version = 0

    def _snapshot(self, action_label="Edit"):
        if self.df is None:
            return None
        return {
            "action_label": action_label,
            "filename": self.filename,
            "df": self.df.copy(deep=True),
            "columns_meta": copy.deepcopy(self.columns_meta),
            "annotation_info": copy.deepcopy(self.annotation_info),
        }

    def push_undo(self, action_label="Edit"):
        snap = self._snapshot(action_label)
        if snap is not None:
            self.undo_stack.append(snap)
            if len(self.undo_stack) > 40:
                self.undo_stack.pop(0)
            self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack or self.df is None:
            return False, "Nothing to undo."
        current_snap = self._snapshot("Current")
        prev = self.undo_stack.pop()
        if current_snap is not None:
            self.redo_stack.append(current_snap)
        self.filename = prev["filename"]
        self.df = prev["df"]
        self.columns_meta = prev["columns_meta"]
        self.annotation_info = prev["annotation_info"]
        self.last_symptom_preview = None
        self.version += 1
        return True, f"Reverted: {prev['action_label']}"

    def redo(self):
        if not self.redo_stack or self.df is None:
            return False, "Nothing to redo."
        current_snap = self._snapshot("Redo")
        nxt = self.redo_stack.pop()
        if current_snap is not None:
            self.undo_stack.append(current_snap)
        self.filename = nxt["filename"]
        self.df = nxt["df"]
        self.columns_meta = nxt["columns_meta"]
        self.annotation_info = nxt["annotation_info"]
        self.last_symptom_preview = None
        self.version += 1
        return True, f"Restored: {nxt['action_label']}"

    def to_payload(self, max_preview_rows=MAX_PREVIEW_ROWS):
        if self.df is None:
            return {"loaded": False, "undo_count": 0, "redo_count": 0}

        preview_df = self.df.head(max_preview_rows).fillna("")
        rows = []
        for _, r in preview_df.iterrows():
            rows.append([str(val) for val in r.values])

        # Sync columns_meta with current df.columns if needed
        if len(self.columns_meta) != len(self.df.columns):
            new_meta = []
            for idx, col_name in enumerate(self.df.columns):
                new_meta.append({
                    "col_index": idx,
                    "original_header": str(col_name),
                    "current_header": str(col_name),
                    "predicted_label": "Symptom" if str(col_name).startswith("symptom:") else str(col_name),
                    "confidence": 1.0,
                    "num_different_answers": 1,
                    "triggers": [],
                    "routed_to": "Symptom Pipeline" if str(col_name).startswith("symptom:") else "User",
                    "status": "accepted" if str(col_name).startswith("symptom:") else "original",
                    "alternatives": [],
                })
            self.columns_meta = new_meta

        symptoms_candidates = []
        for c in self.columns_meta:
            cur_h = c.get("current_header", "").strip()
            pred_l = c.get("predicted_label", "").strip()
            if cur_h.lower() == "symptoms" or pred_l == "Symptoms":
                col_i = c["col_index"]
                non_empty = int(
                    self.df.iloc[:, col_i]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .ne("")
                    .sum()
                )
                symptoms_candidates.append({
                    "col_index": col_i,
                    "header": cur_h,
                    "original_header": c.get("original_header", cur_h),
                    "predicted_label": pred_l,
                    "non_empty_count": non_empty,
                })

        return {
            "loaded": True,
            "filename": self.filename,
            "total_rows": len(self.df),
            "total_cols": len(self.df.columns),
            "max_preview_rows": max_preview_rows,
            "preview_rows": rows,
            "columns_meta": self.columns_meta,
            "annotation_info": self.annotation_info,
            "symptoms_candidates": symptoms_candidates,
            "undo_count": len(self.undo_stack),
            "redo_count": len(self.redo_stack),
            "last_undo_label": self.undo_stack[-1]["action_label"] if self.undo_stack else None,
        }


SESSION = SessionStore()


def _apply_annotation_result_locked(res, params):
    """Applies ENGINE.annotate_dataframe output onto SESSION (caller must hold SESSION_LOCK)."""
    mode = params.get("mode", "reca_pareto")
    auto_apply = bool(params.get("auto_apply_predictions", False))

    new_meta = []
    new_df_cols = list(SESSION.df.columns)
    for idx, col_rep in enumerate(res["columns"]):
        prev_meta = SESSION.columns_meta[idx] if idx < len(SESSION.columns_meta) else None
        orig_h = prev_meta["original_header"] if prev_meta else col_rep["original_header"]
        prev_curr_h = prev_meta["current_header"] if prev_meta else orig_h
        prev_status = prev_meta.get("status", "original") if prev_meta else "original"
        is_generated_sym = str(orig_h).strip().lower().startswith("symptom:")
        pred_lbl = col_rep["predicted_label"]

        if auto_apply and not is_generated_sym:
            curr_h = pred_lbl
        elif prev_status == "accepted" and not is_generated_sym:
            # If user had accepted an earlier model's prediction (not a manual override),
            # upgrade the active header to the new pipeline's prediction too.
            curr_h = pred_lbl
        else:
            curr_h = prev_curr_h

        if curr_h == pred_lbl:
            status = "accepted"
        elif prev_status == "overridden":
            status = "overridden"
        else:
            status = "recommended"

        new_df_cols[idx] = curr_h
        new_meta.append({
            "col_index": idx,
            "original_header": orig_h,
            "current_header": curr_h,
            "predicted_label": pred_lbl,
            "local_candidate": col_rep["local_candidate"],
            "confidence": col_rep["confidence"],
            "num_different_answers": col_rep["num_different_answers"],
            "triggers": col_rep["triggers"],
            "needs_escalation": col_rep["needs_escalation"],
            "routed_to": col_rep["routed_to"],
            "status": status,
            "alternatives": col_rep["alternatives"],
        })

    SESSION.df.columns = new_df_cols
    SESSION.columns_meta = new_meta
    SESSION.last_symptom_preview = None
    SESSION.annotation_info = {
        "annotated": True,
        "mode": mode,
        "backbone_used": res["backbone_used"],
        "hybrid_enabled": res["hybrid_enabled"],
        "llm_model": res.get("llm_model"),
        "thinking_level": res.get("thinking_level"),
        "prompt_strategy": res.get("prompt_strategy", params.get("prompt_strategy", "column_wise")),
        "conf_threshold": res["conf_threshold"],
        "ensemble_tolerance": res["ensemble_tolerance"],
        "use_weak_classes": res["use_weak_classes"],
        "use_soft_penalty": res["use_soft_penalty"],
        "fallback_notice": res["fallback_notice"],
        "llm_error_notice": res.get("llm_error_notice"),
        "routed_llm_count": res["routed_llm_count"],
        "routed_local_count": res["routed_local_count"],
        "gemini_tokens": res.get("gemini_tokens", {}),
        "detected_symptoms_columns": res["detected_symptoms_columns"],
    }


class AnnotationJobManager:
    """
    Runs column-type annotation jobs asynchronously in background threads with live
    progress polling and cancellation so long Hybrid/Gemini runs never hit browser
    HTTP socket timeouts or race against newer pipeline runs.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}
        self._active_job_id = None

    def cancel_active(self):
        with self._lock:
            if self._active_job_id and self._active_job_id in self._jobs:
                prev = self._jobs[self._active_job_id]
                if prev["status"] == "running":
                    prev["cancel_event"].set()
                    prev["status"] = "cancelled"
                    prev["message"] = "Superseded by a newer request."
                self._active_job_id = None

    def cancel_job(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job["status"] == "running":
                job["cancel_event"].set()
                job["status"] = "cancelled"
                job["message"] = "Cancelled by user."
            if self._active_job_id == job_id:
                self._active_job_id = None
            return True

    def start_job(self, params, push_undo_label=None):
        with SESSION_LOCK:
            if SESSION.df is None:
                raise ValueError("Please upload a CSV file first.")
            eval_df = SESSION.df.copy()
            if len(SESSION.columns_meta) == len(eval_df.columns):
                eval_df.columns = [c["original_header"] for c in SESSION.columns_meta]
            table_name = os.path.splitext(SESSION.filename)[0] if SESSION.filename else None
            base_version = SESSION.version

        self.cancel_active()

        job_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        job = {
            "job_id": job_id,
            "status": "running",
            "phase": "starting",
            "progress_done": 0,
            "progress_total": len(eval_df.columns),
            "message": f"Starting annotation ({params.get('mode', 'reca_pareto')})...",
            "started_at": time.time(),
            "finished_at": None,
            "error": None,
            "cancel_event": cancel_event,
            "session": None,
        }
        with self._lock:
            # Prune old completed jobs to keep memory bounded
            if len(self._jobs) > 25:
                for old_id in list(self._jobs.keys())[:-15]:
                    if old_id != self._active_job_id:
                        self._jobs.pop(old_id, None)
            self._jobs[job_id] = job
            self._active_job_id = job_id

        def _progress_cb(done, total, phase, message):
            with self._lock:
                if job["status"] == "running":
                    job["progress_done"] = int(done)
                    job["progress_total"] = int(total)
                    job["phase"] = str(phase)
                    job["message"] = str(message)

        def _worker():
            try:
                res = ENGINE.annotate_dataframe(
                    eval_df,
                    mode=params.get("mode", "reca_pareto"),
                    conf_threshold=params.get("conf_threshold", None),
                    ensemble_tolerance=params.get("ensemble_tolerance", None),
                    use_weak_classes=params.get("use_weak_classes", None),
                    use_soft_penalty=params.get("use_soft_penalty", None),
                    api_key=params.get("api_key", None),
                    llm_model=(params.get("llm_model") or None),
                    prompt_strategy=params.get("prompt_strategy", "column_wise"),
                    thinking_level=params.get("thinking_level", "medium"),
                    table_name=table_name,
                    progress_callback=_progress_cb,
                    cancel_event=cancel_event,
                )
                if cancel_event.is_set():
                    raise AnnotationCancelledError("Annotation job was cancelled.")

                with SESSION_LOCK:
                    if cancel_event.is_set() or SESSION.version != base_version:
                        raise AnnotationCancelledError("Table changed while annotation was running.")
                    if push_undo_label:
                        SESSION.push_undo(push_undo_label)
                    _apply_annotation_result_locked(res, params)
                    payload = SESSION.to_payload()

                with self._lock:
                    if job["status"] == "running":
                        job["status"] = "done"
                        job["phase"] = "done"
                        job["message"] = "Annotation complete."
                        job["finished_at"] = time.time()
                        job["session"] = payload
                    if self._active_job_id == job_id:
                        self._active_job_id = None
            except AnnotationCancelledError as ce:
                with self._lock:
                    job["status"] = "cancelled"
                    job["message"] = str(ce)
                    job["finished_at"] = time.time()
                    if self._active_job_id == job_id:
                        self._active_job_id = None
            except Exception as e:
                import traceback
                traceback.print_exc()
                with self._lock:
                    job["status"] = "error"
                    job["error"] = str(e)
                    job["message"] = f"Error: {e}"
                    job["finished_at"] = time.time()
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return job_id

    def get_job(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            now = job["finished_at"] or time.time()
            out = {
                "ok": True,
                "job_id": job["job_id"],
                "status": job["status"],
                "phase": job["phase"],
                "progress_done": job["progress_done"],
                "progress_total": job["progress_total"],
                "message": job["message"],
                "elapsed_sec": round(now - job["started_at"], 1),
                "error": job["error"],
            }
            if job["status"] == "done" and job["session"] is not None:
                out["session"] = job["session"]
            return out


JOB_MANAGER = AnnotationJobManager()


def read_csv_bytes(raw_bytes):
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            text = raw_bytes.decode(enc)
            return pd.read_csv(io.StringIO(text), dtype=str)
        except Exception:
            continue
    raise ValueError("Unable to parse CSV file. Please ensure it is a valid comma-separated file.")


class AnnotatorHTTPRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Quiet clean logging
        pass

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            if _is_disconnect_error(exc):
                return
            raise

    def _send_file(self, filepath, content_type):
        if not os.path.isfile(filepath):
            self.send_error(404, "File Not Found")
            return
        with open(filepath, "rb") as f:
            content = f.read()
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
        except Exception as exc:
            if _is_disconnect_error(exc):
                return
            raise

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(os.path.join(BASE_DIR, "templates", "index.html"), "text/html; charset=utf-8")
        elif path.startswith("/static/"):
            rel = path[len("/static/"):]
            full_path = os.path.abspath(os.path.join(BASE_DIR, "static", rel))
            if not full_path.startswith(os.path.abspath(os.path.join(BASE_DIR, "static"))):
                self.send_error(403)
                return
            ext = os.path.splitext(full_path)[1].lower()
            ctype = {
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".svg": "image/svg+xml",
                ".png": "image/png",
            }.get(ext, "application/octet-stream")
            self._send_file(full_path, ctype)
        elif path == "/api/status":
            hw = ENGINE.get_hardware_status()
            samples_dir = os.path.join(BASE_DIR, "sample_data")
            samples = []
            if os.path.isdir(samples_dir):
                samples = sorted([f for f in os.listdir(samples_dir) if f.endswith(".csv")])
            hw["sample_files"] = samples
            with SESSION_LOCK:
                hw["session"] = SESSION.to_payload()
            self._send_json(hw)
        elif path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/"):].strip("/")
            job_info = JOB_MANAGER.get_job(job_id)
            if not job_info:
                self._send_json({"ok": False, "error": f"Unknown job '{job_id}'."}, status=404)
            else:
                self._send_json(job_info)
        elif path == "/api/export":
            if SESSION.df is None:
                self.send_error(400, "No CSV loaded")
                return
            qs = parse_qs(parsed.query)
            export_format = qs.get("format", ["renamed"])[0]
            out_df = SESSION.df.copy()

            if len(SESSION.columns_meta) == len(out_df.columns):
                if export_format == "renamed":
                    new_cols = [c["current_header"] for c in SESSION.columns_meta]
                    out_df.columns = new_cols
                elif export_format == "combined":
                    new_cols = []
                    for c in SESSION.columns_meta:
                        orig = c["original_header"]
                        curr = c["current_header"]
                        if orig != curr:
                            new_cols.append(f"{orig} ({curr})")
                        else:
                            new_cols.append(curr)
                    out_df.columns = new_cols

            csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
            base_name = os.path.splitext(SESSION.filename or "dataset")[0]
            safe_base = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".", " ")) else "_" for ch in base_name).strip() or "dataset"
            dl_name = f"{safe_base}_annotated.csv"
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
            self.send_header("Content-Length", str(len(csv_bytes)))
            try:
                self.end_headers()
                self.wfile.write(csv_bytes)
            except Exception as exc:
                if not _is_disconnect_error(exc):
                    raise
        else:
            self.send_error(404, "Endpoint not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as e:
            self._send_json({"ok": False, "error": f"Invalid JSON request: {e}"}, status=400)
            return

        try:
            if path == "/api/upload":
                filename = body.get("filename", "uploaded.csv")
                csv_content = body.get("content", "")
                if not csv_content:
                    self._send_json({"ok": False, "error": "Empty CSV content."}, status=400)
                    return

                df = read_csv_bytes(csv_content.encode("utf-8"))
                JOB_MANAGER.cancel_active()
                with SESSION_LOCK:
                    if SESSION.df is not None:
                        SESSION.push_undo(f"Load file '{filename}'")
                    else:
                        SESSION.undo_stack.clear()
                        SESSION.redo_stack.clear()

                    SESSION.filename = filename
                    SESSION.df = df
                    SESSION.last_symptom_preview = None
                    SESSION.version += 1
                    SESSION.columns_meta = [
                        {
                            "col_index": i,
                            "original_header": str(col),
                            "current_header": str(col),
                            "predicted_label": str(col),
                            "confidence": None,
                            "num_different_answers": None,
                            "triggers": [],
                            "routed_to": "Not annotated yet",
                            "status": "original",
                            "alternatives": [],
                        }
                        for i, col in enumerate(df.columns)
                    ]
                    SESSION.annotation_info = {"annotated": False}

                # Auto-annotate if requested in upload payload
                if body.get("auto_annotate", True):
                    if body.get("async_annotate", False):
                        job_id = JOB_MANAGER.start_job(body, push_undo_label=None)
                        with SESSION_LOCK:
                            payload = SESSION.to_payload()
                        self._send_json({"ok": True, "job_id": job_id, "session": payload})
                        return
                    self._run_annotation_internal(body)

                with SESSION_LOCK:
                    payload = SESSION.to_payload()
                self._send_json({"ok": True, "session": payload})

            elif path == "/api/load_sample":
                sample_name = body.get("sample_name", "")
                sample_path = os.path.join(BASE_DIR, "sample_data", os.path.basename(sample_name))
                if not os.path.isfile(sample_path):
                    self._send_json({"ok": False, "error": f"Sample '{sample_name}' not found."}, status=404)
                    return

                with open(sample_path, "rb") as f:
                    df = read_csv_bytes(f.read())

                JOB_MANAGER.cancel_active()
                with SESSION_LOCK:
                    if SESSION.df is not None:
                        SESSION.push_undo(f"Load sample '{sample_name}'")
                    else:
                        SESSION.undo_stack.clear()
                        SESSION.redo_stack.clear()

                    SESSION.filename = sample_name
                    SESSION.df = df
                    SESSION.last_symptom_preview = None
                    SESSION.version += 1
                    SESSION.columns_meta = [
                        {
                            "col_index": i,
                            "original_header": str(col),
                            "current_header": str(col),
                            "predicted_label": str(col),
                            "confidence": None,
                            "num_different_answers": None,
                            "triggers": [],
                            "routed_to": "Not annotated yet",
                            "status": "original",
                            "alternatives": [],
                        }
                        for i, col in enumerate(df.columns)
                    ]
                    SESSION.annotation_info = {"annotated": False}

                if body.get("auto_annotate", True):
                    if body.get("async_annotate", False):
                        job_id = JOB_MANAGER.start_job(body, push_undo_label=None)
                        with SESSION_LOCK:
                            payload = SESSION.to_payload()
                        self._send_json({"ok": True, "job_id": job_id, "session": payload})
                        return
                    self._run_annotation_internal(body)

                with SESSION_LOCK:
                    payload = SESSION.to_payload()
                self._send_json({"ok": True, "session": payload})

            elif path == "/api/annotate/start":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "Please upload a CSV file first."}, status=400)
                    return
                mode_lbl = body.get("mode", "reca_pareto")
                job_id = JOB_MANAGER.start_job(body, push_undo_label=f"Run Annotation ({mode_lbl})")
                self._send_json({"ok": True, "job_id": job_id})

            elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = path[len("/api/jobs/"):-len("/cancel")].strip("/")
                cancelled = JOB_MANAGER.cancel_job(job_id)
                self._send_json({"ok": True, "cancelled": cancelled})

            elif path == "/api/annotate":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "Please upload a CSV file first."}, status=400)
                    return
                JOB_MANAGER.cancel_active()
                with SESSION_LOCK:
                    SESSION.push_undo("Run Column Type Annotation")
                    SESSION.last_symptom_preview = None
                self._run_annotation_internal(body)
                with SESSION_LOCK:
                    payload = SESSION.to_payload()
                self._send_json({"ok": True, "session": payload})

            elif path == "/api/override":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                col_idx = int(body.get("col_index", -1))
                new_header = str(body.get("new_header", "")).strip()
                new_status = str(body.get("status", "overridden"))

                if not (0 <= col_idx < len(SESSION.columns_meta)):
                    self._send_json({"ok": False, "error": "Column index out of range."}, status=400)
                    return
                if not new_header:
                    self._send_json({"ok": False, "error": "Column header cannot be empty."}, status=400)
                    return

                old_header = SESSION.columns_meta[col_idx]["current_header"]
                if old_header != new_header or SESSION.columns_meta[col_idx].get("status") != new_status:
                    SESSION.push_undo(f"Change column #{col_idx + 1} ('{old_header}' -> '{new_header}')")
                    SESSION.columns_meta[col_idx]["current_header"] = new_header
                    SESSION.columns_meta[col_idx]["status"] = new_status
                    cols = list(SESSION.df.columns)
                    cols[col_idx] = new_header
                    SESSION.df.columns = cols

                self._send_json({"ok": True, "session": SESSION.to_payload()})

            elif path == "/api/bulk_accept":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                action = body.get("action", "accept_all")
                SESSION.push_undo("Accept All Predictions" if action == "accept_all" else "Reset All to Original Headers")
                cols = list(SESSION.df.columns)
                for idx, c in enumerate(SESSION.columns_meta):
                    if action == "accept_all":
                        c["current_header"] = c["predicted_label"]
                        c["status"] = "accepted"
                    else:
                        c["current_header"] = c["original_header"]
                        c["status"] = "original"
                    cols[idx] = c["current_header"]
                SESSION.df.columns = cols
                self._send_json({"ok": True, "session": SESSION.to_payload()})

            elif path == "/api/delete_column":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                col_idx = int(body.get("col_index", -1))
                if not (0 <= col_idx < len(SESSION.columns_meta)):
                    self._send_json({"ok": False, "error": "Invalid column index."}, status=400)
                    return
                col_title = SESSION.columns_meta[col_idx]["current_header"]
                JOB_MANAGER.cancel_active()
                SESSION.push_undo(f"Remove column '{col_title}'")
                SESSION.last_symptom_preview = None
                SESSION.version += 1
                # Drop positional column
                keep_positions = [i for i in range(len(SESSION.df.columns)) if i != col_idx]
                SESSION.df = SESSION.df.iloc[:, keep_positions].copy()
                SESSION.columns_meta.pop(col_idx)
                for i, c in enumerate(SESSION.columns_meta):
                    c["col_index"] = i
                self._send_json({"ok": True, "session": SESSION.to_payload()})

            elif path == "/api/add_custom_symptom_column":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                symptom_name = str(body.get("symptom_name", "")).strip()
                default_val = bool(body.get("default_value", False))
                source_col_idx = body.get("source_col_index", None)
                if not symptom_name:
                    self._send_json({"ok": False, "error": "Please enter a symptom name."}, status=400)
                    return

                col_title = symptom_name if symptom_name.lower().startswith("symptom:") else f"symptom: {symptom_name.lower()}"
                col_title = f"symptom: {col_title.split(':', 1)[1].strip().lower()}"

                JOB_MANAGER.cancel_active()
                SESSION.push_undo(f"Add symptom column '{col_title}'")
                SESSION.last_symptom_preview = None
                SESSION.version += 1

                valid_src = (source_col_idx is not None and 0 <= int(source_col_idx) < len(SESSION.df.columns))
                if valid_src:
                    src_idx = int(source_col_idx)
                    col_title, bool_vals, _ = match_custom_symptom_series(SESSION.df.iloc[:, src_idx], symptom_name)
                    vals = ["True" if b else "False" for b in bool_vals]
                else:
                    src_idx = None
                    vals = ["True" if default_val else "False"] * len(SESSION.df)

                # Check if a column with the same name already exists to avoid desyncing columns_meta
                existing_idx = None
                for idx, c in enumerate(SESSION.columns_meta):
                    if c["current_header"].strip().lower() == col_title.lower():
                        existing_idx = idx
                        break

                new_series = pd.Series(vals, index=SESSION.df.index)
                if existing_idx is not None:
                    parts = [
                        (new_series if i == existing_idx else SESSION.df.iloc[:, i].copy())
                        for i in range(len(SESSION.df.columns))
                    ]
                    headers = list(SESSION.df.columns)
                    headers[existing_idx] = col_title
                    SESSION.df = pd.concat(parts, axis=1)
                    SESSION.df.columns = headers
                    SESSION.columns_meta[existing_idx]["current_header"] = col_title
                    SESSION.columns_meta[existing_idx]["routed_to"] = "Custom Symptom Updated"
                    insert_pos = existing_idx
                else:
                    # Insert right after scanned source column if provided, else append at end
                    insert_pos = (src_idx + 1) if valid_src else len(SESSION.df.columns)
                    parts = []
                    headers = []
                    for i in range(insert_pos):
                        parts.append(SESSION.df.iloc[:, i].copy())
                        headers.append(SESSION.df.columns[i])
                    parts.append(new_series)
                    headers.append(col_title)
                    for i in range(insert_pos, len(SESSION.df.columns)):
                        parts.append(SESSION.df.iloc[:, i].copy())
                        headers.append(SESSION.df.columns[i])
                    SESSION.df = pd.concat(parts, axis=1)
                    SESSION.df.columns = headers

                    new_entry = {
                        "col_index": insert_pos,
                        "original_header": col_title,
                        "current_header": col_title,
                        "predicted_label": "Symptom",
                        "confidence": 1.0,
                        "num_different_answers": 1,
                        "triggers": [],
                        "routed_to": "Custom Symptom Added",
                        "status": "accepted",
                        "alternatives": [{"label": "Symptom", "prob": 1.0}, {"label": "Boolean", "prob": 0.0}],
                    }
                    SESSION.columns_meta.insert(insert_pos, new_entry)
                    for i, c in enumerate(SESSION.columns_meta):
                        c["col_index"] = i

                self._send_json({"ok": True, "insert_pos": insert_pos, "session": SESSION.to_payload()})

            elif path == "/api/symptoms/preview":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                col_idx = body.get("col_index", None)
                if col_idx is not None and 0 <= int(col_idx) < len(SESSION.df.columns):
                    col_idx = int(col_idx)
                    target_col = str(SESSION.df.columns[col_idx])
                else:
                    col_idx = None
                    target_col = None
                    # Find first column predicted as Symptoms or named Symptoms
                    for idx, c in enumerate(SESSION.columns_meta):
                        if c["current_header"].lower() == "symptoms" or c["predicted_label"] == "Symptoms":
                            target_col = str(SESSION.df.columns[idx])
                            col_idx = idx
                            break

                if col_idx is None:
                    self._send_json({"ok": False, "error": "No 'Symptoms' column found to extract."}, status=400)
                    return

                preview = preview_symptoms_expansion(
                    SESSION.df,
                    target_col=target_col,
                    base_dir=BASE_DIR,
                    target_col_index=col_idx,
                )
                SESSION.last_symptom_preview = {
                    "col_index": col_idx,
                    "fingerprint": _col_fingerprint(SESSION.df, col_idx),
                    "target_col": target_col,
                    "detected_language": preview["detected_language"],
                    "columns": preview["columns"],
                    "counts": preview["counts"],
                }

                # Prepare rich per-column verification data + row-aligned preview booleans
                generated_list = []
                for col_name, count in preview["counts"].items():
                    bool_vec = preview["columns"][col_name]
                    generated_list.append({
                        "name": col_name,
                        "true_count": count,
                        "total_rows": len(SESSION.df),
                        "sample_sources": preview["sample_sources"].get(col_name, []),
                        "preview_values": [bool(v) for v in bool_vec[:MAX_PREVIEW_ROWS]],
                    })

                unmatched_indices = preview["unmatched_row_indices"]
                col_series = SESSION.df.iloc[:, col_idx]
                unmatched_samples = []
                for r_idx in unmatched_indices[:15]:
                    unmatched_samples.append({
                        "row_num": r_idx + 1,
                        "text": str(col_series.iloc[r_idx]).strip(),
                    })

                self._send_json({
                    "ok": True,
                    "col_index": col_idx,
                    "target_col": target_col,
                    "detected_language": preview["detected_language"],
                    "extraction_mode": preview["extraction_mode"],
                    "ner_loaded": preview["ner_loaded"],
                    "translator_loaded": preview["translator_loaded"],
                    "non_empty_rows": preview["non_empty_rows"],
                    "total_rows": len(SESSION.df),
                    "unmatched_count": len(unmatched_indices),
                    "unmatched_preview_rows": [r for r in unmatched_indices if r < MAX_PREVIEW_ROWS],
                    "unmatched_samples": unmatched_samples,
                    "generated_columns": generated_list,
                })

            elif path == "/api/symptoms/preview_custom":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                col_idx = int(body.get("col_index", -1))
                symptom_name = str(body.get("symptom_name", "")).strip()
                if not (0 <= col_idx < len(SESSION.df.columns)):
                    self._send_json({"ok": False, "error": "Invalid Symptoms column index."}, status=400)
                    return
                if not symptom_name:
                    self._send_json({"ok": False, "error": "Please enter a symptom name."}, status=400)
                    return

                col_title, bool_vals, sample_sources = match_custom_symptom_series(
                    SESSION.df.iloc[:, col_idx], symptom_name
                )
                self._send_json({
                    "ok": True,
                    "column": {
                        "name": col_title,
                        "true_count": int(sum(bool_vals)),
                        "total_rows": len(SESSION.df),
                        "sample_sources": sample_sources,
                        "preview_values": [bool(v) for v in bool_vals[:MAX_PREVIEW_ROWS]],
                    },
                })

            elif path == "/api/symptoms/apply":
                if SESSION.df is None:
                    self._send_json({"ok": False, "error": "No active CSV."}, status=400)
                    return
                col_idx = int(body.get("col_index", -1))
                selected_cols = body.get("selected_columns", [])
                custom_cols = body.get("custom_columns", [])
                column_renames = body.get("column_renames", {}) or {}
                drop_original = bool(body.get("drop_original", True))

                if not (0 <= col_idx < len(SESSION.df.columns)):
                    self._send_json({"ok": False, "error": "Invalid Symptoms column index."}, status=400)
                    return

                target_col = str(SESSION.df.columns[col_idx])
                SESSION.push_undo(f"Expand Symptoms column '{target_col}'")

                # Reuse cached preview if column contents haven't changed (makes Apply instant!)
                cached_preview = None
                if (
                    SESSION.last_symptom_preview is not None
                    and SESSION.last_symptom_preview.get("fingerprint") == _col_fingerprint(SESSION.df, col_idx)
                ):
                    cached_preview = SESSION.last_symptom_preview

                expanded_df, details = expand_symptoms_dataframe(
                    SESSION.df,
                    target_col=target_col,
                    selected_symptom_cols=selected_cols,
                    custom_symptom_cols=custom_cols,
                    drop_original=drop_original,
                    base_dir=BASE_DIR,
                    target_col_index=col_idx,
                    cached_preview=cached_preview,
                    column_renames=column_renames,
                    return_details=True,
                )

                # Format newly inserted and merged boolean columns as "True"/"False" strings positionally
                insert_pos = details["insert_pos"]
                inserted_cols = details["inserted_cols"]
                inserted_set = set(range(insert_pos, insert_pos + len(inserted_cols)))

                # Map old merged positions to new positional indices
                merged_new_positions = set()
                shift = len(inserted_cols) - (1 if drop_original else 0)
                for old_pos in details["merged_old_positions"]:
                    if old_pos < col_idx:
                        merged_new_positions.add(old_pos)
                    elif old_pos > col_idx:
                        merged_new_positions.add(old_pos + shift)

                for pos in inserted_set.union(merged_new_positions):
                    expanded_df.iloc[:, pos] = expanded_df.iloc[:, pos].map(lambda v: "True" if bool(v) else "False")

                # Rebuild columns_meta positionally so duplicate headers elsewhere are never clobbered
                old_meta = SESSION.columns_meta
                new_meta = []
                for pos in range(col_idx):
                    new_meta.append(copy.deepcopy(old_meta[pos]))
                if not drop_original:
                    new_meta.append(copy.deepcopy(old_meta[col_idx]))
                for col_name in inserted_cols:
                    new_meta.append({
                        "col_index": 0,
                        "original_header": str(col_name),
                        "current_header": str(col_name),
                        "predicted_label": "Symptom",
                        "confidence": 1.0,
                        "num_different_answers": 1,
                        "triggers": [],
                        "routed_to": "Symptom Extraction Pipeline",
                        "status": "accepted",
                        "alternatives": [{"label": "Symptom", "prob": 1.0}, {"label": "Boolean", "prob": 0.0}],
                    })
                for pos in range(col_idx + 1, len(old_meta)):
                    new_meta.append(copy.deepcopy(old_meta[pos]))

                for idx, entry in enumerate(new_meta):
                    entry["col_index"] = idx

                SESSION.df = expanded_df
                SESSION.columns_meta = new_meta
                SESSION.last_symptom_preview = None
                SESSION.version += 1
                self._send_json({
                    "ok": True,
                    "insert_pos": insert_pos,
                    "inserted_count": len(inserted_cols),
                    "merged_count": len(details["merged_old_positions"]),
                    "session": SESSION.to_payload(),
                })

            elif path == "/api/undo":
                JOB_MANAGER.cancel_active()
                ok, msg = SESSION.undo()
                self._send_json({"ok": ok, "message": msg, "session": SESSION.to_payload()})

            elif path == "/api/redo":
                JOB_MANAGER.cancel_active()
                ok, msg = SESSION.redo()
                self._send_json({"ok": ok, "message": msg, "session": SESSION.to_payload()})

            else:
                self._send_json({"ok": False, "error": f"Unknown endpoint {path}"}, status=404)

        except Exception as e:
            if _is_disconnect_error(e):
                return
            import traceback
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(e)}, status=500)

    def _run_annotation_internal(self, params):
        mode = params.get("mode", "reca_pareto")
        conf_threshold = params.get("conf_threshold", None)
        ensemble_tolerance = params.get("ensemble_tolerance", None)
        use_weak_classes = params.get("use_weak_classes", None)
        use_soft_penalty = params.get("use_soft_penalty", None)
        api_key = params.get("api_key", None)

        # Temporarily restore original headers on a copy so re-running inference uses original column headers
        with SESSION_LOCK:
            eval_df = SESSION.df.copy()
            if len(SESSION.columns_meta) == len(eval_df.columns):
                eval_df.columns = [c["original_header"] for c in SESSION.columns_meta]
            table_name = os.path.splitext(SESSION.filename)[0] if SESSION.filename else None

        llm_model = params.get("llm_model") or None
        prompt_strategy = params.get("prompt_strategy", "column_wise")
        thinking_level = params.get("thinking_level", "medium")

        res = ENGINE.annotate_dataframe(
            eval_df,
            mode=mode,
            conf_threshold=conf_threshold,
            ensemble_tolerance=ensemble_tolerance,
            use_weak_classes=use_weak_classes,
            use_soft_penalty=use_soft_penalty,
            api_key=api_key,
            llm_model=llm_model,
            prompt_strategy=prompt_strategy,
            thinking_level=thinking_level,
            table_name=table_name,
        )

        with SESSION_LOCK:
            _apply_annotation_result_locked(res, params)


def run_server(host="127.0.0.1", port=8080, open_browser=True):
    server = ThreadingHTTPServer((host, port), AnnotatorHTTPRequestHandler)
    url = f"http://{host}:{port}"
    print("=" * 75)
    print("  WHO Epidemiological Column Type Annotator & Symptom Extraction Suite")
    print("=" * 75)
    print(f"  Web GUI running at : {url}")
    print("  Undo / Revert      : Ctrl + Z (or Revert button in top bar)")
    print("  Stop Server        : Ctrl + C")
    print("=" * 75)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the WHO CTA Web Annotator GUI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port number (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open web browser automatically")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
