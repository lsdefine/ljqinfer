"""Localhost proxy presenting the strategy Queue interface."""
import json, threading, uuid
from queue import Queue
from types import SimpleNamespace
import requests
import numpy as np

class BackendUnavailable(RuntimeError):
    pass


class _Handle:
    state = "pending"
    def __init__(self, base, request_id): self.base, self.request_id = base, request_id
    def _stop(self, semantic=False):
        if self.state == "done": return
        if semantic:
            response = requests.post(f"{self.base}/stop/{self.request_id}",
                                     params={"reason": "semantic_eos"}, timeout=(3, 10))
            if response.status_code == 404:
                response = requests.post(f"{self.base}/cancel/{self.request_id}",
                                         params={"semantic": True}, timeout=(3, 10))
        else:
            response = requests.post(f"{self.base}/cancel/{self.request_id}", timeout=(3, 10))
        if response.status_code != 404: response.raise_for_status()
    def cancel(self):
        if self.state in ("done", "cancelled"): return
        self._stop(); self.state = "cancelled"
    def stop_at_semantic_eos(self):
        if self.state not in ("done", "cancelled"): self._stop(True)

class RemoteStrategy:
    def __init__(self, base="http://127.0.0.1:62001"): self.base = base.rstrip("/")
    def check_ready(self):
        try:
            response = requests.get(f"{self.base}/health", timeout=(3, 5))
            response.raise_for_status()
            if response.json().get("status") != "ok":
                raise BackendUnavailable("V4.1 generation backend is not ready")
        except (requests.RequestException, ValueError) as exc:
            raise BackendUnavailable("V4.1 generation backend is not ready") from exc

    def query(self, input_ids, max_new_tokens, temperature=1.0, image_payload=None):
        out, rid = Queue(), "rpc_" + uuid.uuid4().hex[:16]
        meta = dict(request_id=rid, max_new_tokens=max_new_tokens, temperature=temperature)
        if image_payload is None:
            # Internal text RPC only. Explicit little-endian signed 32-bit IDs.
            data = np.asarray(input_ids, dtype='<i4')
            if data.ndim != 1:
                raise ValueError('expected one prompt')
            response = requests.post(f"{self.base}/generate/ids", params=meta,
                data=data.tobytes(), headers={'Content-Type': 'application/octet-stream'},
                stream=True, timeout=(3, 1800))
        else:
            response = requests.post(f"{self.base}/generate", stream=True,
                json=dict(meta, input_ids=list(input_ids), image_payload=image_payload),
                timeout=(3, 1800))
        response.raise_for_status()
        out.request_id, out.metrics, out.queue_depth_on_submit = rid, None, 0
        out.cancel_handle = handle = _Handle(self.base, rid)
        def pump():
            try:
                for line in response.iter_lines(chunk_size=4096):
                    if not line: continue
                    event = json.loads(line)
                    if event.get("type") == "prefill":
                        out.metrics = SimpleNamespace(**event.get("metrics", {}))
                    if event.get("type") == "end":
                        out.decode_stats = {
                            k: event[k]
                            for k in ("decode_steps", "accepted_tokens", "decode_tps",
                                      "prefill_seconds", "wall_ms_per_step", "control_ms_per_step",
                                      "prefill_stall_seconds",
                                      "model_step_host_ms",
                                      "queue_wait_seconds", "stop_reason")
                            if k in event}
                    out.put(event)
                    if event.get("type") in ("end", "error"):
                        handle.state = "done"; return
                raise RuntimeError("engine stream closed without terminal event")
            except Exception as exc: out.put({"type": "error", "error": repr(exc)})
            finally: response.close()
        threading.Thread(target=pump, name=rid, daemon=True).start()
        return out
