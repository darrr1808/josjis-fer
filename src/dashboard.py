"""Live terminal dashboard (rich, 2 Hz) with a plain-text fallback (every 25 batches + epoch end)."""
from __future__ import annotations

import sys
import time


def _fmt(v, f="{:.4f}"):
    return "-" if v is None else f.format(v)


def fmt_hms(sec: float | None) -> str:
    if sec is None or sec < 0 or sec != sec:
        return "--:--:--"
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_ms(sec: float | None) -> str:
    if sec is None or sec < 0 or sec != sec:
        return "--:--"
    sec = int(round(sec))
    m, s = divmod(sec, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class Dashboard:
    def __init__(self, header: dict, total_batches: int, force_plain: bool = False,
                 plain_every_batches: int = 25):
        self.h = header
        self.total = max(1, total_batches)
        self.plain_every = max(1, plain_every_batches)
        self.state: dict = {}
        self.metrics: dict = {}
        self.res: dict = {}
        self.t0 = time.time()
        self._last_plain_step = -1
        self.rich = (not force_plain) and sys.stdout.isatty()
        self.live = None
        if self.rich:
            try:
                from rich.live import Live
                self.live = Live(self._render(), refresh_per_second=2, transient=False)
                self.live.start()
            except Exception:  # noqa: BLE001
                self.rich = False

    def _queue_line(self) -> str:
        qi = self.h.get("queue_idx")
        qn = self.h.get("queue_total")
        run_tag = f"{self.h['exp']}_s{self.h['seed']}"
        if qi is not None and qn is not None:
            q_el = fmt_hms(self.state.get("queue_elapsed_s"))
            q_eta = fmt_hms(self.state.get("queue_eta_s"))
            return f"[Queue {qi}/{qn}] {run_tag} | Queue Elapsed: {q_el} | Queue ETA: {q_eta}"
        return f"[{run_tag}]"

    def _render(self):
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table

        s, m, r = self.state, self.metrics, self.res
        b = s.get("batch", 0)
        pct = 100.0 * b / self.total
        t = Table.grid(padding=(0, 2))
        t.add_column(style="bold cyan")
        t.add_column()
        t.add_row("Queue / Run", f"{self._queue_line()}  device {self.h['device']}")
        t.add_row("Progress", f"Ep {s.get('epoch', 0)}/{self.h['epochs']} | "
                              f"Batch {b}/{self.total} ({pct:.1f}%) | "
                              f"Ep ETA: {s.get('ep_eta', '--:--')} | Run ETA: {s.get('run_eta', '--:--:--')}")
        t.add_row("Batch", ProgressBar(total=self.total, completed=b, width=44))
        t.add_row("Speed", f"inst {s.get('sps_inst', 0.0):.1f} sps | roll20 {s.get('sps_roll20', 0.0):.1f} sps | "
                           f"step {s.get('step_ms', 0.0):.0f}ms ({s.get('ms_per_sample', 0.0):.1f}ms/smp) | "
                           f"data {s.get('data_wait_ms', 0.0):.0f}ms")
        t.add_row("Train", f"loss {_fmt(s.get('loss'))} | lr {_fmt(s.get('lr'), '{:.2e}')} | "
                           f"gnorm {_fmt(s.get('grad_norm'), '{:.2f}')}")
        t.add_row("Val", f"acc {_fmt(m.get('val_acc'))} | f1 {_fmt(m.get('val_macro_f1'))} | "
                         f"best_f1 {_fmt(s.get('best_val_f1'))} | ece {_fmt(m.get('val_ece'))}")
        if s.get("w_geo") is not None:
            t.add_row("Gate", f"w_rgb {_fmt(s.get('w_rgb'), '{:.3f}')} / w_geo {_fmt(s.get('w_geo'), '{:.3f}')}")
        if r:
            vr = f"{r['vram_gb']:.2f} GB" if r.get("vram_gb") is not None else f"n/a (RSS {r['rss_gb']:.2f} GB)"
            t.add_row("Hardware", f"CPU {r['cpu']:.0f}% | RAM {r['ram_gb']:.1f}/{r['ram_total_gb']:.0f} GB ({r['ram_pct']:.0f}%) | VRAM {vr}")
            t.add_row("Governor", f"[bold]{r['mode']}[/] | chunk {r['chunk_size']} | sleep {r['sleep_s'] * 1000:.0f}ms | p={r['pressure']:.2f}")
        t.add_row("Keys", "[P] pause/resume  [S] save+exit  [+]/[-] limits  |  python control.py pause|resume|stop|status")
        return Panel(t, title="UG-DSF training", border_style="magenta")

    def update(self, state=None, metrics=None, res=None):
        force = bool(state and state.get("force_print"))
        if state:
            self.state.update({k: v for k, v in state.items() if k != "force_print"})
        if metrics:
            self.metrics.update(metrics)
        if res:
            self.res = res
        if self.rich and self.live:
            self.live.update(self._render())
            return

        s, m, r = self.state, self.metrics, self.res
        b = int(s.get("batch", 0))
        gstep = int(s.get("global_step", b))
        should_print = force or (b > 0 and (b % self.plain_every == 0 or b == self.total) and gstep != self._last_plain_step)
        if should_print:
            self._last_plain_step = gstep
            pct = 100.0 * b / self.total
            wg = f" w_geo={s['w_geo']:.3f}" if s.get("w_geo") is not None else ""
            best_f1 = s.get("best_val_f1")
            best_s = f"{best_f1:.4f}" if (best_f1 is not None and best_f1 >= 0) else "-"
            print(
                f"{self._queue_line()} | Ep {s.get('epoch', 0)}/{self.h['epochs']} "
                f"Batch {b}/{self.total} ({pct:5.1f}%) | EpETA {s.get('ep_eta', '--:--')} RunETA {s.get('run_eta', '--:--:--')} | "
                f"sps {s.get('sps_inst', 0.0):.1f}/{s.get('sps_roll20', 0.0):.1f} "
                f"step {s.get('step_ms', 0.0):.0f}ms data {s.get('data_wait_ms', 0.0):.0f}ms | "
                f"loss {_fmt(s.get('loss'))} lr {_fmt(s.get('lr'), '{:.2e}')} gn {_fmt(s.get('grad_norm'), '{:.2f}')} | "
                f"val acc {_fmt(m.get('val_acc'))} f1 {_fmt(m.get('val_macro_f1'))} best {best_s}{wg} | "
                f"{r.get('mode', '-')} ch={r.get('chunk_size', '-')} slp={r.get('sleep_s', 0) * 1000:.0f}ms "
                f"cpu={r.get('cpu', 0):.0f}% ram={r.get('ram_gb', 0):.1f}GB",
                flush=True,
            )

    def close(self):
        if self.live:
            self.live.stop()
