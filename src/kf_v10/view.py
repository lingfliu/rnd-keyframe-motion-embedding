"""Interactive viewer for kf_v10 detection results.

Same layout and keys as ``kf_v8.annotate``. Detected keys are drawn in red
over a ±3-frame window, with constraint / driver joints highlighted.

    PYTHONPATH=src python -m kf_v10.view --run-dir runs/kf_v10/iter9 --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider

from dataview.human36m_view import H36M_CHAIN_EDGES, Human36mDataView
from kf_v8.labels import load_split_clips
from kf_v9.effectors import ground_height
from kf_v10.residual import kinematics
from kf_v10.roles import infer_roles
from kf_v10.skeleton import NAMES

NAME_TO_IDX = {name: i for i, name in enumerate(NAMES)}
JOINT_ZH = {
    "root": "骨盆",
    "r_hip": "右髋",
    "r_knee": "右膝",
    "r_foot": "右踝",
    "l_hip": "左髋",
    "l_knee": "左膝",
    "l_foot": "左踝",
    "spine": "脊柱",
    "thorax": "胸",
    "neck": "颈",
    "head": "头",
    "l_shoulder": "左肩",
    "l_elbow": "左肘",
    "l_wrist": "左腕",
    "r_shoulder": "右肩",
    "r_elbow": "右肘",
    "r_wrist": "右腕",
}
REASON_ZH = {"role": "角色变化", "residual": "残差破模型", "anchor": "起始锚点"}
PART_ZH = {"lower": "下肢", "upper": "上肢", "both": "全身"}
FILTERS = ("all", "role", "residual", "driver")
FILTER_ZH = {"all": "全部", "role": "角色", "residual": "残差", "driver": "有驱动"}
FILTER_KEYS = {"1": "all", "2": "role", "3": "residual", "4": "driver"}
REASON_COLOR = {"role": "#7c3aed", "residual": "#dc2626", "anchor": "#64748b"}
C_COLOR = "#2563eb"
D_COLOR = "#ea580c"
KEY_RED = "#dc2626"
HELP = (
    "← → 逐帧   Shift+←/→ 跳 10 帧   空格 播放/暂停\n"
    "[ ] 上一/下一关键帧   点时间轴跳转\n"
    "1 全部  2 角色  3 残差  4 有驱动\n"
    "n 下一段  b 上一段  q 退出"
)


def _setup_cjk_font() -> str | None:
    from matplotlib import font_manager

    for path in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS", "Noto Sans CJK SC"):
        if name in names:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="View kf_v10 keyframes on Human3.6M xyz clips.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--run-dir", type=str, default="runs/kf_v10/iter9")
    p.add_argument("--reports", type=str, default="", help="Override reports.jsonl path.")
    p.add_argument("--index", type=int, default=0, help="Starting clip index.")
    p.add_argument("--action", type=str, default="", help="Only this action name.")
    p.add_argument("--span", type=int, default=3, help="Frames before/after a key drawn in red.")
    p.add_argument("--live", action="store_true", help="Re-run extract_keys instead of reports.")
    p.add_argument("--encoder", type=str, default="runs/kf_v10/iter6/encoder_best.pt")
    p.add_argument("--list", action="store_true", help="Print clips and exit.")
    p.add_argument("--fps", type=float, default=12.5)
    return p.parse_args()


def load_reports(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing reports: {path}")
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _report_key(row: dict) -> tuple[int, str, str]:
    return (int(row.get("subject", 0)), str(row.get("action", "")), str(row.get("source_name", "")))


def index_reports(rows: list[dict]) -> tuple[dict[tuple[int, str, str], dict], dict[int, dict]]:
    by_clip: dict[tuple[int, str, str], dict] = {}
    by_index: dict[int, dict] = {}
    for row in rows:
        by_clip[_report_key(row)] = row
        if "index" in row:
            by_index[int(row["index"])] = row
    return by_clip, by_index


def match_report(
    item: dict,
    by_clip: dict[tuple[int, str, str], dict],
    by_index: dict[int, dict],
) -> dict | None:
    hit = by_clip.get((int(item["subject"]), str(item["action"]), str(item["source_name"])))
    if hit is not None:
        return hit
    return by_index.get(int(item["seq_index"]))


def _zh_joints(names: list[str]) -> str:
    if not names:
        return "无"
    return "、".join(JOINT_ZH.get(n, n) for n in names)


def _mask(names: list[str]) -> np.ndarray:
    m = np.zeros(len(NAMES), dtype=bool)
    for name in names:
        idx = NAME_TO_IDX.get(str(name))
        if idx is not None:
            m[idx] = True
    return m


def _bbox(pose: np.ndarray) -> tuple[np.ndarray, float]:
    core = np.asarray(pose[:, :11, :], dtype=np.float64).reshape(-1, 3)
    lo = core.min(axis=0)
    hi = core.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.55 * float((hi - lo).max()) + 80.0
    return center, radius


def _nearest(times: np.ndarray, t: int) -> int | None:
    if times.size == 0:
        return None
    return int(times[int(np.argmin(np.abs(times.astype(np.int64) - int(t))))])


def _last_at_or_before(times: np.ndarray, t: int) -> int | None:
    ok = times[times <= int(t)]
    if ok.size == 0:
        return None
    return int(ok[-1])


def _window(center: int, n: int, span: int) -> np.ndarray:
    lo = max(int(center) - int(span), 0)
    hi = min(int(center) + int(span), max(int(n) - 1, 0))
    return np.arange(lo, hi + 1, dtype=np.int64)


class DetectViewGUI:
    def __init__(
        self,
        *,
        catalog: list[dict],
        reports: dict[tuple[int, str, str], dict],
        reports_by_index: dict[int, dict],
        start: int,
        fps: float,
        span: int,
        live: bool,
        encoder: object | None,
        device: str,
        extract_kw: dict[str, object],
        run_dir: Path,
    ) -> None:
        self.catalog = catalog
        self.reports = reports
        self.reports_by_index = reports_by_index
        self.fps = float(fps)
        self.span = max(int(span), 0)
        self.live = bool(live)
        self.encoder = encoder
        self.device = device
        self.extract_kw = extract_kw
        self.run_dir = run_dir
        self.i = int(np.clip(start, 0, max(len(catalog) - 1, 0)))
        self.t = 0
        self.filter_name = "all"
        self.playing = False
        self._slider_lock = False
        self.view = Human36mDataView()
        self.pose: np.ndarray | None = None
        self.vel: np.ndarray | None = None
        self.floor = 0.0
        self.limits: tuple[np.ndarray, float] | None = None
        self.keys = np.zeros((0,), dtype=np.int64)
        self.events: dict[int, dict] = {}
        self.report: dict = {}
        self.timer = None
        _setup_cjk_font()
        self._build()

    def _build(self) -> None:
        self.fig = plt.figure(figsize=(12.4, 8.2))
        gs = self.fig.add_gridspec(
            4,
            2,
            height_ratios=[5.2, 1.15, 0.38, 0.42],
            width_ratios=[3.2, 1.0],
            left=0.05,
            right=0.98,
            top=0.95,
            bottom=0.07,
            hspace=0.28,
            wspace=0.12,
        )
        self.ax3d = self.fig.add_subplot(gs[0, 0], projection="3d")
        self.ax_info = self.fig.add_subplot(gs[0, 1])
        self.ax_tl = self.fig.add_subplot(gs[1, :])
        self.ax_slider = self.fig.add_subplot(gs[2, :])
        btn_y, btn_h = 0.015, 0.04
        self.ax_prev = self.fig.add_axes((0.06, btn_y, 0.12, btn_h))
        self.ax_next = self.fig.add_axes((0.20, btn_y, 0.12, btn_h))
        self.ax_prev_k = self.fig.add_axes((0.34, btn_y, 0.12, btn_h))
        self.ax_next_k = self.fig.add_axes((0.48, btn_y, 0.12, btn_h))
        self.ax_play = self.fig.add_axes((0.62, btn_y, 0.12, btn_h))
        self.ax_radio = self.fig.add_axes((0.80, 0.22, 0.17, 0.38))

        self.slider = Slider(self.ax_slider, "帧", 0, 1, valinit=0, valstep=1)
        self.slider.on_changed(self._on_slider)
        self.radio = RadioButtons(
            self.ax_radio,
            [f"{i + 1} {FILTER_ZH[k]}" for i, k in enumerate(FILTERS)],
            active=0,
        )
        self.radio.on_clicked(self._on_radio)
        self.btn_prev = Button(self.ax_prev, "上一段 b")
        self.btn_next = Button(self.ax_next, "下一段 n")
        self.btn_prev_k = Button(self.ax_prev_k, "上一键 [")
        self.btn_next_k = Button(self.ax_next_k, "下一键 ]")
        self.btn_play = Button(self.ax_play, "播放 空格")
        self.btn_prev.on_clicked(lambda _e: self.goto_clip(self.i - 1))
        self.btn_next.on_clicked(lambda _e: self.goto_clip(self.i + 1))
        self.btn_prev_k.on_clicked(lambda _e: self._jump_key(-1))
        self.btn_next_k.on_clicked(lambda _e: self._jump_key(1))
        self.btn_play.on_clicked(lambda _e: self._toggle_play())

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.timer = self.fig.canvas.new_timer(interval=int(1000.0 / max(self.fps, 1.0)))
        self.timer.add_callback(self._tick)

        self.ax_info.set_axis_off()
        self._info_text = self.ax_info.text(
            0.0,
            1.0,
            "",
            va="top",
            ha="left",
            fontsize=9,
            family="sans-serif",
            wrap=True,
            transform=self.ax_info.transAxes,
        )

    def run(self) -> None:
        self.goto_clip(self.i)
        print(HELP)
        print(f"结果: {self.run_dir}")
        plt.show()

    def current_item(self) -> dict:
        return self.catalog[self.i]

    def visible_keys(self) -> np.ndarray:
        if self.keys.size == 0:
            return self.keys
        keep: list[int] = []
        for t in self.keys.tolist():
            ev = self.events.get(int(t), {})
            reason = str(ev.get("reason", "anchor"))
            drivers = list(ev.get("joints_d") or [])
            if self.filter_name == "role" and reason != "role":
                continue
            if self.filter_name == "residual" and reason != "residual":
                continue
            if self.filter_name == "driver" and not drivers:
                continue
            keep.append(int(t))
        return np.asarray(keep, dtype=np.int64)

    def goto_clip(self, index: int) -> None:
        n = len(self.catalog)
        if n == 0:
            return
        self.playing = False
        self.timer.stop()
        self.i = int(index) % n
        item = self.current_item()
        self.pose = np.asarray(item["pose"], dtype=np.float64)
        self.pose, self.vel, _acc = kinematics(self.pose)
        self.floor = float(ground_height(self.pose))
        self.limits = _bbox(self.pose)
        self._load_detection(item)
        self.t = 0
        self._slider_lock = True
        self.slider.valmax = max(int(self.pose.shape[0]) - 1, 0)
        self.slider.ax.set_xlim(self.slider.valmin, self.slider.valmax)
        self.slider.set_val(0)
        self._slider_lock = False
        self.redraw()

    def _load_detection(self, item: dict) -> None:
        if self.live:
            from kf_v10.detect import extract_keys

            result = extract_keys(
                self.pose,
                encoder=self.encoder,
                device=self.device,
                **self.extract_kw,
            )
            self.report = {
                "n_keys": int(result["n_keys"]),
                "n_events": int(result["n_events"]),
                "n_residual": int(result.get("n_residual", 0)),
                "n_role": int(result.get("n_role", 0)),
                "events": result["events"],
                "keys": np.asarray(result["keys"], dtype=np.int64).tolist(),
            }
            keys = np.asarray(result["keys"], dtype=np.int64)
            events = list(result["events"])
        else:
            row = match_report(item, self.reports, self.reports_by_index) or {}
            self.report = row
            keys = np.asarray(row.get("keys") or [], dtype=np.int64)
            events = list(row.get("events") or [])
        n = int(self.pose.shape[0])
        self.keys = keys[(keys >= 0) & (keys < n)]
        self.events = {int(e["t"]): dict(e) for e in events if 0 <= int(e["t"]) < n}
        for t in self.keys.tolist():
            if int(t) in self.events:
                continue
            roles = infer_roles(self.pose, self.vel, int(t), floor=self.floor)
            self.events[int(t)] = {
                "t": int(t),
                "reason": "anchor",
                "part": "both",
                "joints_c": list(roles["joints_c"]),
                "joints_d": list(roles["joints_d"]),
                "n_c": int(roles["n_c"]),
                "n_d": int(roles["n_d"]),
                "err_mm": 0.0,
                "d_mean": 0.0,
            }

    def set_frame(self, t: int) -> None:
        if self.pose is None:
            return
        last = int(self.pose.shape[0]) - 1
        self.t = int(np.clip(t, 0, max(last, 0)))
        self._slider_lock = True
        self.slider.set_val(self.t)
        self._slider_lock = False
        self.redraw()

    def _on_slider(self, val: float) -> None:
        if self._slider_lock:
            return
        self.t = int(val)
        self.redraw()

    def _on_radio(self, label: str) -> None:
        for i, name in enumerate(FILTERS):
            if label.startswith(f"{i + 1} "):
                self.filter_name = name
                self.redraw()
                return

    def _on_click(self, event) -> None:
        if event.inaxes is self.ax_tl and event.xdata is not None:
            self.set_frame(int(round(event.xdata)))

    def _on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key in ("left",):
            self.set_frame(self.t - 1)
        elif key in ("right",):
            self.set_frame(self.t + 1)
        elif key in ("shift+left",):
            self.set_frame(self.t - 10)
        elif key in ("shift+right",):
            self.set_frame(self.t + 10)
        elif key in (" ", "space"):
            self._toggle_play()
        elif key in FILTER_KEYS:
            self.filter_name = FILTER_KEYS[key]
            labels = [f"{i + 1} {FILTER_ZH[k]}" for i, k in enumerate(FILTERS)]
            want = labels[FILTERS.index(self.filter_name)]
            try:
                self.radio.set_active(FILTERS.index(self.filter_name))
            except Exception:
                self._on_radio(want)
            self.redraw()
        elif key in ("[",):
            self._jump_key(-1)
        elif key in ("]",):
            self._jump_key(1)
        elif key in ("n",):
            self.goto_clip(self.i + 1)
        elif key in ("b",):
            self.goto_clip(self.i - 1)
        elif key in ("q", "escape"):
            plt.close(self.fig)

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self.timer.start()
            self.btn_play.label.set_text("暂停 空格")
        else:
            self.timer.stop()
            self.btn_play.label.set_text("播放 空格")
        self.fig.canvas.draw_idle()

    def _tick(self) -> None:
        if not self.playing or self.pose is None:
            return
        nxt = self.t + 1
        if nxt >= int(self.pose.shape[0]):
            self.playing = False
            self.timer.stop()
            self.btn_play.label.set_text("播放 空格")
            self.fig.canvas.draw_idle()
            return
        self.set_frame(nxt)

    def _jump_key(self, step: int) -> None:
        times = self.visible_keys()
        if times.size == 0:
            return
        if step > 0:
            later = times[times > self.t]
            self.set_frame(int(later[0] if later.size else times[0]))
        else:
            earlier = times[times < self.t]
            self.set_frame(int(earlier[-1] if earlier.size else times[-1]))

    def _active_event(self) -> tuple[int | None, dict]:
        vis = self.visible_keys()
        near = _nearest(vis, self.t)
        if near is not None and abs(int(near) - self.t) <= self.span:
            return int(near), self.events.get(int(near), {})
        last = _last_at_or_before(self.keys, self.t)
        if last is None:
            return None, {}
        return int(last), self.events.get(int(last), {})

    def _title(self) -> str:
        item = self.current_item()
        n = int(self.pose.shape[0]) if self.pose is not None else 0
        near, ev = self._active_event()
        reason = REASON_ZH.get(str(ev.get("reason", "")), "")
        extra = f"  键 {near} {reason}" if near is not None else ""
        return (
            f"{item['split']}  {self.i + 1}/{len(self.catalog)}  "
            f"S{item['subject']} {item['action']}  "
            f"帧 {self.t}/{max(n - 1, 0)}  键 {int(self.keys.size)}{extra}"
        )

    def redraw(self) -> None:
        if self.pose is None:
            return
        self._draw_skeleton()
        self._draw_timeline()
        self._draw_info()
        self.fig.canvas.manager.set_window_title(self._title())
        self.fig.canvas.draw_idle()

    def _draw_skeleton(self) -> None:
        ax = self.ax3d
        elev, azim = ax.elev, ax.azim
        ax.cla()
        n = int(self.pose.shape[0])
        frame = self.pose[self.t]
        vis = self.visible_keys()
        near = _nearest(vis, self.t)
        in_window = near is not None and abs(int(near) - self.t) <= self.span
        if in_window:
            for u in _window(int(near), n, self.span):
                if int(u) == self.t:
                    continue
                dist = abs(int(u) - int(near))
                alpha = 0.12 + 0.14 * (self.span - dist)
                self.view.draw_frame_on_axis(
                    ax,
                    self.pose[int(u)],
                    line_color=KEY_RED,
                    joint_color=KEY_RED,
                    alpha=float(np.clip(alpha, 0.08, 0.55)),
                    linewidth=1.4,
                )
        line = KEY_RED if in_window else "#334155"
        joint = KEY_RED if in_window else "#0f172a"
        self.view.draw_frame_on_axis(
            ax,
            frame,
            line_color=line,
            joint_color=joint,
            linewidth=2.4 if in_window else 2.0,
        )
        ev = self.events.get(int(near), {}) if in_window else {}
        c_idx = np.flatnonzero(_mask(list(ev.get("joints_c") or [])))
        d_idx = np.flatnonzero(_mask(list(ev.get("joints_d") or [])))
        if d_idx.size:
            for chain in H36M_CHAIN_EDGES.values():
                for i, j in chain:
                    if i in d_idx or j in d_idx:
                        ax.plot(
                            [frame[i, 0], frame[j, 0]],
                            [frame[i, 1], frame[j, 1]],
                            [frame[i, 2], frame[j, 2]],
                            color=D_COLOR,
                            linewidth=3.2,
                            alpha=0.95,
                        )
            ax.scatter(
                frame[d_idx, 0],
                frame[d_idx, 1],
                frame[d_idx, 2],
                c=D_COLOR,
                s=90,
                depthshade=False,
                zorder=6,
                marker="o",
            )
            for j in d_idx.tolist():
                ax.text(
                    frame[j, 0],
                    frame[j, 1],
                    frame[j, 2] + 40.0,
                    JOINT_ZH.get(NAMES[j], NAMES[j]),
                    color=D_COLOR,
                    fontsize=8,
                )
        if c_idx.size:
            ax.scatter(
                frame[c_idx, 0],
                frame[c_idx, 1],
                frame[c_idx, 2],
                c=C_COLOR,
                s=70,
                depthshade=False,
                zorder=5,
                marker="s",
            )
            for j in c_idx.tolist():
                ax.text(
                    frame[j, 0],
                    frame[j, 1],
                    frame[j, 2] + 40.0,
                    JOINT_ZH.get(NAMES[j], NAMES[j]),
                    color=C_COLOR,
                    fontsize=8,
                )
        if in_window:
            ax.set_title(
                f"关键帧 {near} ±{self.span}  "
                f"{REASON_ZH.get(str(ev.get('reason', '')), '')}  "
                f"{PART_ZH.get(str(ev.get('part', '')), '')}",
                color=KEY_RED,
            )
        else:
            ax.set_title(f"t = {self.t}   {self.t / self.fps:.2f} s")
        if self.limits is not None:
            center, radius = self.limits
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.view_init(elev=elev if elev is not None else 18, azim=azim if azim is not None else -70)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    def _draw_timeline(self) -> None:
        ax = self.ax_tl
        ax.cla()
        n = int(self.pose.shape[0])
        vis = self.visible_keys()
        ax.axhline(0.0, color="#cbd5e1", lw=4, solid_capstyle="round")
        for t in vis.tolist():
            lo = max(int(t) - self.span, 0)
            hi = min(int(t) + self.span, n - 1)
            ax.axvspan(lo, hi, color=KEY_RED, alpha=0.16, lw=0)
        ax.axvline(self.t, color="#0f172a", lw=1.2)
        for t in vis.tolist():
            reason = str(self.events.get(int(t), {}).get("reason", "anchor"))
            ax.plot(
                int(t),
                0.0,
                marker="|",
                markersize=18,
                markeredgewidth=2.4,
                color=REASON_COLOR.get(reason, "#64748b"),
            )
        ax.set_xlim(-1, max(n, 1))
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([])
        ax.set_xlabel("帧（红带 = 关键帧 ±3；点这里跳转）")
        ax.plot([], [], color=REASON_COLOR["role"], marker="|", linestyle="None", label="角色")
        ax.plot([], [], color=REASON_COLOR["residual"], marker="|", linestyle="None", label="残差")
        ax.plot([], [], color=REASON_COLOR["anchor"], marker="|", linestyle="None", label="锚点")
        ax.legend(loc="upper right", ncols=3, fontsize=8, frameon=False)

    def _draw_info(self) -> None:
        item = self.current_item()
        vis = self.visible_keys()
        near = _nearest(vis, self.t)
        dist = abs(int(near) - self.t) if near is not None else None
        ev = self.events.get(int(near), {}) if near is not None else {}
        n_res = int(self.report.get("n_residual", 0))
        n_role = int(self.report.get("n_role", 0))
        n_events = int(self.report.get("n_events", max(int(self.keys.size) - 1, 0)))
        in_window = dist is not None and dist <= self.span
        lines = [
            f"片段 {self.i + 1} / {len(self.catalog)}",
            f"S{item['subject']}  {item['action']}",
            f"{item['source_name']}",
            f"{item['n_frames']} 帧  ·  {item['n_frames'] / self.fps:.1f} s",
            f"检测  {self.run_dir.name}",
            f"关键帧 {int(self.keys.size)}  事件 {n_events}",
            f"残差 {n_res}  角色 {n_role}",
            "",
            f"当前帧  {self.t}" + (f"  距键 {dist}" if dist is not None else ""),
            f"窗口  {'红色 ±' + str(self.span) if in_window else '未在关键帧附近'}",
        ]
        if in_window and near is not None:
            lines.extend(
                [
                    f"键 {near}  {REASON_ZH.get(str(ev.get('reason', '')), ev.get('reason', ''))}",
                    f"部位  {PART_ZH.get(str(ev.get('part', '')), ev.get('part', ''))}",
                    f"C 约束  {_zh_joints(list(ev.get('joints_c') or []))}",
                    f"D 驱动  {_zh_joints(list(ev.get('joints_d') or []))}",
                    f"残差  {float(ev.get('err_mm', 0.0)):.1f} mm",
                    f"d  {float(ev.get('d_mean', 0.0)):.1f} 帧",
                ]
            )
        lines.extend(["", HELP])
        self._info_text.set_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    _setup_cjk_font()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser()
    catalog = load_split_clips(data_root, args.split)
    if args.action:
        want = args.action.strip().lower()
        catalog = [c for c in catalog if str(c["action"]).lower() == want]
    reports_path = Path(args.reports).expanduser() if args.reports else run_dir / "reports.jsonl"
    by_clip: dict[tuple[int, str, str], dict] = {}
    by_index: dict[int, dict] = {}
    encoder = None
    device = "cpu"
    extract_kw = {
        "anchor_end": 2,
        "eps": 80.0,
        "min_gap": 6,
        "v_pin": 20.0,
        "v_release": 34.0,
        "omega_min": 0.018,
        "max_drivers": 4,
        "d_min": 8.0,
        "d_max": 40.0,
        "driver_scale": 0.4,
    }
    if args.live:
        from kf_v10.encode import load_encoder
        from kf_v10.train import resolve_device

        device = resolve_device("auto")
        if str(args.encoder).strip():
            encoder = load_encoder(args.encoder, device=device)
            print(f"live detect  encoder={args.encoder}  device={device}")
    else:
        rows = load_reports(reports_path)
        by_clip, by_index = index_reports(rows)
        print(f"loaded {len(rows)} reports from {reports_path}")

    matched = 0
    print(f"{args.split}: {len(catalog)} 段")
    for item in catalog:
        row = match_report(item, by_clip, by_index)
        n_keys = int(row["n_keys"]) if row else 0
        n_events = int(row["n_events"]) if row else 0
        flag = "" if row else "  (无检测)"
        if row:
            matched += 1
        print(
            f"  [{item['seq_index']:02d}] S{item['subject']} {item['action']:<16} "
            f"keys={n_keys:3d} events={n_events:3d}{flag}"
        )
    if not args.live:
        print(f"matched {matched}/{len(catalog)}")
    if args.list or not catalog:
        return

    gui = DetectViewGUI(
        catalog=catalog,
        reports=by_clip,
        reports_by_index=by_index,
        start=int(args.index),
        fps=float(args.fps),
        span=int(args.span),
        live=bool(args.live),
        encoder=encoder,
        device=device,
        extract_kw=extract_kw,
        run_dir=run_dir,
    )
    gui.run()


if __name__ == "__main__":
    main()
