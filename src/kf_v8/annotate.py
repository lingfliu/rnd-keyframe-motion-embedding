"""Interactive GUI for semantic keyframe labels.

    PYTHONPATH=src python -m kf_v8.annotate --split val

Click the window so it has focus. Marks are stored as JSON and are not
read by the detector.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider

from dataview.human36m_view import Human36mDataView
from kf_v8.labels import (
    KIND_ZH,
    KINDS,
    add_mark,
    clip_id,
    clip_record,
    load_split_clips,
    load_store,
    marks_at,
    progress,
    remove_marks_at,
    save_store,
    upsert_clip,
)

KIND_KEYS = {"1": "contact", "2": "sit_stand", "3": "reach", "4": "turn", "5": "inflection", "6": "other"}
KIND_COLOR = {
    "contact": "#dc2626",
    "sit_stand": "#ea580c",
    "reach": "#2563eb",
    "turn": "#7c3aed",
    "inflection": "#059669",
    "other": "#64748b",
}
FEET = (3, 6)
HELP = (
    "← → 逐帧   Shift+←/→ 跳 10 帧   空格 播放/暂停\n"
    "1 脚落地/离地  2 坐下/站起  3 伸手  4 转身  5 其他折点  6 其他\n"
    "x 删掉当前帧的标记   [ ] 上一/下一标记   点时间轴跳转\n"
    "n 下一段（先保存）  b 上一段   f 标完   k 跳过   s 保存   q 退出"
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
    p = argparse.ArgumentParser(description="Mark semantic keyframes on Human3.6M xyz clips.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--store", type=str, default="runs/kf_v8_labels/labels.json")
    p.add_argument("--annotator", type=str, default="")
    p.add_argument("--index", type=int, default=0, help="Starting clip index.")
    p.add_argument("--action", type=str, default="", help="Only this action name.")
    p.add_argument("--only-open", action="store_true", help="Skip clips already done or skipped.")
    p.add_argument("--list", action="store_true", help="Print progress and exit.")
    p.add_argument("--fps", type=float, default=12.5)
    return p.parse_args()


class LabelGUI:
    def __init__(
        self,
        *,
        catalog: list[dict],
        store: dict,
        store_path: Path,
        annotator: str,
        start: int,
        fps: float,
    ) -> None:
        self.catalog = catalog
        self.store = store
        self.store_path = store_path
        self.annotator = annotator
        self.fps = float(fps)
        self.i = int(np.clip(start, 0, max(len(catalog) - 1, 0)))
        self.t = 0
        self.kind = KINDS[0]
        self.playing = False
        self._slider_lock = False
        self.view = Human36mDataView()
        self.pose: np.ndarray | None = None
        self.limits: tuple[np.ndarray, float] | None = None
        self.record: dict = {}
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
        # Manual button axes along the bottom of the figure.
        btn_y, btn_h = 0.015, 0.04
        self.ax_prev = self.fig.add_axes((0.06, btn_y, 0.12, btn_h))
        self.ax_next = self.fig.add_axes((0.20, btn_y, 0.12, btn_h))
        self.ax_save = self.fig.add_axes((0.34, btn_y, 0.12, btn_h))
        self.ax_done = self.fig.add_axes((0.48, btn_y, 0.12, btn_h))
        self.ax_skip = self.fig.add_axes((0.62, btn_y, 0.12, btn_h))
        self.ax_radio = self.fig.add_axes((0.80, 0.22, 0.17, 0.38))

        self.slider = Slider(self.ax_slider, "帧", 0, 1, valinit=0, valstep=1)
        self.slider.on_changed(self._on_slider)
        self.radio = RadioButtons(
            self.ax_radio,
            [f"{i + 1} {KIND_ZH[k]}" for i, k in enumerate(KINDS)],
            active=0,
        )
        self.radio.on_clicked(self._on_radio)
        self.btn_prev = Button(self.ax_prev, "上一段 b")
        self.btn_next = Button(self.ax_next, "下一段 n")
        self.btn_save = Button(self.ax_save, "保存 s")
        self.btn_done = Button(self.ax_done, "标完 f")
        self.btn_skip = Button(self.ax_skip, "跳过 k")
        self.btn_prev.on_clicked(lambda _e: self.goto_clip(self.i - 1, save=True))
        self.btn_next.on_clicked(lambda _e: self.goto_clip(self.i + 1, save=True))
        self.btn_save.on_clicked(lambda _e: self.save())
        self.btn_done.on_clicked(lambda _e: self.finish("done"))
        self.btn_skip.on_clicked(lambda _e: self.finish("skipped"))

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
        self.goto_clip(self.i, save=False)
        print(HELP)
        print(f"存储: {self.store_path}")
        plt.show()
        self.save()

    def current_item(self) -> dict:
        return self.catalog[self.i]

    def _cid(self, item: dict | None = None) -> str:
        it = item or self.current_item()
        return clip_id(
            split=it["split"],
            seq_index=it["seq_index"],
            subject=it["subject"],
            action=it["action"],
            source_name=it["source_name"],
        )

    def _ensure_record(self) -> dict:
        item = self.current_item()
        cid = self._cid(item)
        rec = self.store.get("clips", {}).get(cid)
        if rec is None:
            rec = clip_record(
                split=item["split"],
                seq_index=item["seq_index"],
                subject=item["subject"],
                action=item["action"],
                source_name=item["source_name"],
                n_frames=item["n_frames"],
                annotator=self.annotator,
            )
            upsert_clip(self.store, rec)
        if self.annotator and not rec.get("annotator"):
            rec["annotator"] = self.annotator
        return rec

    def goto_clip(self, index: int, *, save: bool) -> None:
        if save and self.pose is not None:
            self.save()
        n = len(self.catalog)
        if n == 0:
            return
        self.i = int(index) % n
        self.playing = False
        self.timer.stop()
        item = self.current_item()
        self.pose = np.asarray(item["pose"], dtype=np.float64)
        self.limits = _bbox(self.pose)
        self.record = self._ensure_record()
        self.t = 0
        self._slider_lock = True
        self.slider.valmax = max(int(self.pose.shape[0]) - 1, 0)
        self.slider.ax.set_xlim(self.slider.valmin, self.slider.valmax)
        self.slider.set_val(0)
        self._slider_lock = False
        self.redraw()

    def set_frame(self, t: int) -> None:
        if self.pose is None:
            return
        last = int(self.pose.shape[0]) - 1
        self.t = int(np.clip(t, 0, max(last, 0)))
        self._slider_lock = True
        self.slider.set_val(self.t)
        self._slider_lock = False
        self.redraw()

    def save(self) -> None:
        if self.pose is None:
            return
        self.record["n_frames"] = int(self.pose.shape[0])
        upsert_clip(self.store, self.record)
        self.store["data_root"] = self.store.get("data_root") or ""
        self.store["split"] = self.current_item()["split"]
        save_store(self.store_path, self.store)
        self.fig.canvas.manager.set_window_title(self._title() + "  已保存")

    def finish(self, status: str) -> None:
        self.record["status"] = status
        self.save()
        self.goto_clip(self.i + 1, save=False)

    def _on_slider(self, val: float) -> None:
        if self._slider_lock:
            return
        self.t = int(val)
        self.redraw()

    def _on_radio(self, label: str) -> None:
        for i, kind in enumerate(KINDS):
            if label.startswith(f"{i + 1} "):
                self.kind = kind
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
        elif key in KIND_KEYS:
            self._mark(KIND_KEYS[key])
        elif key in ("m",):
            self._mark(self.kind)
        elif key in ("x", "backspace", "delete"):
            remove_marks_at(self.record, self.t)
            self.redraw()
        elif key in ("[",):
            self._jump_mark(-1)
        elif key in ("]",):
            self._jump_mark(1)
        elif key in ("n",):
            self.goto_clip(self.i + 1, save=True)
        elif key in ("b",):
            self.goto_clip(self.i - 1, save=True)
        elif key in ("s",):
            self.save()
        elif key in ("f",):
            self.finish("done")
        elif key in ("k",):
            self.finish("skipped")
        elif key in ("q", "escape"):
            self.save()
            plt.close(self.fig)

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self.timer.start()
        else:
            self.timer.stop()

    def _tick(self) -> None:
        if not self.playing or self.pose is None:
            return
        nxt = self.t + 1
        if nxt >= int(self.pose.shape[0]):
            self.playing = False
            self.timer.stop()
            return
        self.set_frame(nxt)

    def _mark(self, kind: str) -> None:
        add_mark(self.record, self.t, kind)
        if self.record.get("status") == "empty":
            self.record["status"] = "partial"
        self.redraw()

    def _jump_mark(self, step: int) -> None:
        times = sorted({int(m["t"]) for m in self.record.get("marks") or []})
        if not times:
            return
        if step > 0:
            later = [u for u in times if u > self.t]
            self.set_frame(later[0] if later else times[0])
        else:
            earlier = [u for u in times if u < self.t]
            self.set_frame(earlier[-1] if earlier else times[-1])

    def _title(self) -> str:
        item = self.current_item()
        n = int(self.pose.shape[0]) if self.pose is not None else 0
        n_marks = len(self.record.get("marks") or [])
        return (
            f"{item['split']}  {self.i + 1}/{len(self.catalog)}  "
            f"S{item['subject']} {item['action']}  "
            f"帧 {self.t}/{max(n - 1, 0)}  标记 {n_marks}  {self.record.get('status', '')}"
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
        frame = self.pose[self.t]
        self.view.draw_frame_on_axis(ax, frame, line_color="#334155", joint_color="#0f172a")
        ax.scatter(
            frame[list(FEET), 0],
            frame[list(FEET), 1],
            frame[list(FEET), 2],
            c="#dc2626",
            s=50,
            depthshade=False,
            zorder=5,
        )
        here = marks_at(self.record, self.t)
        if here:
            ax.set_title("  ".join(KIND_ZH[m["kind"]] for m in here), color="#dc2626")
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
        ax.axhline(0.0, color="#cbd5e1", lw=4, solid_capstyle="round")
        ax.axvline(self.t, color="#0f172a", lw=1.2)
        for m in self.record.get("marks") or []:
            ax.plot(
                int(m["t"]),
                0.0,
                marker="|",
                markersize=18,
                markeredgewidth=2.4,
                color=KIND_COLOR.get(str(m["kind"]), "#64748b"),
            )
        ax.set_xlim(-1, max(n, 1))
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([])
        ax.set_xlabel("帧（点这里跳转）")
        for kind, color in KIND_COLOR.items():
            ax.plot([], [], color=color, marker="|", linestyle="None", label=KIND_ZH[kind])
        ax.legend(loc="upper right", ncols=3, fontsize=8, frameon=False)

    def _draw_info(self) -> None:
        item = self.current_item()
        here = marks_at(self.record, self.t)
        here_txt = "、".join(KIND_ZH[m["kind"]] for m in here) if here else "无"
        counts = progress(self.store, self.catalog)
        lines = [
            f"片段 {self.i + 1} / {len(self.catalog)}",
            f"S{item['subject']}  {item['action']}",
            f"{item['source_name']}",
            f"{item['n_frames']} 帧  ·  {item['n_frames'] / self.fps:.1f} s",
            f"状态  {self.record.get('status', 'empty')}",
            f"当前帧标记  {here_txt}",
            "",
            f"未标 {counts['empty']}  进行中 {counts['partial']}",
            f"完成 {counts['done']}  跳过 {counts['skipped']}",
            "",
            HELP,
        ]
        self._info_text.set_text("\n".join(lines))


def _bbox(pose: np.ndarray) -> tuple[np.ndarray, float]:
    core = np.asarray(pose[:, :11, :], dtype=np.float64).reshape(-1, 3)
    lo = core.min(axis=0)
    hi = core.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.55 * float((hi - lo).max()) + 80.0
    return center, radius


def main() -> None:
    args = parse_args()
    _setup_cjk_font()
    data_root = Path(args.data_root).expanduser().resolve()
    store_path = Path(args.store).expanduser()
    catalog = load_split_clips(data_root, args.split)
    if args.action:
        want = args.action.strip().lower()
        catalog = [c for c in catalog if str(c["action"]).lower() == want]
    store = load_store(store_path)
    if not store.get("data_root"):
        store["data_root"] = str(data_root)
    if not store.get("split"):
        store["split"] = args.split
    store["fps"] = float(args.fps)

    if args.only_open:
        kept = []
        for item in catalog:
            cid = clip_id(
                split=item["split"],
                seq_index=item["seq_index"],
                subject=item["subject"],
                action=item["action"],
                source_name=item["source_name"],
            )
            rec = store.get("clips", {}).get(cid)
            if rec is None or rec.get("status") in ("empty", "partial"):
                kept.append(item)
        catalog = kept

    counts = progress(store, catalog)
    print(
        f"{args.split}: {counts['total']} 段  "
        f"未标 {counts['empty']}  进行中 {counts['partial']}  "
        f"完成 {counts['done']}  跳过 {counts['skipped']}"
    )
    if args.list or not catalog:
        if not catalog:
            print("没有可标的片段。")
        return

    gui = LabelGUI(
        catalog=catalog,
        store=store,
        store_path=store_path,
        annotator=str(args.annotator),
        start=int(args.index),
        fps=float(args.fps),
    )
    gui.run()


if __name__ == "__main__":
    main()
