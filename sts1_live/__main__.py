"""Open the Slay the Spire 1 live model control panel."""

import argparse
import os
from pathlib import Path
import secrets
import sys
import tkinter as tk
from tkinter import filedialog, ttk

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', nargs='?', type=Path)
    parser.add_argument('--env-repo', type=Path, default=WORKSPACE / 'slaythespire_env')
    parser.add_argument('--truth', type=Path, default=WORKSPACE / 'sts1-truth')
    parser.add_argument('--ecj', type=Path, default=WORKSPACE / 'sts1-toolkit/vendor/dl/ecj-3.26.0.jar')
    args = parser.parse_args()
    env_repo, truth, ecj = (p.resolve() for p in (args.env_repo, args.truth, args.ecj))
    for path in (env_repo / 'bindings', truth / 'game/desktop-1.0.jar', ecj):
        if not path.exists():
            parser.error(f'找不到 {path}')
    sys.path[:0] = [str(env_repo / 'bindings'), str(env_repo)]
    os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
    import torch
    from .controller import Controller
    from .chinese import CHARACTERS
    from sts_rl.seeds import seed_from_string, seed_string

    torch.set_num_threads(2)
    controller = Controller(truth, ecj, env_repo, ROOT / 'runs/sts1-live')
    root = tk.Tk()
    root.title('杀戮尖塔 · 模型观战')
    root.minsize(630, 377)
    panel = ttk.Frame(root, padding=18)
    panel.grid(sticky='nsew')
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    panel.columnconfigure(1, weight=1)
    panel.rowconfigure(6, weight=1)

    checkpoint = tk.StringVar(value=str(args.checkpoint or ''))
    seed = tk.StringVar()
    status = tk.StringVar(value='请选择一个 PPO 训练检查点。')
    model = tk.StringVar(value='尚未加载模型')
    mode = tk.StringVar(value='advice')
    speed = tk.DoubleVar(value=0.8)
    speed_label = tk.StringVar(value='0.8 秒 / 动作')

    def browse():
        path = filedialog.askopenfilename(title='导入 PPO 模型', filetypes=[('PyTorch 检查点', '*.pt')])
        if path:
            checkpoint.set(path)

    def launch():
        path = Path(checkpoint.get()).expanduser()
        if not path.is_file():
            status.set('请选择有效的 .pt 检查点。')
            return
        controller.post('open', path.resolve())

    def begin():
        entered = seed.get().strip().upper()
        try:
            value = seed_from_string(entered) if entered else secrets.randbelow((1 << 63) - 1) + 1
            if not value or (entered and seed_string(value) != entered.lstrip('0')):
                raise ValueError()
        except ValueError:
            status.set('输入游戏种子（0–9、A–Z，排除 O），或留空随机生成。')
            return
        controller.post('begin', value)

    def set_speed(value):
        delay = round(float(value), 1)
        speed_label.set(f'{delay:.1f} 秒 / 动作')
        controller.post('interval', delay)

    ttk.Label(panel, text='检查点').grid(row=0, column=0, sticky='w')
    ttk.Entry(panel, textvariable=checkpoint).grid(row=0, column=1, sticky='ew', padx=8)
    ttk.Button(panel, text='浏览…', command=browse).grid(row=0, column=2)
    ttk.Label(panel, textvariable=model).grid(row=1, column=1, sticky='w', padx=8, pady=(4, 10))
    ttk.Button(panel, text='加载并启动游戏', command=launch).grid(row=2, column=0, sticky='w')
    ttk.Button(panel, text='关闭游戏', command=lambda: controller.post('close')).grid(row=2, column=2)

    run = ttk.Frame(panel)
    run.grid(row=2, column=1, sticky='ew', padx=8)
    ttk.Label(run, text='种子').pack(side='left')
    ttk.Entry(run, width=15, textvariable=seed).pack(side='left', padx=6)
    start = ttk.Button(run, text='开始新局', command=begin, state='disabled')
    start.pack(side='left')

    modes = ttk.Frame(panel)
    modes.grid(row=3, column=0, columnspan=3, sticky='w', pady=(16, 8))
    for label, value in [('实时建议', 'advice'), ('自动游戏', 'auto'), ('暂停', 'paused')]:
        ttk.Radiobutton(modes, text=label, variable=mode, value=value,
                        command=lambda: controller.post('mode', mode.get())).pack(side='left', padx=(0, 18))
    ttk.Label(panel, text='自动决策间隔').grid(row=4, column=0, sticky='w')
    ttk.Scale(panel, variable=speed, from_=0.1, to=5, command=set_speed).grid(
        row=4, column=1, sticky='ew', padx=8)
    ttk.Label(panel, textvariable=speed_label).grid(row=4, column=2, sticky='w')

    ttk.Label(panel, text='模型建议').grid(row=5, column=0, sticky='w', pady=(12, 3))
    advice = tk.Listbox(panel, height=4, activestyle='none')
    advice.grid(row=6, column=0, columnspan=3, sticky='nsew')
    ttk.Label(panel, textvariable=status, wraplength=590, justify='left').grid(
        row=7, column=0, columnspan=3, sticky='w', pady=(10, 0))

    def update():
        import queue
        try:
            while True:
                kind, value = controller.output.get_nowait()
                if kind == 'status':
                    status.set(value)
                elif kind == 'model':
                    name, step, character, ascension = value
                    model.set(f"{name} · {step:,} 步 · {CHARACTERS.get(character, '角色')} · 进阶 {ascension}")
                elif kind == 'ready':
                    start.configure(state='normal' if value else 'disabled')
                elif kind == 'mode':
                    mode.set(value)
                elif kind == 'advice':
                    advice.delete(0, 'end')
                    for n, item in enumerate(value, 1):
                        advice.insert('end', f'{n}.  {item.label}   {item.probability:.1%}')
        except queue.Empty:
            pass
        root.after(70, update)

    def close():
        controller.post('quit')
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', close)
    root.bind('<F8>', lambda _: controller.post('mode', 'paused'))
    root.after(20, update)
    try:
        root.mainloop()
    finally:
        controller.post('quit')
        controller.thread.join(timeout=6)


if __name__ == '__main__':
    main()

