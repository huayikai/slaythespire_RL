"""Run inference and original-game I/O away from the control panel thread."""

from collections import deque
from dataclasses import replace
import queue
import re
import threading
import time
import traceback

from .bridge import Game
from .chinese import Chinese
from .mirror import Mirror, Move, Policy, STOP_ERRORS, choice_list, is_available, state_key


class Controller:
    def __init__(self, truth, ecj, env_repo, runs):
        self.paths = (truth, ecj, env_repo, runs)
        self.chinese = Chinese(truth / 'game/desktop-1.0.jar')
        self.input = queue.Queue()
        self.output = queue.Queue()
        self.game = None
        self.mirror = None
        self.raw = None
        self.mode = 'advice'
        self.interval = 0.8
        self.last_sent = 0.0
        self.last_receive = 0.0
        self.pending = deque()
        self.move = None
        self.request = None
        self.advice = []
        self.failure = None
        self.generation = 0
        self.viewing = False
        self.overlay = None
        self.recommendation_text = ''
        self.policy = None
        self.session = 'idle'
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def post(self, name, value=None):
        self.input.put((name, value))

    def publish(self, name, value):
        self.output.put((name, value))

    def set_session(self, state):
        if state != self.session:
            self.session = state
            self.publish('session', state)

    def open(self, checkpoint):
        if self.game is not None:
            self.publish('status', '请先关闭当前游戏，再加载其他检查点。')
            return
        self.set_session('launching')
        self.publish('status', '正在加载模型和准备游戏副本…')
        self.policy = Policy(checkpoint)
        self.publish('model', (checkpoint.name, self.policy.step, self.policy.character, self.policy.ascension))
        self.generation += 1
        generation = self.generation
        game = self.game = Game(*self.paths, self.policy.final_act,
                                lambda raw: self.post('game', (generation, raw)))

        def launch():
            try:
                game.open()
                self.post('exited', (generation, None))
            except Exception as exc:
                detail = getattr(exc, 'stderr', None) or str(exc)
                self.post('exited', (generation, detail))

        threading.Thread(target=launch, daemon=True).start()

    def close(self):
        self.generation += 1
        if self.game:
            self.game.close()
        if self.mirror:
            self.mirror.close()
        self.game = self.mirror = self.raw = self.move = self.request = self.failure = None
        self.overlay = None
        self.pending.clear()
        self.viewing = False
        self.advice = []
        self.recommendation_text = ''
        self.set_session('idle')
        self.publish('ready', False)
        self.publish('advice', [])

    def fail(self, exc):
        self.mode = 'paused'
        detail = str(exc)
        self.failure = detail if re.search(r'[\u4e00-\u9fff]', detail) else '观战遇到错误，请查看本局的 controller.log。'
        self.advice = []
        self.publish('advice', [])
        self.publish('status', self.failure)
        self.publish('mode', 'paused')
        self.show()

    def begin(self, seed):
        if self.game is None or self.raw is None or 'start' not in self.raw.get('available_commands', []):
            raise RuntimeError('请回到游戏主菜单，再开始新的追踪对局。')
        if self.mirror:
            self.mirror.close()
        self.mirror = None
        self.pending.clear()
        self.move = self.request = self.failure = None
        self.advice = []
        self.mirror = Mirror(self.policy, seed)
        self.set_session('starting')
        self.publish('status', f'正在开局 · 种子 {self.mirror.seed_text}')
        self.publish('ready', False)
        self.send(self.mirror.start_command)

    def send(self, command):
        if self.request is not None:
            raise RuntimeError('上一条游戏指令仍在执行。')
        if not is_available(self.raw, command):
            raise RuntimeError(f'当前游戏界面无法执行「{self.describe(command)}」。')
        self.game.send(command, self.raw["_relay_revision"])
        self.last_sent = time.monotonic()
        self.request = command

    def handle_game(self, raw):
        if raw.get('error'):
            raise RuntimeError('游戏通信出错，请查看对局日志。') from RuntimeError(raw['error'])
        if not raw.get('ready_for_command'):
            return
        if self.raw is not None and state_key(self.raw) == state_key(raw) and self.request is None:
            self.raw = raw
            return
        self.raw = raw
        self.last_receive = time.monotonic()
        if not raw.get('in_game'):
            self.request = None
            self.advice = []
            self.recommendation_text = ''
            self.publish('advice', [])
            ready = 'start' in raw.get('available_commands', [])
            if ready:
                self.set_session('menu')
            self.publish('ready', ready)
            self.publish('status', '游戏主菜单就绪，可以开始新的追踪对局。')
            self.show()
            return
        if self.session != 'finished':
            self.set_session('playing')
        self.publish('ready', False)
        if self.mirror is None:
            self.publish('status', '请回到主菜单，再从控制面板开始追踪对局。')
            return
        if self.failure is not None:
            return
        request, self.request = self.request, None
        if request is not None and request.startswith('start '):
            self.mirror.observe(raw)
        elif request is not None:
            self.mirror.apply_command(request, raw)
            if self.pending:
                self.pending.popleft()
            self.finish_move()
        elif self.mirror.replay.done:
            return
        elif self.mirror.raw is not None:
            if self.mirror.is_view(raw):
                if not self.viewing:
                    self.viewing = True
                    self.advice = []
                    self.recommendation_text = '关闭查看界面后继续'
                    self.publish('advice', [])
                    self.publish('status', '关闭查看界面后继续同步。')
                    self.show()
                return
            self.viewing = False
            if state_key(self.mirror.raw) == state_key(raw):
                self.refresh()
                return
            command = self.mirror.manual_command(raw)
            if self.pending:
                if command != self.pending[0]:
                    raise RuntimeError('手动操作改变了正在执行的选择。')
                self.mirror.apply_command(command, raw)
                self.pending.popleft()
                self.finish_move()
            else:
                move = self.mirror.manual_move(command)
                if move is False:
                    raise RuntimeError(f'无法将「{self.describe(command)}」对应到模型动作。')
                self.mirror.apply_command(command, raw)
                if move is not None:
                    self.mirror.apply_action(move.action)
        self.refresh()

    def finish_move(self):
        if not self.pending and self.move is not None:
            self.mirror.apply_action(self.move.action)
            self.move = None

    def refresh(self):
        self.advice = []
        self.recommendation_text = ''
        if self.mirror.replay.done:
            self.set_session('finished')
            self.publish('status', '对局结束。可以查看结果，返回主菜单后再开一局。')
        elif self.pending:
            self.publish('status', '当前动作还有游戏界面步骤待完成。')
            self.recommendation_text = self.describe(self.pending[0])
        elif (page := self.mirror.waiting_page()) is not None:
            self.publish('status', '等待游戏界面进入下一决策。')
            self.recommendation_text = self.describe(page)
        else:
            self.advice = [self.describe_advice(a) for a in self.policy.advise(self.mirror.env)]
            floor = self.raw['game_state']['floor']
            self.publish('status', f'第 {floor} 层 · 种子 {self.mirror.seed_text}')
        self.publish('advice', self.advice)
        self.show()

    def describe_advice(self, advice):
        command = None
        if 'event_option' in advice.label:
            try:
                plan = self.mirror.route(advice.action)
                if len(plan.commands) == 1 and plan.commands[0].startswith('choose '):
                    command = plan.commands[0]
            except STOP_ERRORS:
                pass
        battle = self.mirror.cm.st.get('battle') or {}
        label = self.chinese.action(
            self.mirror.env.observe(), advice.action, choice_list(self.raw), command, battle.get('order') or ())
        return replace(advice, label=label)

    def describe(self, command):
        return self.chinese.command(command, choice_list(self.raw))

    def show(self):
        if self.game is None:
            return
        mode = {'auto': '自动游戏', 'advice': '实时建议', 'paused': '已暂停'}[self.mode]
        base = f'模型观战 · {mode}'
        if self.mode == 'auto':
            base += f' · 每步间隔 {self.interval:.1f} 秒'
        if self.failure is not None:
            lines = (base, self.failure.splitlines()[0], '详细信息见控制面板。')
        elif self.mirror is not None and self.mirror.replay.done:
            lines = (base, '本局已结束。')
        elif self.advice:
            lines = (base, *(f'{i}. {a.label}  ({a.probability:.0%})'[:78]
                             for i, a in enumerate(self.advice, 1)))
        else:
            lines = (base, (self.recommendation_text or '等待游戏进入可操作状态')[:78])
        if lines != self.overlay:
            self.game.hud(*lines)
            self.overlay = lines

    def tick(self):
        if self.game is not None and self.game.take_pause():
            self.mode = 'paused'
            self.publish('mode', 'paused')
            self.show()
        if self.failure or self.mirror is None:
            return
        now = time.monotonic()
        if self.request is not None:
            if now - self.last_sent > 25:
                raise RuntimeError(f'游戏在 25 秒内未确认「{self.describe(self.request)}」。')
            return
        if (self.mode != 'auto' or self.viewing or not self.raw.get('in_game')
                or self.mirror.raw is None or self.mirror.replay.done):
            return
        if now < max(self.last_sent + self.interval, self.last_receive + 0.07):
            return
        if self.pending:
            self.send(self.pending[0])
            return
        page = self.mirror.waiting_page()
        if page is not None:
            self.move = Move(None, (page,))
        elif self.advice:
            self.move = self.mirror.route(self.advice[0].action)
        else:
            return
        self.pending.extend(self.move.commands)
        if self.pending:
            self.send(self.pending[0])
        else:
            self.last_sent = now
            self.finish_move()
            self.refresh()

    def run(self):
        while True:
            try:
                try:
                    name, value = self.input.get(timeout=0.03)
                except queue.Empty:
                    name, value = None, None
                if name == 'quit':
                    self.close()
                    return
                if name == 'close':
                    self.close()
                    self.publish('status', '游戏已关闭。')
                elif name == 'open':
                    self.open(value)
                elif name == 'begin':
                    self.begin(value)
                elif name == 'mode':
                    self.mode = value if not self.failure else 'paused'
                    self.publish('mode', self.mode)
                    self.show()
                elif name == 'interval':
                    self.interval = value
                    self.show()
                elif name == 'game' and value[0] == self.generation:
                    self.handle_game(value[1])
                elif name == 'exited' and value[0] == self.generation:
                    log = self.game.work / 'game.log'
                    self.close()
                    detail = value[1]
                    if detail:
                        log.with_name('launcher-error.log').write_text(detail, encoding='utf-8')
                    self.publish('status', f'游戏启动或通信中断，请查看日志。\n{log.parent}' if detail else '游戏已退出。')
                self.tick()
            except Exception as exc:
                if self.game is None:
                    self.set_session('idle')
                elif self.session == 'starting' and self.request is None and not (self.raw or {}).get('in_game'):
                    self.set_session('menu')
                    self.publish('ready', True)
                if self.game is not None and self.game.work.is_dir():
                    with (self.game.work / 'controller.log').open('a', encoding='utf-8') as log:
                        traceback.print_exc(file=log)
                self.fail(exc)

