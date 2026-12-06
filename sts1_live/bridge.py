"""Launch an isolated copy of the game and connect to CommunicationMod."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile


def java_properties(value):
    return ''.join(char if ord(char) < 128 else f'\\u{ord(char):04x}'
                   for char in value)


def build_overlay(game, ecj, work):
    source = Path(__file__).with_name('java')
    classes = work / 'classes'
    classes.mkdir()
    jars = [game / 'desktop-1.0.jar', game / 'ModTheSpire.jar', game / 'mods' / 'BaseMod.jar']
    java = game / 'jre/bin/java.exe'
    subprocess.run(
        [str(java), '-jar', str(ecj), '-8', '-encoding', 'UTF-8', '-cp',
         os.pathsep.join(map(str, jars)), '-d', str(classes), str(source / 'LiveOverlay.java')],
        check=True, capture_output=True, text=True, errors='replace',
    )
    with zipfile.ZipFile(game / 'mods/StsPolicyLive.jar', 'w', zipfile.ZIP_DEFLATED) as jar:
        jar.write(source / 'ModTheSpire.json', 'ModTheSpire.json')
        for path in classes.rglob('*.class'):
            jar.write(path, path.relative_to(classes).as_posix())


class Game:
    def __init__(self, truth, ecj, env_repo, runs, final_act, event):
        self.truth = truth
        self.ecj = ecj
        self.env_repo = env_repo
        self.final_act = final_act
        self.event = event
        self.work = runs / uuid.uuid4().hex[:10]
        self.process = None
        self.closed = threading.Event()
        self.sequence = 0

    def open(self):
        source = self.truth / 'game'
        game = self.work / 'game'
        (game / 'mods').mkdir(parents=True)
        for name in ('jre', 'lib'):
            shutil.copytree(source / name, game / name)
        for name in ('desktop-1.0.jar', 'ModTheSpire.jar', 'steam_appid.txt', 'info.displayconfig'):
            if (source / name).is_file():
                shutil.copy2(source / name, game / name)
        for name in ('BaseMod.jar', 'CommunicationMod.jar', 'stsrecorder.jar'):
            shutil.copy2(source / 'mods' / name, game / 'mods' / name)
        profile = 'unlocked_act4' if self.final_act else 'unlocked'
        shutil.copytree(self.truth / 'profiles' / profile / 'preferences', game / 'preferences')
        build_overlay(game, self.ecj, self.work)

        env = dict(os.environ)
        env.pop('JAVA_TOOL_OPTIONS', None)
        env.pop('_JAVA_OPTIONS', None)
        for key, relative in [('LOCALAPPDATA', 'local'), ('APPDATA', 'roaming'), ('TEMP', 'temp'),
                              ('TMP', 'temp'), ('USERPROFILE', 'home'), ('HOME', 'home')]:
            path = self.work / relative
            path.mkdir(exist_ok=True)
            env[key] = str(path)
        env.update(
            STS_POLICY_LIVE_HUD=str(self.work / 'hud.txt'),
            STS_POLICY_LIVE_WORK=str(self.work),
            STS_RECORDER_PLAYTIME='1000',
            STS_RECORDER_SITES=str(self.env_repo / 'oracle/recorder/unseeded_sites.txt'),
        )
        config = self.work / 'local/ModTheSpire'
        (config / 'CommunicationMod').mkdir(parents=True)
        (config / 'BaseMod').mkdir()
        (config / 'BaseMod/basemod-config.properties').write_text(
            'basemod-fixes=false\nconsole-enabled=false\n', encoding='ascii')
        relay = Path(__file__).with_name('relay.py')
        command = [Path(sys.executable).as_posix(), '-I', '-u', relay.as_posix()]
        if any(any(c.isspace() for c in arg) for arg in command):
            raise ValueError('CommunicationMod requires Python and relay paths without spaces.')
        (config / 'CommunicationMod/config.properties').write_text(
            'command=' + java_properties(' '.join(command)) +
            '\nrunAtGameStart=true\nmaxInitializationTimeout=120\nverbose=false\n', encoding='ascii')
        self.hud('等待模型会话启动')
        if self.closed.is_set():
            return
        with (self.work / 'game.log').open('wb') as log:
            self.process = subprocess.Popen(
                [str(game / 'jre/bin/java.exe'), '-Xmx1G', '-jar', 'ModTheSpire.jar',
                 '--skip-launcher', '--skip-intro', '--mods',
                 'basemod,CommunicationMod,stsrecorder,StsPolicyLive'],
                cwd=game, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        if self.closed.is_set():
            self.close()
            return
        self.receive()

    def receive(self):
        events = self.work / 'events.jsonl'
        deadline = time.monotonic() + 120
        while not self.closed.is_set() and self.process.poll() is None and not events.exists():
            if time.monotonic() > deadline:
                raise RuntimeError(f'CommunicationMod relay did not initialize. Log: {self.work / "game.log"}')
            time.sleep(0.05)
        if self.closed.is_set():
            return
        if self.process.poll() is not None:
            raise RuntimeError(f'Game exited during startup. Log: {self.work / "game.log"}')
        with events.open('rb') as source:
            while not self.closed.is_set() and self.process.poll() is None:
                offset = source.tell()
                line = source.readline()
                if not line.endswith(b'\n'):
                    source.seek(offset)
                    time.sleep(0.025)
                    continue
                packet = json.loads(line)
                self.event(packet)

    def send(self, command, revision):
        if self.closed.is_set() or self.process is None or self.process.poll() is not None:
            raise RuntimeError('游戏尚未连接。')
        self.sequence += 1
        temp = self.work / 'command.tmp'
        temp.write_text(json.dumps({'seq': self.sequence, 'revision': revision, 'command': command}),
                        encoding='ascii')
        for _ in range(20):
            try:
                temp.replace(self.work / 'command.json')
                return
            except PermissionError:
                time.sleep(0.01)
        raise RuntimeError('无法发送游戏指令。')

    def hud(self, *lines):
        if not self.work.is_dir():
            return
        temp = self.work / 'hud.tmp'
        with temp.open('w', encoding='utf-8') as out:
            out.write('\n'.join(lines))
        try:
            temp.replace(self.work / 'hud.txt')
        except PermissionError:
            # On Windows the overlay may still be closing the previous file.
            pass

    def take_pause(self):
        try:
            (self.work / 'pause').unlink()
            return True
        except (FileNotFoundError, PermissionError):
            return False

    def close(self):
        self.closed.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

