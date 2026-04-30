# train/envs/slither_env.py
import gym
from gym import spaces
import numpy as np
import os
import subprocess
import socketio
import time

# Taille de la map (doit matcher backend/config.js)
MAP_SIZE = 2000
BOUND    = MAP_SIZE / 2

class SlitherEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(100,), dtype=np.float32)
        self.action_space      = spaces.Box(-np.pi, np.pi, shape=(1,), dtype=np.float32)
        self.last_score = 0.0
        self._init_game()

    def _init_game(self):
        # Chemin absolu vers backend/index.js
        here        = os.path.dirname(__file__)
        repo_root   = os.path.abspath(os.path.join(here, os.pardir, os.pardir))
        server_dir  = os.path.join(repo_root, "backend")
        server_js   = os.path.join(server_dir, "index.js")

        # Lance le serveur Node.js en silent
        self.proc = subprocess.Popen(
            ["node", server_js],
            cwd=server_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        time.sleep(1.0)  # laisser le temps au serveur de démarrer

        # Initialise le client Socket.IO
        self.sio = socketio.Client()
        self.sio.connect("http://localhost:3001")
        self.bot_id = self.sio.sid

        # Handler pour mettre à jour self.state
        self.state = None
        @self.sio.on("state")
        def on_state(data):
            self.state = data

        # Envoie le join
        self.sio.emit("join", {"username": "rl_bot"})

        # Attend jusqu'à ce que self.state contienne bien notre bot
        while True:
            if self.state and any(p["id"] == self.bot_id for p in self.state["players"]):
                break
            time.sleep(0.01)

        # Initialisation du score
        me = next(p for p in self.state["players"] if p["id"] == self.bot_id)
        self.last_score = float(me["score"])

    def reset(self):
        # Respawn
        self.sio.emit("join", {"username": "rl_bot"})
        # Attend une nouvelle state où bot apparaît
        old = self.state
        while True:
            if self.state is not old and any(p["id"] == self.bot_id for p in self.state["players"]):
                break
            time.sleep(0.01)
        # Met à jour last_score
        me = next(p for p in self.state["players"] if p["id"] == self.bot_id)
        self.last_score = float(me["score"])
        return self._get_obs()

    def _get_obs(self):
        st = self.state
        me = next(p for p in st["players"] if p["id"] == self.bot_id)
        hx, hy = me["snake"][0]["x"], me["snake"][0]["y"]

        obs = []
        # 1) 20 orbes les plus proches
        d2o = [((o["x"]-hx)**2 + (o["y"]-hy)**2, o) for o in st["orbs"]]
        d2o.sort(key=lambda x: x[0])
        for i in range(20):
            if i < len(d2o):
                _, o = d2o[i]
                obs += [(o["x"]-hx)/BOUND, (o["y"]-hy)/BOUND, o["value"]/10.0]
            else:
                obs += [0.0,0.0,0.0]
        # 2) 5 autres serpents
        others = [p for p in st["players"] if p["id"] != self.bot_id]
        d2p = [((p["snake"][0]["x"]-hx)**2 + (p["snake"][0]["y"]-hy)**2, p) for p in others]
        d2p.sort(key=lambda x: x[0])
        for i in range(5):
            if i < len(d2p):
                _, p = d2p[i]
                obs += [ (p["snake"][0]["x"]-hx)/BOUND,
                         (p["snake"][0]["y"]-hy)/BOUND,
                         len(p["snake"])/100.0 ]
            else:
                obs += [0.0,0.0,0.0]
        # 3) vitesse & score
        obs.append(me.get("speed",0)/100.0)
        obs.append(me["score"]/1000.0)
        # 4) padding
        while len(obs)<100:
            obs.append(0.0)
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        # steer
        angle = float(action[0])
        self.sio.emit("steer", {"angle": angle})
        # attend état suivant
        old = self.state
        while self.state is old:
            time.sleep(0.005)
        # reward = Δscore
        p = next((p for p in self.state["players"] if p["id"] == self.bot_id), None)
        if p:
            new_score = float(p["score"])
            reward    = new_score - self.last_score
            self.last_score = new_score
            done = False
        else:
            reward = -1.0
            done   = True
        return self._get_obs(), reward, done, {}

    def close(self):
        self.sio.disconnect()
        self.proc.terminate()
