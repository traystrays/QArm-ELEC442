import json
import socket
import threading
from typing import Any, Dict, List, Optional, Union
import numpy as np


class QArmSocketClient:
    def __init__(self, host: str = 'host.docker.internal', port: int = 5005):
        self.host = host
        self.port = port
        self.sock: Optional[socket.socket] = None
        self.file_reader = None
        self.latest_phi: Optional[List[float]] = None
        self.running: bool = False
        self._lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    def connect(self):
        """Establish socket connection and start background telemetry stream listener."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((self.host, self.port))
        self.file_reader = self.sock.makefile('r', encoding='utf-8')
        self.running = True
        
        self.thread = threading.Thread(target=self._listen_telemetry, daemon=True)
        self.thread.start()

    def _listen_telemetry(self):
        """Continuously parse incoming telemetry line-by-line."""
        while self.running:
            try:
                if not self.file_reader:
                    break
                line = self.file_reader.readline()
                if not line:
                    break  # Server disconnected
                
                data = json.loads(line)
                if isinstance(data, dict) and "phi" in data:
                    with self._lock:
                        self.latest_phi = data["phi"]
            except (socket.error, json.JSONDecodeError):
                break
            except Exception:
                break
        self.running = False

    def get_latest_phi(self) -> Optional[List[float]]:
        """Safely fetch the most recently received joint state."""
        with self._lock:
            return list(self.latest_phi) if self.latest_phi is not None else None

    def _send_payload(self, payload_dict: Dict[str, Any]):
        """Helper to serialize dictionaries and write newline-framed bytes."""
        if not self.sock or not self.running:
            return
        try:
            payload = (json.dumps(payload_dict) + "\n").encode('utf-8')
            self.sock.sendall(payload)
        except (socket.error, BrokenPipeError):
            self.running = False

    def send_command(self, phi_command: Union[List[float], np.ndarray, Dict[str, Any]]):
        """
        Send joint target command. Accepts raw arrays/lists or full cmd_dicts.
        """
        if isinstance(phi_command, dict):
            self._send_payload(phi_command)
        else:
            # Handle NumPy arrays, array.array, and lists
            if hasattr(phi_command, "tolist"):
                target = phi_command.tolist()
            else:
                target = [float(x) for x in phi_command]

            self._send_payload({
                "cmd_type": "write_to_arm",
                "target_phi": target
            })

    def set_gripper(self, state: str):
        """Send gripper state command ('open' or 'close')."""
        self._send_payload({
            "cmd_type": "set_gripper",
            "gripper_state": str(state).lower()
        })

    def close(self):
        """Cleanly close streams and socket connection."""
        self.running = False
        if self.file_reader:
            try:
                self.file_reader.close()
            except Exception:
                pass
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            self.sock.close()