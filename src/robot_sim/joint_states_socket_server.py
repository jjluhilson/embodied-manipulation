import socket
import struct
import threading

import numpy as np


class JointStatesSocketServer:
    DOF = 4

    def __init__(self, host="127.0.0.1", port=5000):
        self.latest_ctrl = np.zeros(self.DOF)
        self.running = True

        # Setup TCP socket server
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((host, port))
        self.server_socket.listen(1)

        # Run socket connection handler in a background thread
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()

    def _listen_loop(self):
        print("Waiting for ROS 1 node to connect to socket...")
        conn, addr = self.server_socket.accept()
        print(f"Connected to ROS 1 node at {addr}")

        # Each float64 takes 8 bytes. We expect `dof` floats.
        payload_size = 8 * self.DOF

        try:
            while self.running:
                data = conn.recv(payload_size)
                if not data or len(data) < payload_size:
                    break
                # Unpack binary data back into floats
                unpacked = struct.unpack(f"<{self.DOF}d", data)
                self.latest_ctrl = np.array(unpacked)
        except Exception as e:
            print(f"Socket connection error: {e}")
        finally:
            conn.close()

    def close(self):
        self.running = False
        self.server_socket.close()
