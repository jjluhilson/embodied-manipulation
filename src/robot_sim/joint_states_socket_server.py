import socket
import struct
import threading

import numpy as np


class JointStatesSocketServer:
    DOF = 4

    def __init__(self, host="127.0.0.1", port=5000):
        self.latest_ctrl = np.zeros(self.DOF)
        self.latest_pump = False
        self.latest_solenoid = False
        self.running = True

        # Setup TCP socket server
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((host, port))
        self.server_socket.listen(1)

        # Run socket connection handler in a background thread
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()

    def _recv_exact(self, conn: socket, size: int):
        buf = bytearray()
        while len(buf) < size:
            chunk = conn.recv(size - len(buf))
            if not chunk:
                # peer closed the connection
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _listen_loop(self):
        print("Waiting for ROS 1 node to connect to socket...")
        conn, addr = self.server_socket.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"Connected to ROS 1 node at {addr}")

        # Each float64 takes 8 bytes. We expect `dof` floats. 2 booleans at the end
        payload_size = 8 * self.DOF + 2

        try:
            while self.running:
                data = self._recv_exact(conn, payload_size)
                # print(f"{data=}\n{len(data)=}")
                if not data:
                    print("Peer closed connection")
                    break
                # Unpack binary data back into floats
                *self.latest_ctrl, self.latest_pump, self.latest_solenoid = struct.unpack(f"<{self.DOF}d??", data)

        except Exception as e:
            print(f"Socket connection error: {e}")
        finally:
            conn.close()

    def close(self):
        self.running = False
        self.server_socket.close()
