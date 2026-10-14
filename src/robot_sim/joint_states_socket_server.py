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

        self.conn = None
        self.conn_condition = threading.Condition()

        # Setup TCP socket server
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((host, port))
        self.server_socket.listen(1)

        # Run socket connection handler in a background thread
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()

    def _connect_socket(self):
        conn, addr = self.server_socket.accept()

        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        with self.conn_condition:
            self.conn = conn
            self.conn_condition.notify_all()

        print(f"Connected to ROS 1 node at {addr}")

    def _wait_for_connection(self):
        with self.conn_condition:
            self.conn_condition.wait_for(lambda: self.conn is not None or not self.running)
            return self.conn

    def set_arm_state(self, heading: float, radius: float, height: float, pitch: float):
        conn = self._wait_for_connection()  # make sure cannot be used if connection not active
        if not conn:
            return

        payload = struct.pack("<4d", heading, radius, height, pitch)  # TODO: pump + solenoid
        with self.conn_condition:
            if self.conn is not conn:
                return

            try:
                conn.sendall(payload)
            except OSError:
                if self.conn is conn:
                    self.conn = None
                return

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
        # Each float64 takes 8 bytes. We expect `dof` floats. 2 booleans at the end
        payload_size = 8 * self.DOF + 2  # TODO: use calculated size

        while self.running:
            self._connect_socket()
            conn = self._wait_for_connection()
            if not conn:
                return

            try:
                while self.running:
                    data = self._recv_exact(conn, payload_size)
                    if not data:
                        print("Peer closed connection")
                        break
                    # Unpack binary data back into floats
                    *self.latest_ctrl, self.latest_pump, self.latest_solenoid = struct.unpack(f"<{self.DOF}d??", data)

            except Exception as e:
                print(f"Socket connection error: {e}")
            finally:
                with self.conn_condition:
                    if self.conn is conn:
                        self.conn = None
                        conn.close()

    def close(self):
        self.running = False
        self.server_socket.close()
