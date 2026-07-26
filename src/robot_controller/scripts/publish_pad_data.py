import threading

import hid
import rospy

from robot_controller.msg import PadData


class PadPublisher:
    def __init__(self):
        self.pub = rospy.Publisher("/pad_data", PadData, queue_size=10)

        self.lock = threading.Lock()
        self.msg = None  # type: PadData | None

        self.running = True

        # Start publisher thread
        self.pub_thread = threading.Thread(target=self.publisher_loop, daemon=True)
        self.pub_thread.start()

    def update_from_buttons(self, data: bytes):
        """Update message with incoming data from buttons"""
        with self.lock:
            if self.msg is None:
                self.msg = PadData()

            self.msg.full_buttons_packet = data.hex()

            buttons = [False] * 10
            buttons[0] = 0x05 in data[2:]
            buttons[1] = 0x08 in data
            buttons[2] = 0x04 & data[1]
            buttons[3] = 0x2C in data
            buttons[4] = 0x19 in data
            buttons[5] = 0x16 in data
            buttons[6] = 0x1D in data
            buttons[7] = 0x11 in data
            buttons[8] = 0x57 in data
            buttons[9] = 0x56 in data
            self.msg.buttons = buttons

    def update_from_touchpad(self, data: bytes):
        """Update message with incoming data from the touchpad"""
        with self.lock:
            if self.msg is None:
                self.msg = PadData()

            self.msg.full_touchpad_packet = data.hex()
            self.msg.x = (data[3] << 8) + data[2]
            self.msg.y = (data[5] << 8) + data[4]
            self.msg.pressure = (data[7] << 8) + data[6]
            self.msg.top_pressed = data[1] & 0x04 == 0x04
            self.msg.bottom_pressed = data[1] & 0x02 == 0x02
            self.msg.touching = data[1] & 0xA1 == 0xA1

    def publisher_loop(self):
        rate = rospy.Rate(100)  # Hz

        while not rospy.is_shutdown() and self.running:
            with self.lock:
                msg = self.msg

            if msg is not None:
                msg.header.stamp = rospy.Time.now()
                self.pub.publish(msg)

            rate.sleep()

    def stop(self):
        self.running = False


class HidReaderThread(threading.Thread):
    """Reads packets from one HID interface and forwards each to a callback."""

    READ_SIZE = 64

    def __init__(self, path: bytes, callback: callable):
        super().__init__(daemon=True)
        self.path = path
        self.callback = callback
        self._running = True

    def run(self):
        with hid.Device(path=self.path) as h:
            print(f"Device manufacturer: {h.manufacturer}")
            print(f"Product: {h.product}")
            print(f"Serial Number: {h.serial}")

            while self._running and not rospy.is_shutdown():
                data = h.read(self.READ_SIZE)
                if data:
                    self.callback(bytes(data))

    def stop(self):
        self._running = False


def main():
    rospy.init_node("pad_data_publisher")

    pad_pub = PadPublisher()

    vid = 0x28BD
    pid = 0x0937

    buttons_path = ""
    touchpad_path = ""

    for device in hid.enumerate(vid, pid):
        if device["vendor_id"] == 0x28BD and device["product_id"] == 0x0937:
            if device["interface_number"] == 0:
                buttons_path = device["path"]
            if device["interface_number"] == 1:
                touchpad_path = device["path"]

    if buttons_path == "" or touchpad_path == "":
        raise Exception("Failed to find device")

    readers = [
        HidReaderThread(buttons_path, pad_pub.update_from_buttons),
        HidReaderThread(touchpad_path, pad_pub.update_from_touchpad),
    ]

    for reader in readers:
        reader.start()

    try:
        while not rospy.is_shutdown():
            rospy.sleep(0.1)
    except KeyboardInterrupt:
        print("leaving")
    finally:
        for reader in readers:
            reader.stop()
        pad_pub.stop()


if __name__ == "__main__":
    main()
