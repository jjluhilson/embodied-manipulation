import threading

import hid
import rospy

from robot_controller.msg import PadData


class PadPublisher:
    def __init__(self):
        self.pub = rospy.Publisher("/pad_data", PadData, queue_size=10)

        self.lock = threading.Lock()
        self.latest_msg = None  # type: PadData | None

        self.running = True

        # Start publisher thread
        self.pub_thread = threading.Thread(target=self.publisher_loop, daemon=True)
        self.pub_thread.start()

    def update_from_hid(self, data: PadData):
        """Called from HID loop whenever new data arrives"""

        msg = PadData()
        msg.full_packet = data.hex()
        msg.x = (data[3] << 8) + data[2]
        msg.y = (data[5] << 8) + data[4]
        msg.pressure = (data[7] << 8) + data[6]
        msg.top_pressed = data[1] & 0x04 == 0x04
        msg.bottom_pressed = data[1] & 0x02 == 0x02
        msg.touching = data[1] & 0xA1 == 0xA1

        with self.lock:
            self.latest_msg = msg

    def publisher_loop(self):
        rate = rospy.Rate(100)  # Hz

        while not rospy.is_shutdown() and self.running:
            with self.lock:
                msg = self.latest_msg

            if msg is not None:
                msg.header.stamp = rospy.Time.now()
                self.pub.publish(msg)

            rate.sleep()

    def stop(self):
        self.running = False


def main():
    rospy.init_node("pad_data_publisher")

    pad_pub = PadPublisher()

    vid = 0x28BD
    pid = 0x0937

    path = ""

    for device in hid.enumerate(vid, pid):
        if device["vendor_id"] == 0x28BD and device["product_id"] == 0x0937 and device["interface_number"] == 1:
            path = device["path"]

    if path == "":
        raise Exception("Failed to find device")

    with hid.Device(path=path) as h:
        print(f"Device manufacturer: {h.manufacturer}")
        print(f"Product: {h.product}")
        print(f"Serial Number: {h.serial}")

        try:
            while not rospy.is_shutdown():
                data = h.read(64)
                if data:
                    pad_pub.update_from_hid(bytes(data))
                    # x = (data[3] << 8) + data[2]
                    # y = (data[5] << 8) + data[4]
                    # pressure = (data[7] << 8) + data[6]

                    # msg = PadData()
                    # msg.full_packet = data.hex()
                    # msg.x = x
                    # msg.y = y
                    # msg.pressure = pressure
                    # msg.top_pressed = data[1] & 0x04 == 0x04
                    # msg.bottom_pressed = data[1] & 0x02 == 0x02
                    # msg.touching = data[1] & 0xA1 == 0xA1

                    # pub.publish(msg)

        except KeyboardInterrupt:
            print("leaving")


if __name__ == "__main__":
    main()
