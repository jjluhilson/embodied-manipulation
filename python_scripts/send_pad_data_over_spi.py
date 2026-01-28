import hid
import spidev
import binascii
import time
# usb hid settings
vid = 0x28bd
pid = 0x0937
device_path = ""

# spi settings
spi = spidev.SpiDev() # create spi object
spi.open(0, 1) # open spi port 0, device (CS) 1

spi.mode = 0

spi.max_speed_hz = 100

# find device
for device in hid.enumerate(vid, pid):
    if device['vendor_id'] == 0x28bd and device['product_id'] == 0x0937 and device['interface_number'] == 1:
        device_path = device['path']
        print("device found")
        
if (device_path == ""):
    print("device not found")
    exit()     

with hid.Device(path=device_path) as h:
    print(f'Device manufacturer: {h.manufacturer}')
    print(f'Product: {h.product}')
    print(f'Serial Number: {h.serial}')

    try:
        while True:
            data = h.read(8)
            if data:
                received = spi.xfer2(data, 8)
                print(f"Received: {binascii.hexlify(bytearray(received))}")
                
                print(f'Received data loopback: {binascii.hexlify(bytearray(data))}')

    except KeyboardInterrupt:
        print("terminating")


