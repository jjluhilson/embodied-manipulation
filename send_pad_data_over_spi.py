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

spi.max_speed_hz = 10000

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
                spi.xfer2(data)
                # print("size: ", len(data))
                # print("byte 2: ", data[2])
                
                # print(data)
                
                print(f'Received data loopback: {binascii.hexlify(bytearray(data))}')
                # for i in range (0,len(data)):
                #     print(f'Byte {i}: {data[i]}')
                # print("\n\n")
                # print(data[1])
                # if (data[1] & 0xc0 == 0xc0):
                # 	print("not pressed")
                # elif (data[1] & 0xa1 == 0xa1):
                # 	print("touching")
                # elif (data[1] & 0xa0 == 0xa0):
                # 	print("hovering")

                # if (data[1] & 0x02):
                # 	print("bottom button pressed")
                # if(data[1] & 0x04):
                # 	print("top button pressed")

                # x = (data[3] << 8) + data[2]
                # y = (data[5] << 8) + data[4]
                # pressure = (data[7] << 8) + data[6]
                # print(f'x: {x}')
                # print(f'y: {y}')
                # print(f'pressure: {pressure}')
                # time.sleep(0.2)

    except KeyboardInterrupt:
        print("terminating")


